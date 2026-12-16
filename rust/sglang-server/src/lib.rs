//! sglang-server: a multi-threaded Rust frontend (HTTP server → TokenizerManager
//! → Tokenizer/Detokenizer) embedded in the Python scheduler process.
//!
//! This file is the Python↔Rust boundary: it registers the pyo3 module
//! (`_server`) and the classes exposed to the scheduler — the boot config
//! ([`ServerArgs`] and its parts, constructed by keyword from Python; their
//! `#[pyclass]`es and constructors live in `message::config`), [`Server`]
//! (boot, `recv_requests`/`wait_request`, `push_*`, MM handoff, shutdown),
//! [`RequestBatch`] and [`MmEncodeResult`]. Everything behind that boundary —
//! receiving requests, encoding multimodal inputs, tokenizing, detokenizing,
//! SSE streaming, and so on — is implemented purely in Rust and never touches
//! a `PyObject`.

mod api_server;
mod message;
mod multi_modality;
mod tokenizer_manager;
mod utils;

use std::net::SocketAddr;

use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyBytes;

use crate::message::config::{
    ApiKey, DefaultSamplingParams, DisaggregationMode, MmFamily, MmResample, MmSpec, ModelConfig,
    RuntimeConfig, RustServerServerArgs, ServerArgs,
};
use crate::utils::{logging, runtime};

/// A `ValueError` for a boot-time failure, as `"{context}: {err}"`.
fn value_error(context: &str, err: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!("{context}: {err}"))
}

/// One drained MM result (see [`Server::take_mm`]), consumed by
/// `RustServer.build_native_mm` to build the scheduler's
/// `MultimodalProcessorOutput`.
#[pyclass(frozen, get_all)]
struct MmEncodeResult {
    /// *Generic.* All items' `pixel_values` concatenated, flat `f32` of logical
    /// shape `[sum(t*h*w), feature_dim]`; `Some` on the inline (single-rank) path.
    features: Option<Py<numpy::PyArray1<f32>>>,
    /// *Generic.* Per-item POSIX shm segment name holding that item's features
    /// (`[t*h*w, feature_dim]` f32); `Some` on the TP-broadcast path.
    shm_names: Option<Vec<String>>,
    /// *Generic.* Per-item content hash of the raw source bytes (or the caller's
    /// `mm_hashes` override), precomputed so the drain never re-hashes.
    hashes: Vec<u64>,
    /// *Generic.* Per-item inclusive `(start, end)` placeholder-token span in the
    /// expanded `input_ids`.
    offsets: Vec<(u32, u32)>,
    /// *Qwen-VL specific.* Per-item `image_grid_thw` `(t, h, w)` in patch units;
    /// `t*h*w` is also the item's row count in `features`.
    grids: Vec<(u32, u32, u32)>,
    /// *Qwen-VL specific.* M-RoPE position ids, flat `i64` of row-major shape
    /// `[3, seq_len]` (temporal, height, width rows).
    mrope: Py<numpy::PyArray1<i64>>,
    /// *Qwen-VL specific.* M-RoPE delta, `max(mrope) + 1 - seq_len`, that decode
    /// adds to the plain sequence position.
    mrope_delta: i64,
}

/// Columnar request batch handed to Python by [`Server::recv_requests`].
/// `frozen`: immutable snapshot, so field access never contends on a borrow.
#[pyclass(frozen, get_all)]
struct RequestBatch {
    /// One msgpack scalar header per request (`input_ids` omitted).
    headers: Vec<Py<PyBytes>>,
    /// The raw-data plane today just all requests' raw little-endian int64
    /// ids, concatenated; sliced per request via `lengths`.
    data: Py<PyBytes>,
    /// Per-request token count (0 for control requests).
    lengths: Vec<u32>,
}

/// Handle owned by the Python scheduler process. Construct once via
/// [`Server::start`], then poll it from the scheduler event loop.
///
#[pyclass]
struct Server {
    rt: runtime::Runtime,
}

impl Server {
    /// Stop the runtime and drain any scrape inside the interpreter, handing the
    /// GIL back for the whole wait: the gate's drain is exactly the render that
    /// needs the lock, and waiting for it while holding that lock is a cycle — the
    /// join timeout no longer bounds it, because a drain must not let a render
    /// escape into interpreter finalization.
    fn stop(&self, py: Python<'_>) {
        py.detach(|| self.rt.request_shutdown());
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // The teardown the scheduler actually takes: the pyclass is released by a
        // thread state that already holds the GIL, so the same `stop` runs here —
        // this is the only place the drain can happen before the Rust fields drop.
        // On an interpreter that is already finalizing (no `atexit` hook ran) the
        // token is unavailable and the plain join is enough: the renders refuse a
        // finalizing interpreter themselves, so the gate drains on its own.
        if Python::try_attach(|py| self.stop(py)).is_none() {
            self.rt.request_shutdown();
        }
    }
}

#[pymethods]
impl Server {
    /// Boot the frontend (spawns all threads) and return immediately.
    /// `server_args` is the scheduler's [`ServerArgs`]; the rest are
    /// rust-server-only overrides.
    #[new]
    #[pyo3(signature = (
        server_args,
        http_addr = None,
        to_scheduler_cap = 8192,
        from_scheduler_cap = 8192,
        channel_cap = 8192,
        cores = None,
        metrics_provider = None,
        api_key = None,
    ))]
    // pyo3 `#[new]` constructor: the wide arg list is the Python-facing boot
    // surface (all optional overrides), not a call-site ergonomics problem.
    #[allow(clippy::too_many_arguments)]
    fn start(
        py: Python<'_>,
        server_args: ServerArgs,
        http_addr: Option<String>,
        to_scheduler_cap: usize,
        from_scheduler_cap: usize,
        channel_cap: usize,
        cores: Option<Vec<usize>>,
        // `--enable-metrics` only: a no-argument callable returning
        // `(exposition_bytes, content_type)`, i.e. Python's own rendering of the
        // scheduler's multiprocess samples. Handed to the api server as `/metrics`
        // and never called here, so nothing about a scrape reaches request handling.
        metrics_provider: Option<Py<PyAny>>,
        // `--api-key` only: the bearer token the listener enforces. A boot-time
        // argument rather than a `ServerArgs` field on purpose — that pyclass is
        // readable from Python and is the dump `/server_info` is shaped out of,
        // so a key there would be a key on the wire (see `api_server::auth`).
        api_key: Option<String>,
    ) -> PyResult<Self> {
        // `server_args` already arrived typed (pyo3 rejected any missing/extra/
        // mistyped field when Python constructed it); only value checks remain.
        server_args
            .validate()
            .map_err(|e| value_error("server_args", e))?;
        // The key becomes a boot decision, not a runtime surprise: a PD prefill
        // node's KV bootstrap registry shares this listener and its KV peers carry
        // no token, so that pair is refused here — before the port is bound.
        let api_key = ApiKey::new(api_key);
        server_args
            .validate_api_key(&api_key)
            .map_err(|e| value_error("api_key", e))?;
        // The HTTP listen address, tokenizer source/threads/shards all live in
        // `server_args`; resolve them from there so the scheduler doesn't re-pass
        // them. The explicit params stay as optional overrides (per-DP-rank port,
        // pinning) and for standalone callers.
        let http_addr: SocketAddr = http_addr
            .unwrap_or_else(|| server_args.bind())
            .parse()
            .map_err(|e| value_error("bad http_addr", e))?;

        // The `/metrics` renderer, wrapped where the interpreter is in hand.
        // This is the one place the api server enters Python, and the one place a
        // Python failure of the scrape becomes a log line: `try_attach` rather than
        // `attach` so a scrape racing interpreter shutdown fails its own request
        // instead of panicking on a GIL that is already going away.
        let scrape = metrics_provider.map(|render| {
            move || {
                Python::try_attach(|py| {
                    render
                        .call0(py)
                        .and_then(|scraped| scraped.extract(py).map_err(Into::into))
                        .map_err(|e| format!("metrics renderer failed: {e}"))
                })
                .unwrap_or_else(|| Err("no python interpreter to scrape".to_string()))
            }
        });

        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr,
                http_api_worker_num: server_args.http_api_worker_num(),
                to_scheduler_cap,
                from_scheduler_cap,
                channel_cap,
                cores,
                api_key,
            },
            server_args: std::sync::Arc::new(server_args),
        };
        // The provider is built here, where the interpreter is still in hand, so
        // its teardown handle can be handed to `atexit` before anything else owns
        // the server. The same `--enable-metrics` decision that made a renderer
        // also makes the request series this process has to contribute (see
        // `api_server::metrics`): no renderer, no accountant, no per-request
        // tracking anywhere.
        let metrics = scrape.map(|scrape| {
            api_server::metrics::Provider::new(scrape)
                .with_accountant(api_server::metrics::Accountant::new(&cfg.server_args))
        });
        let metrics_gate = metrics.as_ref().map(api_server::metrics::Provider::gate);
        let rt = runtime::start(cfg, metrics)
            .map_err(|e| value_error("runtime start failed", e))?;
        if let Some(gate) = metrics_gate.as_ref() {
            // Pre-finalization cleanup, for the server nobody closes: `atexit`
            // runs in a normal frame, where the GIL can be handed back and the
            // drain can therefore finish a scrape that is already in the
            // interpreter — a `Drop` during finalization can only wait for it with
            // the lock held, which is the hang. What the hook holds is the close
            // handle, never the server, so registering it cannot keep a listener
            // open past the owner's own teardown, and `close` is idempotent, so
            // the hook, `close` and the drop can all happen.
            let handle = Py::new(py, api_server::metrics::CloseHandle(gate.clone()))?;
            py.import("atexit")?
                .call_method1("register", (handle.bind(py).getattr("close")?,))?;
        }
        Ok(Self { rt })
    }

    /// Non-blocking drain of the to_scheduler channel, returned **columnar** as an
    /// [`RequestBatch`] so the large `input_ids` tensor never goes through
    /// msgpack (see the field docs for the layout).
    #[pyo3(signature = (max = 256))]
    fn recv_requests(&self, py: Python<'_>, max: usize) -> PyResult<RequestBatch> {
        let cols = self.rt.to_scheduler_rx.drain(max);
        let headers = cols
            .headers
            .iter()
            .map(|h| PyBytes::new(py, h).unbind())
            .collect();
        let data = PyBytes::new_with(py, cols.ids_total, |buf| {
            cols.copy_ids_into(buf);
            Ok(())
        })?;
        Ok(RequestBatch {
            headers,
            data: data.unbind(),
            lengths: cols.lengths,
        })
    }

    /// Park up to `timeout_ms` for an incoming request so the idle scheduler loop
    /// sleeps instead of spinning at 100% CPU.
    #[pyo3(signature = (timeout_ms = 1000))]
    fn wait_request(&self, py: Python<'_>, timeout_ms: u64) -> bool {
        py.detach(|| {
            self.rt
                .to_scheduler_rx
                .wait(std::time::Duration::from_millis(timeout_ms))
        })
    }

    /// Push a whole decode batch as ONE frame: a columnar msgpack `header` plus
    /// the raw `data_cols` (per-column `bytes`), concatenated here. Blocks for
    /// backpressure; `False` only on shutdown.
    fn push_decode_result_batch(
        &self,
        py: Python<'_>,
        header: &[u8],
        data_cols: Vec<PyBackedBytes>,
    ) -> bool {
        let cols: Vec<&[u8]> = data_cols.iter().map(|d| d.as_ref()).collect();
        self.push_frame(
            py,
            crate::message::response::frame_decode_batch_cols(header, &cols),
        )
    }

    /// Push a control-request result. Blocks for backpressure; `False` only on
    /// shutdown.
    fn push_control_result(&self, py: Python<'_>, rid: &str, payload: &[u8]) -> bool {
        self.push_frame(
            py,
            crate::message::response::frame_control_result(rid, payload),
        )
    }

    /// Route a terminal failure back to request `rid`. Blocks for backpressure;
    /// `False` only on shutdown.
    fn push_error(&self, py: Python<'_>, rid: &str, message: &str) -> bool {
        self.push_frame(py, crate::message::response::frame_error(rid, message))
    }

    /// Spawn the MM worker pool for the pipeline in `spec` (built from the
    /// resolved processor config; see `NativeMmHost.resolve_native_spec` and
    /// `RustServer._build_mm_spec`). Image-only requests are processed entirely
    /// in Rust and parked for [`Server::take_mm`]; anything the pipeline cannot
    /// serve is rejected back to the client — there is no Python fallback.
    fn start_mm_workers(&self, spec: MmSpec, workers: usize) -> PyResult<()> {
        let ctx = multi_modality::worker::Context::new(
            spec,
            self.rt.tokenizer.clone(),
            self.rt.mm_sidecar.clone(),
        )
        .map_err(|e| value_error("mm spec", e))?;
        self.rt.spawn_mm_pool(workers, std::sync::Arc::new(ctx));
        Ok(())
    }

    /// Pop the MM result for `rid` — parked strictly before the request reached
    /// the to_scheduler channel — or `None` if there is none. The numeric
    /// buffers become 1-D numpy arrays that take **ownership** of the Rust
    /// vectors, no copy.
    ///
    /// Runs on the scheduler loop between decode steps, so any per-byte work
    /// here — memcpy or hashing, tens of MB per image-heavy request — would
    /// stall every running request's ITL. Hence the worker-precomputed `hashes`.
    fn take_mm(&self, py: Python<'_>, rid: &str) -> Option<MmEncodeResult> {
        use numpy::IntoPyArray;

        let res = self.rt.mm_sidecar.take(rid)?;
        let (features, shm_names) = match res.features {
            multi_modality::sidecar::FeatureStore::Inline(v) => {
                (Some(v.into_pyarray(py).unbind()), None)
            }
            // The segments — and the duty to unlink — move to Python here;
            // `materialize()` unlinks after the post-broadcast clone on each rank.
            multi_modality::sidecar::FeatureStore::Shm(segments) => (
                None,
                Some(segments.into_iter().map(|s| s.into_name()).collect()),
            ),
        };
        Some(MmEncodeResult {
            features,
            shm_names,
            grids: res.grids.iter().map(|g| (g[0], g[1], g[2])).collect(),
            hashes: res.hashes,
            offsets: res.offsets,
            mrope: res.mrope.into_pyarray(py).unbind(),
            mrope_delta: res.mrope_delta,
        })
    }

    /// Signal all threads to stop (best effort). Idempotent, and safe to call
    /// from a teardown hook: a second call finds nothing left to do.
    ///
    /// The join runs with the GIL released, and the `/metrics` gate is closed
    /// ahead of it: an in-flight scrape waits on that same GIL on the blocking
    /// pool and the api runtime cannot drop until it returns, so holding the lock
    /// here would stall teardown for the whole join timeout — and abandoning the
    /// wait instead would let the render survive into interpreter finalization.
    fn shutdown(&self, py: Python<'_>) {
        self.stop(py);
    }
}

impl Server {
    /// Hand one already-framed message to the ring. Shared by every push path —
    /// they differ solely in how the frame is built. `false` only on shutdown.
    #[inline]
    fn push_frame(&self, py: Python<'_>, frame: bytes::Bytes) -> bool {
        match self.rt.from_scheduler_tx.try_push(frame) {
            Ok(()) => true,
            // Consumer gone (shutdown): the frame is unavoidably lost.
            Err(None) => false,
            // Full: the scheduler must block here so backpressure reaches it.
            Err(Some(frame)) => py.detach(|| self.rt.from_scheduler_tx.push(frame)),
        }
    }
}

#[pymodule]
fn _server(m: &Bound<'_, PyModule>) -> PyResult<()> {
    logging::init_tracing();
    m.add_class::<DisaggregationMode>()?;
    m.add_class::<DefaultSamplingParams>()?;
    m.add_class::<ModelConfig>()?;
    m.add_class::<ServerArgs>()?;
    m.add_class::<MmFamily>()?;
    m.add_class::<MmResample>()?;
    m.add_class::<MmSpec>()?;
    m.add_class::<Server>()?;
    m.add_class::<RequestBatch>()?;
    m.add_class::<MmEncodeResult>()?;
    Ok(())
}
