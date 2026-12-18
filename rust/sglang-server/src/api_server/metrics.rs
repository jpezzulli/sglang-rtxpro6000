//! `/metrics`: the Prometheus scrape endpoint on the native listener.
//!
//! The metric *definitions* stay in Python (`observability/metrics_collector.py`):
//! the scheduler writes samples into the `prometheus_client` multiprocess dir and
//! the Python api-server renders them on a mount
//! (`utils/common.py:add_prometheus_middleware`). `SGLANG_RUST_SERVER` replaces
//! that listener, so this module serves the same rendering on the same router and
//! the same port, through a scrape-only provider built by the PyO3 boundary from
//! the callable `RustServer.launch` hands over when `--enable-metrics` is set.
//!
//! Nothing is polled, cached, or invented: Python is entered per request, off the
//! async workers (the rendering walks the multiprocess dir while holding the GIL),
//! with only a few scrapes allowed in there at a time, and a [`Gate`] that
//! teardown closes so no render is still inside the interpreter when the server
//! stops. Metrics off means no route at all, and a scrape Python cannot answer is
//! a 500 rather than an empty 200 — a lost sample must not read as a server with
//! nothing to report.
//!
//! The one thing Python cannot answer here is the request series the
//! `TokenizerManager` used to own — `num_requests_total`, the prompt/generation/
//! cached token counters and the time-to-first-token, inter-token and end-to-end
//! histograms — because this server *replaces* that manager while the scheduler
//! still only reports its own series. Those seven families are therefore counted
//! in Rust ([`Accountant`]) from the detokenizer shard that already sees every
//! output chunk of every request, and appended to the scheduler's rendering at
//! scrape time. Nothing per token takes a lock: a request folds its own chunks in
//! its own shard-local [`Tracker`] and is booked once, when its final frame
//! reaches the client.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use pyo3::prelude::*;

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use tokio::sync::Semaphore;

use super::app::AppState;
use crate::message::config::{DisaggregationMode, ServerArgs};

/// One scrape the renderer answered: the exposition text plus the content type it
/// asked for (Python's `CONTENT_TYPE_LATEST`). `Err` carries the reason to log —
/// it is never sent, so a Python exception cannot leak into a scrape.
pub(crate) type Sample = (Vec<u8>, String);
pub(crate) type Scrape = Result<Sample, String>;

/// How many scrapes may reach the interpreter at once. A scrape is a directory
/// walk under the GIL, so extra concurrency buys no fresher sample and only
/// steals the scheduler's own turns at the lock.
const SCRAPE_CONCURRENCY: usize = 4;

/// The gate in front of the Python callback: the one shared, idempotent switch
/// teardown flips, plus the callbacks already inside the interpreter.
///
/// Without it there is no way to stop a scrape from entering Python, and the
/// choices are then bad in both directions: either teardown waits for a render
/// that cannot get the GIL back (the whole worker-join timeout), or the render
/// survives into interpreter finalization. A render that is refused here never
/// touches Python at all, and one that is already in is counted until its
/// `try_attach` returns, so the drain cannot leave a callback behind.
#[derive(Debug, Default)]
pub(crate) struct Gate {
    /// Flipped by [`Gate::close`]; after it, `enter` answers `None` forever.
    closed: AtomicBool,
    /// Callbacks between `enter` and the end of their `try_attach`.
    active: AtomicUsize,
    /// Held only to make the handoff between the last decrement and the wait
    /// indivisible; nothing is read out of it.
    drained: Mutex<()>,
    empty: Condvar,
}

/// One callback counted into a [`Gate`]. Dropped after `try_attach` returns.
struct Entry<'g>(&'g Gate);

impl Gate {
    /// Count this callback in, or refuse it if the gate has been closed.
    ///
    /// The counter is raised before the second look at `closed`: a close landing
    /// between the two has to find us counted, or we would enter Python after the
    /// drain had already decided it was empty.
    fn enter(&self) -> Option<Entry<'_>> {
        if self.closed.load(Ordering::SeqCst) {
            return None;
        }
        self.active.fetch_add(1, Ordering::SeqCst);
        if self.closed.load(Ordering::SeqCst) {
            self.leave();
            return None;
        }
        Some(Entry(self))
    }

    fn leave(&self) {
        if self.active.fetch_sub(1, Ordering::SeqCst) == 1 {
            let _drained = self.drained.lock().unwrap();
            self.empty.notify_all();
        }
    }

    /// Stop letting callbacks into Python, then wait for the ones already in.
    ///
    /// That wait is the reason the gate exists, so whoever calls this must not be
    /// holding the GIL — `Server::shutdown` and the `Server` `Drop` do it inside
    /// `Python::detach`. A callback that can no longer attach (a finalizing
    /// interpreter) returns by itself, so the drain never waits on a lock that is
    /// never coming back, and a worker join timing out cannot let a render escape
    /// it: the drain is the first thing teardown does, before the threads.
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let mut drained = self.drained.lock().unwrap();
        while self.active.load(Ordering::SeqCst) > 0 {
            drained = self.empty.wait(drained).unwrap();
        }
    }
}

impl Drop for Entry<'_> {
    fn drop(&mut self) {
        self.0.leave();
    }
}

/// The Python-visible teardown handle: one [`Gate`], and nothing else — no
/// server, no runtime, no callback. `atexit` is handed its bound `close` (see
/// `lib.rs`), which is why an exit cleanup can drain a scrape without keeping
/// the server, or its listener, alive.
#[pyclass]
pub(crate) struct CloseHandle(pub(crate) Arc<Gate>);

#[pymethods]
impl CloseHandle {
    /// Close the gate and wait out the callbacks already inside the interpreter,
    /// with the GIL handed back for the wait. Idempotent.
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.0.close());
    }
}

/// What sits behind `/metrics`.
///
/// The renderer is a callback rather than a `Py<PyAny>` so the route (routing,
/// content type, status shaping, the gate) is checkable without an interpreter to
/// link: the PyO3 boundary wraps the Python callable in one of these (see
/// `lib.rs`) and that wrapper is the only code here that touches Python.
#[derive(Clone)]
pub(crate) struct Provider {
    scrape: Arc<dyn Fn() -> Scrape + Send + Sync>,
    permits: Arc<Semaphore>,
    gate: Arc<Gate>,
    /// The request-level series this process owns, rendered alongside the
    /// scheduler's. `None` only for a provider built without one (a test, or a
    /// standalone boot): a real `--enable-metrics` launch always has it, because
    /// the same flag decides both.
    accountant: Option<Arc<Accountant>>,
}

impl Provider {
    pub(crate) fn new(scrape: impl Fn() -> Scrape + Send + Sync + 'static) -> Self {
        Self {
            scrape: Arc::new(scrape),
            permits: Arc::new(Semaphore::new(SCRAPE_CONCURRENCY)),
            gate: Arc::default(),
            accountant: None,
        }
    }

    /// Attach the request-level accounting, and hand the handle to whoever runs
    /// the detokenizer shards (the only writers) — see [`Accountant`].
    pub(crate) fn with_accountant(mut self, accountant: Accountant) -> Self {
        self.accountant = Some(Arc::new(accountant));
        self
    }

    pub(crate) fn accountant(&self) -> Option<&Arc<Accountant>> {
        self.accountant.as_ref()
    }

    /// The teardown handle, shared with the runtime so stopping the server closes
    /// the gate ahead of joining its threads.
    pub(crate) fn gate(&self) -> Arc<Gate> {
        self.gate.clone()
    }
}

/// What sits behind `/metrics` besides the renderer.
///
/// The seven request families the Python `TokenizerManager` used to emit, summed
/// here for the whole server. Bounded by construction (fixed bucket arrays and
/// integer totals, no per-request cardinality), and the one mutex is held only
/// for the handful of increments a *completed* request contributes, or for a
/// scrape's render — never on the token path, where the work is the
/// shard-local [`Tracker`] a request already owns.
pub(crate) struct Accountant {
    /// `sglang:` label values, fixed for the process: the served model name, and
    /// the engine type Python's `DisaggregationMode.to_engine_type` derives from
    /// the launch mode (`unified` for every server that is not a PD node).
    model_name: String,
    engine_type: &'static str,
    /// The launch mode itself, kept alongside the label it derives: Python's
    /// manager records TTFT on every mode EXCEPT prefill (the prefill node
    /// handoff is not a client-visible first token —
    /// `tokenizer_manager.py:collect_metrics`), and `record` needs the mode,
    /// not its label, to apply the same exclusion.
    disagg_mode: DisaggregationMode,
    state: Mutex<Accum>,
}

/// The families, one slot per `is_streaming` value (index 0 = `false`).
#[derive(Default)]
struct Accum {
    requests: [u64; 2],
    prompt_tokens: [u64; 2],
    generation_tokens: [u64; 2],
    /// Aggregate only: the per-source (device/host/storage) split is the
    /// scheduler's to report, and it reports none of it on this path, so
    /// `cache_source="total"` is the one child here — never a guessed tier.
    cached_tokens: u64,
    ttft: [Hist; 2],
    itl: Hist,
    e2e: [Hist; 2],
}

impl Accum {
    fn new() -> Self {
        Self {
            ttft: [Hist::with(TTFT_BOUNDS), Hist::with(TTFT_BOUNDS)],
            itl: Hist::with(ITL_BOUNDS),
            e2e: [Hist::with(E2E_BOUNDS), Hist::with(E2E_BOUNDS)],
            ..Default::default()
        }
    }
}

/// One request's fold, owned by the detok shard entry it belongs to, so chunks
/// cost no lock and no lookup. Booked once, by [`Tracker::record`], when the
/// final frame reaches the client — a client that went away, a scheduler abort or
/// a probe leaves the tracker (and the request) uncounted.
pub(crate) struct Tracker {
    start: Instant,
    streaming: bool,
    /// Running totals, overwritten per chunk from the frame's columns, so the
    /// terminal chunk's values are what the request books (the wire carries
    /// totals here, not deltas: see `BatchHeader::cached_tokens`).
    prompt_tokens: u64,
    cached_tokens: u64,
    /// Sum of the raw output deltas, matched-stop token included.
    output_tokens: u64,
    ttft: Option<f64>,
    /// Clock for the next nonempty delta: set by the first token-bearing chunk,
    /// advanced by every later one, and never by an empty frame.
    last: Option<Instant>,
    itl: ItlFold,
}

/// One request's weighted inter-token samples, in space that cannot grow: the
/// buckets they landed in (an index into [`ITL_BOUNDS`], the slot past the last
/// bound holding what overflowed) and the elapsed spans they cover — Python's
/// fast path, which charges a chunk's whole span once and spreads it over the
/// tokens it delivered. A fixed array rather than a list of samples, because a
/// stream alternating between two latencies would otherwise grow one entry per
/// chunk and then take that many steps under the completed-request mutex;
/// [`Hist::merge`] folds it in a single pass instead.
#[derive(Default)]
struct ItlFold {
    buckets: [u64; MAX_BOUNDS],
    sum: f64,
}

impl Tracker {
    /// `start` is the request's submission clock, so TTFT and E2E cover
    /// tokenizing, media encoding and queueing as well as generating — the span
    /// the Python manager timed — rather than scheduler time alone.
    pub(crate) fn new(start: Instant, streaming: bool) -> Self {
        Self {
            start,
            streaming,
            prompt_tokens: 0,
            cached_tokens: 0,
            output_tokens: 0,
            ttft: None,
            last: None,
            itl: ItlFold::default(),
        }
    }

    /// One chunk delivered to this request. `tokens` is the raw delta *before*
    /// the matched-stop trim, so the stop the client never sees is still a token
    /// that was generated (as Python counts it).
    pub(crate) fn observe(&mut self, at: Instant, tokens: u64, prompt: u64, cached: u64) {
        self.prompt_tokens = prompt;
        self.cached_tokens = cached;
        self.output_tokens += tokens;
        if tokens == 0 {
            return;
        }
        let Some(last) = self.last else {
            self.ttft = Some(at.saturating_duration_since(self.start).as_secs_f64());
            self.last = Some(at);
            return;
        };
        let elapsed = at.saturating_duration_since(last).as_secs_f64();
        self.itl.buckets[bound_at(ITL_BOUNDS, elapsed / tokens as f64)] += tokens;
        self.itl.sum += elapsed;
        self.last = Some(at);
    }

    /// Book this completed request into `acc` at `at`, the clock its terminal
    /// chunk was delivered at. Every field is already the whole request's, so
    /// this is a handful of adds under one short lock.
    ///
    /// The boundaries are the ones the Python manager used: E2E is timed to the
    /// final frame rather than to the client having read it, TTFT to the first
    /// token-bearing one, and both from `start` (see
    /// [`Request::start`](crate::message::request::Request::start) for what the
    /// clock does not cover here). TTFT is booked on every launch mode except
    /// prefill, exactly as Python's `collect_metrics` gates it on
    /// `disaggregation_mode != PREFILL`; the counters, E2E and ITL book on
    /// every mode.
    pub(crate) fn record(self, acc: &Accountant, at: Instant) {
        let e2e = at.saturating_duration_since(self.start).as_secs_f64();
        let stream = usize::from(self.streaming);
        // A scrape that panicked must not lose the requests that follow it.
        let mut a = acc.state.lock().unwrap_or_else(|e| e.into_inner());
        a.requests[stream] += 1;
        a.prompt_tokens[stream] += self.prompt_tokens;
        a.generation_tokens[stream] += self.output_tokens;
        a.cached_tokens += self.cached_tokens;
        if let Some(ttft) = self.ttft
            && acc.disagg_mode != DisaggregationMode::Prefill
        {
            a.ttft[stream].observe(ttft);
        }
        a.e2e[stream].observe(e2e);
        a.itl.merge(&self.itl);
    }
}

/// `sglang:time_to_first_token_seconds` bounds: the defaults
/// `observability/metrics_collector.py` registers, which is what the Python
/// collector gets too unless `--bucket-time-to-first-token` said otherwise (a
/// knob this server does not read; the bounds below are the documented ones).
const TTFT_BOUNDS: &[f64] = &[
    0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0,
    400.0,
];

/// `sglang:e2e_request_latency_seconds` bounds: TTFT's, extended — a generation's
/// tail is unbounded where a first token is not.
const E2E_BOUNDS: &[f64] = &[
    0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0,
    400.0, 600.0, 1200.0, 1800.0, 2400.0,
];

/// `sglang:inter_token_latency_seconds` bounds.
const ITL_BOUNDS: &[f64] = &[
    0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.060, 0.080,
    0.100, 0.200, 0.400, 0.600, 0.800, 1.000, 2.000, 4.000, 6.000, 8.000,
];

/// Room for the widest table above (inter-token latency, 23 bounds) *plus* its
/// overflow bucket, so one index space serves both the histograms and a request's
/// fold. Asserted against every table in `the_bucket_ladder_is_the_python_one`.
const MAX_BOUNDS: usize = 24;

/// The bucket a value falls in: the first bound big enough for it, or
/// `bounds.len()` when it overflowed the table (the `+Inf` bucket, which the
/// rendered count covers without needing a slot of its own). Python's `<=`.
fn bound_at(bounds: &[f64], value: f64) -> usize {
    bounds
        .iter()
        .position(|&bound| bound >= value)
        .unwrap_or(bounds.len())
}

/// One histogram, held the way `prometheus_client` holds one: counts per bucket
/// (not cumulative) plus the running sum and count, so a weighted inter-token
/// fold can add a token count to exactly one bucket at merge time. The `+Inf`
/// bucket is the count, and needs no storage of its own.
#[derive(Clone, Default)]
struct Hist {
    bounds: &'static [f64],
    /// `counts[i]` is the observations no larger than `bounds[i]` and larger than
    /// `bounds[i - 1]`; `counts[bounds.len()]` is what overflowed the table.
    counts: [u64; MAX_BOUNDS],
    sum: f64,
    count: u64,
}

impl Hist {
    const fn with(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            counts: [0; MAX_BOUNDS],
            sum: 0.0,
            count: 0,
        }
    }

    /// One observation of `value`, as `prometheus_client`'s `observe` takes it.
    fn observe(&mut self, value: f64) {
        self.add_at(bound_at(self.bounds, value), 1);
        self.sum += value;
    }

    /// Fold one request's weighted inter-token samples: one pass over the fixed
    /// buckets, overflow included, and their elapsed total once. `tokens` here are
    /// the tokens each span covered, so the bucket counts stay what Python's
    /// weighted path would have left behind.
    fn merge(&mut self, fold: &ItlFold) {
        for (bucket, &tokens) in fold.buckets.iter().enumerate() {
            if tokens != 0 {
                self.add_at(bucket, tokens);
            }
        }
        self.sum += fold.sum;
    }

    /// `tokens` observations landing in `bucket` (`bounds.len()` = the overflow).
    fn add_at(&mut self, bucket: usize, tokens: u64) {
        if let Some(slot) = self.counts.get_mut(bucket) {
            *slot += tokens;
        }
        self.count += tokens;
    }

    /// `_bucket` (cumulative, ascending, `+Inf` last), then `_count`, then `_sum`:
    /// `generate_latest`'s order and its float rendering, so a family this module
    /// owns is indistinguishable from one Python rendered.
    fn render(&self, out: &mut String, name: &str, labels: &[(&str, &str)]) {
        let buckets = format!("{name}_bucket");
        let mut total = 0u64;
        for (i, bound) in self.bounds.iter().enumerate() {
            total += self.counts[i];
            let le = number(*bound);
            let mut with_le = labels.to_vec();
            with_le.push(("le", le.as_str()));
            sample(out, &buckets, &with_le, &exact(total));
        }
        let mut with_le = labels.to_vec();
        with_le.push(("le", "+Inf"));
        sample(out, &buckets, &with_le, &exact(self.count));
        sample(out, &format!("{name}_count"), labels, &exact(self.count));
        sample(out, &format!("{name}_sum"), labels, &number(self.sum));
    }
}

impl Accountant {
    pub(crate) fn new(args: &ServerArgs) -> Self {
        Self {
            model_name: args.served_model_name.clone(),
            engine_type: match args.disaggregation_mode {
                DisaggregationMode::Null => "unified",
                DisaggregationMode::Prefill => "prefill",
                DisaggregationMode::Decode => "decode",
            },
            disagg_mode: args.disaggregation_mode,
            state: Mutex::new(Accum::new()),
        }
    }

    fn base(&self) -> [(&str, &str); 2] {
        [
            ("model_name", self.model_name.as_str()),
            ("engine_type", self.engine_type),
        ]
    }

    /// The request families, in the shape Python would have rendered them: every
    /// family its collector registered and every child its `.labels()` would have
    /// created, at zero until a request books one.
    pub(crate) fn exposition(&self) -> String {
        let a = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = String::new();
        for (name, help, values) in [
            (
                "sglang:num_requests_total",
                "Number of requests processed.",
                &a.requests,
            ),
            (
                "sglang:prompt_tokens_total",
                "Number of prefill tokens processed.",
                &a.prompt_tokens,
            ),
            (
                "sglang:generation_tokens_total",
                "Number of generation tokens processed.",
                &a.generation_tokens,
            ),
        ] {
            family(&mut out, name, "counter", help);
            for (streaming, value) in [("false", values[0]), ("true", values[1])] {
                let mut labels = self.base().to_vec();
                labels.push(("is_streaming", streaming));
                sample(&mut out, name, &labels, &value.to_string());
            }
        }
        family(
            &mut out,
            "sglang:cached_tokens_total",
            "counter",
            "Number of cached prompt tokens by source (device/host/storage).",
        );
        let mut labels = self.base().to_vec();
        labels.push(("cache_source", "total"));
        sample(
            &mut out,
            "sglang:cached_tokens_total",
            &labels,
            &a.cached_tokens.to_string(),
        );

        for (name, help, values) in [
            (
                "sglang:time_to_first_token_seconds",
                "Histogram of time to first token in seconds.",
                &a.ttft,
            ),
            (
                "sglang:e2e_request_latency_seconds",
                // The help text is Python's, missing full stop and all.
                "Histogram of End-to-end request latency in seconds",
                &a.e2e,
            ),
        ] {
            family(&mut out, name, "histogram", help);
            for (streaming, hist) in [("false", &values[0]), ("true", &values[1])] {
                let mut labels = self.base().to_vec();
                labels.push(("is_streaming", streaming));
                hist.render(&mut out, name, &labels);
            }
        }
        family(
            &mut out,
            "sglang:inter_token_latency_seconds",
            "histogram",
            "Histogram of inter-token latency in seconds.",
        );
        a.itl
            .render(&mut out, "sglang:inter_token_latency_seconds", &self.base());
        out
    }
}

/// `# HELP` then `# TYPE` for one family, help text passed through as Python
/// writes it (only `\` and newlines need anything from a `# ` comment).
fn family(out: &mut String, name: &str, kind: &str, help: &str) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push(' ');
    out.push_str(kind);
    out.push('\n');
}

/// One sample line, its labels sorted by name and its values escaped exactly as
/// `prometheus_client` does for the Prometheus text format.
fn sample(out: &mut String, name: &str, labels: &[(&str, &str)], value: &str) {
    let mut sorted: Vec<&(&str, &str)> = labels.iter().collect();
    sorted.sort_unstable_by_key(|(key, _)| *key);
    out.push_str(name);
    out.push('{');
    for (i, (key, val)) in sorted.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(key);
        out.push_str("=\"");
        out.push_str(
            &val.replace('\\', "\\\\")
                .replace('\n', "\\n")
                .replace('"', "\\\""),
        );
        out.push('"');
    }
    out.push_str("} ");
    out.push_str(value);
    out.push('\n');
}

/// `prometheus_client`'s `floatToGoString`: the shortest round-trip decimal, with
/// the `.0` Python adds to a float that happens to be whole (so `le` and every
/// histogram value read the way the scheduler's own families do).
fn number(value: f64) -> String {
    let s = format!("{value}");
    if s.contains(['.', 'e', 'i', 'N']) {
        s
    } else {
        format!("{s}.0")
    }
}

/// `floatToGoString` for an observation count: Python holds the cumulative bucket
/// sums as floats, so a bucket line reads `5.0` where a counter line reads `5`.
fn exact(value: u64) -> String {
    format!("{value}.0")
}

/// The route this module owns, mounted by `api_server::serve`. No provider means
/// an empty router, so `/metrics` 404s exactly as it does on a server started
/// without the flag.
///
/// `/metrics/` is registered rather than redirected: the Python mount answered
/// both paths, and a 307 is one scrape the client has to retry (the same reason
/// `add_prometheus_middleware` rewrites its mount's path regex).
pub(super) fn routes(provider: Option<Provider>) -> Router<Arc<AppState>> {
    let Some(provider) = provider else {
        return Router::new();
    };
    let route = get(move |_state: State<Arc<AppState>>| {
        let provider = provider.clone();
        async move { scrape(provider).await }
    });
    Router::new()
        .route("/metrics", route.clone())
        .route("/metrics/", route)
}

async fn scrape(provider: Provider) -> Response {
    // Wait for a free slot rather than turning the scrape away: a Prometheus
    // server counts any non-200 as a sample lost to the target.
    let Ok(slot) = provider.permits.clone().acquire_owned().await else {
        return collection_failed("scrape slots are gone");
    };
    let render = provider.scrape.clone();
    let gate = provider.gate.clone();
    // `generate_latest` holds the GIL for the whole walk, so it runs on the
    // blocking pool: an api worker parked there would stop serving every other
    // route until the scrape returned. The slot and the gate entry travel with
    // the render rather than staying in this future: a client that goes away
    // mid-scrape drops the handler, and a slot freed there would admit another
    // render while the first was still in the interpreter. Only `/metrics` takes
    // either, so a queue of scrapes never holds up generation.
    match tokio::task::spawn_blocking(move || {
        let _slot = slot;
        // Past the gate means past teardown's point of no return: python may
        // already be off, and a scrape must not be what keeps it waiting.
        let Some(_entry) = gate.enter() else {
            return Err("metrics are shutting down".to_string());
        };
        render()
    })
    .await
    {
        Ok(Ok((mut body, content_type))) => {
            // The scheduler's rendering, then this process's own request series:
            // one exposition, both halves written by the same scrape.
            if let Some(accountant) = provider.accountant.as_ref() {
                if !body.is_empty() && body.last() != Some(&b'\n') {
                    body.push(b'\n');
                }
                body.extend_from_slice(accountant.exposition().as_bytes());
            }
            (StatusCode::OK, [(CONTENT_TYPE, content_type)], body).into_response()
        }
        Ok(Err(reason)) => collection_failed(&reason),
        // The provider panicked: the router survives, the sample is lost.
        Err(e) => collection_failed(&e.to_string()),
    }
}

/// A scrape the renderer could not answer. The reason is logged, and the client
/// gets a generic server error — a Python traceback in an exposition file helps
/// nobody who is not already watching the server's logs.
fn collection_failed(reason: &str) -> Response {
    tracing::warn!(reason, "metrics scrape failed");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        "metrics collection failed\n",
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::ServerArgs;
    use crate::tokenizer_manager::wiring::Senders;
    use axum::body::Body;
    use axum::http::Request;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tower::util::ServiceExt;

    const CONTENT_TYPE_LATEST: &str = "text/plain; version=0.0.4; charset=utf-8";
    const _EXPOSITION: &[u8] = b"# sglang rust scrape\n";

    /// The state a metrics launch has: the handler ignores it (it is what keeps
    /// this router mergeable into the app `serve` assembles), so an empty one.
    fn state() -> Arc<AppState> {
        Arc::new(AppState {
            senders: Senders {
                tok_manager_tx: flume::unbounded().0,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![],
            },
            response_buf: 8,
            server_args: Arc::new(ServerArgs::default()),
            chat_formatter: None,
            tokenizer: None,
            response_activity: Default::default(),
        })
    }

    async fn get_metrics(provider: Option<Provider>, path: &str) -> Response {
        routes(provider)
            .with_state(state())
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap()
    }

    async fn body_of(response: Response) -> String {
        String::from_utf8(
            axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap()
    }

    /// A provider that reports how many times it has been called, so a second
    /// scrape can only show a bigger number if nothing was cached.
    fn counting_provider() -> Provider {
        let scrapes = Arc::new(AtomicUsize::new(0));
        Provider::new(move || {
            let n = scrapes.fetch_add(1, Ordering::SeqCst) + 1;
            Ok((
                format!("# sglang rust scrape {n}\nsglang_rust_scrapes_total {n}\n").into(),
                CONTENT_TYPE_LATEST.to_string(),
            ))
        })
    }

    /// Metrics off: no route, so both paths 404 (and no collector is set up,
    /// because nothing was ever called).
    #[tokio::test]
    async fn unmounted_without_a_provider() {
        for path in ["/metrics", "/metrics/"] {
            let response = get_metrics(None, path).await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
        }
    }

    /// Metrics on: the current exposition with the renderer's own content type on
    /// both paths, and the second scrape re-enters Python instead of replaying
    /// the first body.
    #[tokio::test]
    async fn serves_a_fresh_scrape_on_both_paths() {
        for path in ["/metrics", "/metrics/"] {
            let provider = counting_provider();
            let first = get_metrics(Some(provider.clone()), path).await;
            assert_eq!(first.status(), StatusCode::OK, "{path}");
            assert_eq!(
                first.headers()[CONTENT_TYPE],
                CONTENT_TYPE_LATEST,
                "{path}: content type"
            );
            assert_eq!(
                body_of(first).await,
                "# sglang rust scrape 1\nsglang_rust_scrapes_total 1\n"
            );

            let second = get_metrics(Some(provider), path).await;
            assert_eq!(second.status(), StatusCode::OK, "{path}");
            assert_eq!(
                body_of(second).await,
                "# sglang rust scrape 2\nsglang_rust_scrapes_total 2\n",
                "{path}: a stale scrape was served"
            );
        }
    }

    /// A failed collection is a generic 500 — no Python internals in the body —
    /// and does not poison the route for the next scrape.
    #[tokio::test]
    async fn a_failed_scrape_is_generic_and_recovers() {
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = Provider::new({
            let calls = calls.clone();
            move || {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err("RuntimeError: scheduler forgot the prometheus dir".to_string())
                } else {
                    Ok((
                        b"sglang_tokens_total 7\n".to_vec(),
                        CONTENT_TYPE_LATEST.to_string(),
                    ))
                }
            }
        });

        let failed = get_metrics(Some(provider.clone()), "/metrics").await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_of(failed).await;
        assert!(!body.contains("prometheus dir"), "internals leaked: {body}");
        assert_eq!(body, "metrics collection failed\n");

        let recovered = get_metrics(Some(provider), "/metrics").await;
        assert_eq!(recovered.status(), StatusCode::OK);
        assert_eq!(body_of(recovered).await, "sglang_tokens_total 7\n");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    /// More simultaneous scrapes than slots: they queue on the semaphore instead
    /// of being turned away, and each one still re-renders.
    #[tokio::test]
    async fn concurrent_scrapes_all_get_answered() {
        let provider = Provider::new(|| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            Ok((Vec::new(), CONTENT_TYPE_LATEST.to_string()))
        });
        let scrapes = futures::future::join_all(
            (0..SCRAPE_CONCURRENCY * 2).map(|_| get_metrics(Some(provider.clone()), "/metrics")),
        )
        .await;
        assert!(
            scrapes
                .iter()
                .all(|response| response.status() == StatusCode::OK),
            "a scrape over the slot limit was turned away"
        );
    }

    /// The slot belongs to the render, not to the request: clients that give up
    /// mid-scrape must not each hand back a slot, or four abandoned scrapes leave
    /// room for a fifth render to walk the multiprocess dir alongside them.
    #[tokio::test]
    async fn an_abandoned_scrape_holds_its_slot_until_the_render_finishes() {
        let entered = flume::unbounded::<()>();
        let release = flume::unbounded::<()>();
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let provider = Provider::new({
            let (active, peak, entered) = (active.clone(), peak.clone(), entered.0.clone());
            move || {
                peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                entered.send(()).ok();
                release.1.recv().ok();
                active.fetch_sub(1, Ordering::SeqCst);
                Ok((Vec::new(), CONTENT_TYPE_LATEST.to_string()))
            }
        });

        // Saturate the slots, then have every client walk away.
        let in_flight = (0..SCRAPE_CONCURRENCY)
            .map(|_| tokio::spawn(get_metrics(Some(provider.clone()), "/metrics")))
            .collect::<Vec<_>>();
        for _ in 0..SCRAPE_CONCURRENCY {
            entered
                .1
                .recv_async()
                .await
                .expect("a slot was never taken");
        }
        for handle in in_flight {
            handle.abort();
        }
        let queued = tokio::spawn(get_metrics(Some(provider.clone()), "/metrics"));
        for _ in 0..4 {
            tokio::task::yield_now().await; // let the aborts drop their handlers
        }
        assert_eq!(
            provider.permits.available_permits(),
            0,
            "a cancelled request freed a slot its render was still rendering in"
        );

        // The renders end when the interpreter says so, and only then is the
        // queued scrape admitted.
        for _ in 0..SCRAPE_CONCURRENCY {
            release.0.send(()).expect("the renders are still waiting");
        }
        entered
            .1
            .recv_async()
            .await
            .expect("the queued scrape was never admitted");
        release
            .0
            .send(())
            .expect("the queued scrape is still waiting");
        let response = queued.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            peak.load(Ordering::SeqCst),
            SCRAPE_CONCURRENCY,
            "more than the bound of renders were in the interpreter at once"
        );
    }

    /// Once the gate is closed the renderer is not called at all: the scrape is
    /// turned away before it can be the thing still inside the interpreter.
    #[tokio::test]
    async fn a_scrape_after_the_gate_closes_never_enters_python() {
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = Provider::new({
            let calls = calls.clone();
            move || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok((_EXPOSITION.to_vec(), CONTENT_TYPE_LATEST.to_string()))
            }
        });
        let response = get_metrics(Some(provider.clone()), "/metrics").await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        provider.gate().close();
        let refused = get_metrics(Some(provider), "/metrics").await;
        assert_eq!(refused.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body_of(refused).await, "metrics collection failed\n");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "a scrape entered python after the gate closed"
        );
    }

    /// Closing the gate is not just a flag: it returns only once the callback
    /// already inside the interpreter has finished, which is what keeps a render
    /// from surviving the server (see `Server::shutdown`, which waits like this
    /// with the GIL handed back).
    #[tokio::test]
    async fn closing_the_gate_drains_a_render_already_inside() {
        let entered = flume::unbounded::<()>();
        let finished = Arc::new(AtomicBool::new(false));
        let provider = Provider::new({
            let (entered, finished) = (entered.0.clone(), finished.clone());
            move || {
                entered.send(()).ok();
                // A render that ends on its own, as `generate_latest` does.
                std::thread::sleep(std::time::Duration::from_millis(150));
                finished.store(true, Ordering::SeqCst);
                Ok((Vec::new(), CONTENT_TYPE_LATEST.to_string()))
            }
        });

        let in_flight = tokio::spawn(get_metrics(Some(provider.clone()), "/metrics"));
        entered
            .1
            .recv_async()
            .await
            .expect("the scrape never rendered");
        assert!(!finished.load(Ordering::SeqCst));

        provider.gate().close();
        assert!(
            finished.load(Ordering::SeqCst),
            "the gate closed in front of a render still inside the interpreter"
        );
        in_flight.await.unwrap();
    }
    // ── the request series ───────────────────────────────────────────────────

    use std::time::Duration;

    /// An accountant for a server serving `model` — the one label every series here
    /// carries besides `engine_type`.
    fn accountant_for(model: &str) -> Accountant {
        accountant_in(model, DisaggregationMode::Null)
    }

    /// The same, for a server launched in a given PD role.
    fn accountant_in(model: &str, mode: DisaggregationMode) -> Accountant {
        Accountant::new(&ServerArgs {
            served_model_name: model.into(),
            disaggregation_mode: mode,
            ..Default::default()
        })
    }

    /// A generation folded the way the detok shard folds it: chunk deltas at
    /// explicit clocks (so no test waits on a real one) and one prompt/cache
    /// total, booked at the terminal delta's clock.
    fn book(acc: &Accountant, streaming: bool, prompt: u64, cached: u64, deltas: &[(u64, f64)]) {
        let start = Instant::now();
        let at = |secs: f64| start + Duration::from_secs_f64(secs);
        let mut tracker = Tracker::new(start, streaming);
        for &(tokens, secs) in deltas {
            tracker.observe(at(secs), tokens, prompt, cached);
        }
        tracker.record(acc, at(deltas.last().map_or(0.0, |&(_, secs)| secs)));
    }

    /// The exposition of `acc`, one line per element, so a failure prints them.
    fn lines_of(acc: &Accountant) -> Vec<String> {
        acc.exposition().lines().map(str::to_string).collect()
    }

    /// A whole unary request, then a whole streamed one, rendered: the seven
    /// families, both `is_streaming` children, `cache_source="total"`, cumulative
    /// buckets with a `+Inf`, and Python's weighted inter-token maths.
    #[test]
    fn a_completed_generation_renders_the_series_python_owed() {
        let acc = accountant_for("m");
        // Unary: 10 prompt tokens (4 cached), one token at +0.5s, three at +1.5s.
        book(&acc, false, 10, 4, &[(1, 0.5), (3, 1.5)]);
        // Streamed: the same prompt, two tokens at +0.2s, one at +0.4s.
        book(&acc, true, 10, 4, &[(2, 0.2), (1, 0.4)]);
        let lines = lines_of(&acc);
        let has = |want: &str| lines.iter().any(|l| l == want);

        for line in [
            "# HELP sglang:num_requests_total Number of requests processed.",
            "# TYPE sglang:num_requests_total counter",
            "# TYPE sglang:prompt_tokens_total counter",
            "# TYPE sglang:generation_tokens_total counter",
            "# TYPE sglang:cached_tokens_total counter",
            "# TYPE sglang:time_to_first_token_seconds histogram",
            "# TYPE sglang:inter_token_latency_seconds histogram",
            "# TYPE sglang:e2e_request_latency_seconds histogram",
            r##"sglang:num_requests_total{engine_type="unified",is_streaming="false",model_name="m"} 1"##,
            r##"sglang:num_requests_total{engine_type="unified",is_streaming="true",model_name="m"} 1"##,
            r##"sglang:prompt_tokens_total{engine_type="unified",is_streaming="false",model_name="m"} 10"##,
            r##"sglang:generation_tokens_total{engine_type="unified",is_streaming="false",model_name="m"} 4"##,
            r##"sglang:generation_tokens_total{engine_type="unified",is_streaming="true",model_name="m"} 3"##,
            r##"sglang:cached_tokens_total{cache_source="total",engine_type="unified",model_name="m"} 8"##,
            // The unary request's first token took 0.5s, so it is the 0.6 bucket
            // that first sees it; the streamed one (0.2s) is counted at 0.2.
            r##"sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="0.4",model_name="m"} 0.0"##,
            r##"sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="false",le="0.6",model_name="m"} 1.0"##,
            r##"sglang:time_to_first_token_seconds_bucket{engine_type="unified",is_streaming="true",le="0.2",model_name="m"} 1.0"##,
            r##"sglang:time_to_first_token_seconds_sum{engine_type="unified",is_streaming="false",model_name="m"} 0.5"##,
            // E2E: 1.5s for the unary request (bucketed at 2.0), 0.4s streamed.
            r##"sglang:e2e_request_latency_seconds_bucket{engine_type="unified",is_streaming="false",le="2.0",model_name="m"} 1.0"##,
            r##"sglang:e2e_request_latency_seconds_count{engine_type="unified",is_streaming="true",model_name="m"} 1.0"##,
            // Inter-token latency, weighted: 1.0s over 3 tokens (0.333s apiece)
            // and 0.2s over 1 — so one observation below 0.2, four below 0.4, and
            // a sum of the raw elapsed spans rather than the per-token averages.
            r##"sglang:inter_token_latency_seconds_bucket{engine_type="unified",le="0.2",model_name="m"} 1.0"##,
            r##"sglang:inter_token_latency_seconds_bucket{engine_type="unified",le="0.4",model_name="m"} 4.0"##,
            r##"sglang:inter_token_latency_seconds_bucket{engine_type="unified",le="+Inf",model_name="m"} 4.0"##,
            r##"sglang:inter_token_latency_seconds_count{engine_type="unified",model_name="m"} 4.0"##,
            r##"sglang:inter_token_latency_seconds_sum{engine_type="unified",model_name="m"} 1.2"##,
        ] {
            assert!(has(line), "missing {line:?} from\n{lines:#?}");
        }

        // Buckets, then count, then sum: `generate_latest`'s order.
        let itl: Vec<&String> = lines
            .iter()
            .filter(|l| l.starts_with("sglang:inter_token_latency_seconds"))
            .collect();
        let at = |prefix: &str| {
            itl.iter()
                .position(|l| l.starts_with(prefix))
                .unwrap_or_else(|| panic!("no {prefix} line: {itl:?}"))
        };
        assert!(
            at("sglang:inter_token_latency_seconds_bucket")
                < at("sglang:inter_token_latency_seconds_count")
                && at("sglang:inter_token_latency_seconds_count")
                    < at("sglang:inter_token_latency_seconds_sum"),
            "buckets, then count, then sum: {itl:?}"
        );
        // And nothing else: the scheduler's families stay Python's to render.
        assert!(
            !lines
                .iter()
                .any(|l| l.contains("generation_tokens_histogram")),
            "an unwanted family in {lines:#?}"
        );
    }

    /// The bounds are `metrics_collector.py`'s own defaults, spelled the way
    /// `prometheus_client`'s `floatToGoString` spells them: a panel selecting
    /// `le="1.0"` on the Python series must find the same label on these, and the
    /// ladder must be the one a dashboard's rules were written against.
    #[test]
    fn the_bucket_ladder_is_the_python_one() {
        let acc = accountant_for("m");
        // One child per family — the ladder repeats per `is_streaming` child, and
        // inter-token latency has no such child at all (as in Python).
        let les = |family: &str, child: &str| -> Vec<String> {
            acc.exposition()
                .lines()
                .filter(|l| l.starts_with(&format!("{family}_bucket")) && l.contains(child))
                .map(|l| {
                    l.split_once("le=\"")
                        .expect("a bucket line")
                        .1
                        .split_once('"')
                        .expect("a closed le label")
                        .0
                        .to_string()
                })
                .collect()
        };
        let streaming = "is_streaming=\"false\"";
        assert_eq!(
            les("sglang:inter_token_latency_seconds", ""),
            [
                "0.002", "0.004", "0.006", "0.008", "0.01", "0.015", "0.02", "0.025", "0.03",
                "0.035", "0.04", "0.06", "0.08", "0.1", "0.2", "0.4", "0.6", "0.8", "1.0", "2.0",
                "4.0", "6.0", "8.0", "+Inf"
            ],
            "inter-token latency bounds drifted"
        );
        for (family, bounds) in [
            ("sglang:time_to_first_token_seconds", TTFT_BOUNDS),
            ("sglang:e2e_request_latency_seconds", E2E_BOUNDS),
        ] {
            let rendered = les(family, streaming);
            assert_eq!(
                rendered.len(),
                bounds.len() + 1,
                "{family}: one line per bound, plus +Inf"
            );
            assert_eq!(rendered.last().unwrap(), "+Inf");
            assert_eq!(rendered[0], "0.1");
            assert!(
                rendered.windows(2).all(|w| w[0] != w[1]),
                "{family}: a bound was dropped or repeated"
            );
        }
        for bounds in [TTFT_BOUNDS, E2E_BOUNDS, ITL_BOUNDS] {
            assert!(
                bounds.len() < MAX_BOUNDS,
                "a bucket table outgrew MAX_BOUNDS and its overflow slot"
            );
        }
    }

    /// A frame that carried no tokens is not a token: it must not answer for the
    /// first one, and it must not split or shorten an inter-token span.
    #[test]
    fn an_empty_frame_moves_no_clocks() {
        let acc = accountant_for("m");
        // One token at +0.5s, a tokenless frame at +0.7s, one token at +1.5s.
        book(&acc, true, 1, 0, &[(1, 0.5), (0, 0.7), (1, 1.5)]);
        let lines = lines_of(&acc);
        let has = |want: &str| lines.iter().any(|l| l == want);
        assert!(
            has(
                r##"sglang:time_to_first_token_seconds_sum{engine_type="unified",is_streaming="true",model_name="m"} 0.5"##
            ),
            "the tokenless frame answered for the first token: {lines:#?}"
        );
        // One span — the full 1.0s to the second token, the idle 0.2s before the
        // tokenless frame charged to nothing — landing on the 1.0 bound.
        assert!(
            has(
                r##"sglang:inter_token_latency_seconds_bucket{engine_type="unified",le="1.0",model_name="m"} 1.0"##
            ) && has(
                r##"sglang:inter_token_latency_seconds_sum{engine_type="unified",model_name="m"} 1.0"##
            ) && has(
                r##"sglang:inter_token_latency_seconds_count{engine_type="unified",model_name="m"} 1.0"##
            ),
            "the empty frame moved the clocks: {lines:#?}"
        );
        assert!(
            has(
                r##"sglang:generation_tokens_total{engine_type="unified",is_streaming="true",model_name="m"} 2"##
            ),
            "both real deltas still count: {lines:#?}"
        );
    }

    /// Model names reach here from launch arguments, and an unescaped quote in a
    /// label value breaks the whole scrape rather than just that series.
    #[test]
    fn label_values_are_escaped_as_python_escapes_them() {
        let acc = accountant_for("q\"x\\y\nz");
        let text = acc.exposition();
        assert!(
            text.contains(r##"model_name="q\"x\\y\nz""##),
            "unescaped, or escaped wrongly: {text}"
        );
        assert!(
            !text.contains("\ny\n"),
            "a raw newline inside a label: {text:?}"
        );
    }

    /// A PD node's request series say which half of it they are, as the Python
    /// collectors' labels do.
    #[test]
    fn the_engine_type_label_follows_the_launch_mode() {
        for (mode, want) in [
            (DisaggregationMode::Null, "unified"),
            (DisaggregationMode::Prefill, "prefill"),
            (DisaggregationMode::Decode, "decode"),
        ] {
            let acc = Accountant::new(&ServerArgs {
                served_model_name: "m".into(),
                disaggregation_mode: mode,
                ..Default::default()
            });
            assert!(
                acc.exposition()
                    .contains(&format!("engine_type=\"{want}\"")),
                "engine_type must say {want}"
            );
        }
    }

    /// Python's `collect_metrics` records TTFT on every mode EXCEPT prefill —
    /// a prefill node's first token is the KV handoff, not a client-visible
    /// first token. The counters, E2E and ITL must book identically on every
    /// mode; only the TTFT fold may differ.
    #[test]
    fn prefill_never_books_ttft_like_the_python_manager() {
        // The same request on a prefill node and on a unified / decode server:
        // one streamed token at +0.5s, two more at +1.5s.
        let request = |mode: DisaggregationMode| {
            let acc = accountant_in("m", mode);
            book(&acc, true, 10, 4, &[(1, 0.5), (2, 1.5)]);
            lines_of(&acc)
        };
        let value_of = |lines: &[String], prefix: &str| -> String {
            lines
                .iter()
                .find(|l| l.starts_with(prefix))
                .unwrap_or_else(|| panic!("no {prefix} line in {lines:#?}"))
                .rsplit(' ')
                .next()
                .expect("a sample line")
                .to_string()
        };
        let ttft_count = r##"sglang:time_to_first_token_seconds_count{engine_type="prefill",is_streaming="true",model_name="m"} "##;
        assert!(
            request(DisaggregationMode::Prefill)
                .iter()
                .any(|l| l.starts_with(ttft_count) && l.ends_with("0.0")),
            "the prefill node booked a first token it never delivered"
        );

        let prefill = request(DisaggregationMode::Prefill);
        for (mode, engine_label) in [
            (DisaggregationMode::Null, "unified"),
            (DisaggregationMode::Decode, "decode"),
        ] {
            let engine = request(mode);
            assert!(
                engine.iter().any(|l| l
                    == &format!(r##"sglang:time_to_first_token_seconds_count{{engine_type="{engine_label}",is_streaming="true",model_name="m"}} 1.0"##)),
                "{mode:?} must still book TTFT: {engine:#?}"
            );
            // Everything but the TTFT fold is the same bookkeeping on every
            // mode: the same values, down to the label-swapped engine type.
            for prefix in [
                r##"sglang:num_requests_total{engine_type="prefill",is_streaming="true",model_name="m"} "##,
                r##"sglang:prompt_tokens_total{engine_type="prefill",is_streaming="true",model_name="m"} "##,
                r##"sglang:generation_tokens_total{engine_type="prefill",is_streaming="true",model_name="m"} "##,
                r##"sglang:cached_tokens_total{cache_source="total",engine_type="prefill",model_name="m"} "##,
                r##"sglang:e2e_request_latency_seconds_count{engine_type="prefill",is_streaming="true",model_name="m"} "##,
                r##"sglang:inter_token_latency_seconds_count{engine_type="prefill",model_name="m"} "##,
            ] {
                assert_eq!(
                    value_of(&prefill, prefix),
                    value_of(&engine, &prefix.replace("prefill", engine_label),),
                    "{prefix:?} differs between modes"
                );
            }
        }
    }

    /// The scrape is the scheduler's rendering with these families appended: one
    /// exposition, both halves, re-rendered per scrape so a request booked after
    /// the first shows up in the second. A provider without an accountant — the
    /// metrics-off case, and what `serves_a_fresh_scrape_on_both_paths` drives —
    /// hands the Python body back untouched.
    #[tokio::test]
    async fn a_scrape_appends_the_request_series_to_the_schedulers_own() {
        let provider = Provider::new(|| {
            Ok((
                b"# scheduler side\nsglang:num_running_reqs 0\n".to_vec(),
                CONTENT_TYPE_LATEST.to_string(),
            ))
        })
        .with_accountant(accountant_for("m"));

        let first = body_of(get_metrics(Some(provider.clone()), "/metrics").await).await;
        assert!(
            first.starts_with("# scheduler side\n"),
            "the scheduler's rendering moved: {first}"
        );
        assert!(
            first.contains(
                r##"sglang:num_requests_total{engine_type="unified",is_streaming="false",model_name="m"} 0"##
            ),
            "the request series were not appended: {first}"
        );

        book(provider.accountant().unwrap(), true, 1, 0, &[(1, 0.0)]);
        let second = body_of(get_metrics(Some(provider), "/metrics").await).await;
        assert!(
            second.contains(
                r##"sglang:num_requests_total{engine_type="unified",is_streaming="true",model_name="m"} 1"##
            ),
            "the scrape replayed a stale request series"
        );
    }
}
