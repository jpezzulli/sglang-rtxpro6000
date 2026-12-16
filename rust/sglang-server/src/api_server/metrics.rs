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

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use pyo3::prelude::*;

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use tokio::sync::Semaphore;

use super::app::AppState;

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
}

impl Provider {
    pub(crate) fn new(scrape: impl Fn() -> Scrape + Send + Sync + 'static) -> Self {
        Self {
            scrape: Arc::new(scrape),
            permits: Arc::new(Semaphore::new(SCRAPE_CONCURRENCY)),
            gate: Arc::default(),
        }
    }

    /// The teardown handle, shared with the runtime so stopping the server closes
    /// the gate ahead of joining its threads.
    pub(crate) fn gate(&self) -> Arc<Gate> {
        self.gate.clone()
    }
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
        Ok(Ok((body, content_type))) => {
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
}
