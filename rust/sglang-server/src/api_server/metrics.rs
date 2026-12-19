//! `/metrics`: the Prometheus scrape endpoint on the native listener.
//!
//! The metric *definitions* stay in Python (`observability/metrics_collector.py`):
//! the scheduler writes samples into the `prometheus_client` multiprocess dir,
//! and `SGLANG_RUST_SERVER` — which replaces the Python api-server's Prometheus
//! mount (`utils/common.py:add_prometheus_middleware`) — serves them from this
//! module, on the same router and the same port. The rendering itself is the
//! pure Rust reader in [`multiproc`]: it walks the very files the Python
//! `MultiProcessCollector` would walk, in the very order that collector would
//! accumulate them, and the scheduler hands the directory over at boot (see
//! `RustServer.launch` and `lib.rs`). No scrape enters the interpreter, so no
//! scrape can wait on a GIL the scheduler holds: the 1 Hz /metrics polling
//! that slows a 490K-token prefill from ~34 s to ~50 s on 3.3 now costs a
//! directory read on the blocking pool.
//!
//! Nothing is polled, cached, or invented: every scrape re-reads the dir, with
//! a few scrapes in there at a time ([`SCRAPE_CONCURRENCY`], the same bound the
//! callback path ran under). Metrics off means no route at all, and an unreadable
//! dir or file is a 500 rather than an empty 200 — a lost sample must not read
//! as a server with nothing to report — and poisons nothing: the next scrape
//! re-reads and answers.
//!
//! The one thing the multiprocess dir does not hold is the request series the
//! `TokenizerManager` used to own — `num_requests_total`, the prompt/generation/
//! cached token counters and the time-to-first-token, inter-token and end-to-end
//! histograms — because this server *replaces* that manager while the scheduler
//! still only reports its own series. Those seven families are therefore counted
//! in Rust ([`Accountant`]) from the detokenizer shard that already sees every
//! output chunk of every request, and appended to the scheduler's rendering at
//! scrape time. Nothing per token takes a lock: a request folds its own chunks in
//! its own shard-local [`Tracker`] and is booked once, when its final frame
//! reaches the client.

pub(crate) mod multiproc;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::response::{IntoResponse, Response};
use axum::routing::get;

use super::app::AppState;
use super::metrics::multiproc::{exact, family, number, sample};
use crate::message::config::{DisaggregationMode, ServerArgs};

/// How many scrapes may walk the multiprocess dir at once. Extra concurrency
/// buys no fresher sample (the dir is being rewritten continuously anyway) and
/// a scrape is blocking file IO, so this keeps the walk off the blocking pool's
/// other tenants the same bound the callback path used.
const SCRAPE_CONCURRENCY: usize = 4;

/// What sits behind `/metrics`: the multiprocess dir to read, the bound on how
/// many scrapes may read it at once, and the request series this process owns.
/// The whole path is pure Rust — routing, the bound, the reader and the status
/// shaping are all checkable without an interpreter to link.
#[derive(Clone)]
pub(crate) struct Provider {
    dir: PathBuf,
    permits: Arc<tokio::sync::Semaphore>,
    /// The request-level accounting. `None` only for a provider built without
    /// one (a test, or a standalone boot): a real `--enable-metrics` launch
    /// always has it, because the same flag decides both.
    accountant: Option<Arc<Accountant>>,
}

impl Provider {
    pub(crate) fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            permits: Arc::new(tokio::sync::Semaphore::new(SCRAPE_CONCURRENCY)),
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

    /// The scheduler's own exposition — the same bytes `/metrics` renders from
    /// the multiprocess dir, before this process's [`Accountant`] series is
    /// appended — for consumers of the scheduler's telemetry alone (the
    /// Grafana Live publisher). A plain re-read of the files: no cache, no new
    /// synchronization, no interpreter; the caller owns where this blocking
    /// read runs.
    #[allow(dead_code)] // the Grafana Live publisher (separate task) calls this
    pub(crate) fn scheduler_snapshot(&self) -> Result<Vec<u8>, String> {
        multiproc::exposition(&self.dir)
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
    let dir = provider.dir.clone();
    // The walk is blocking file IO: an api worker parked on it would stop
    // serving every other route until the scrape returned. The slot travels
    // with the read rather than staying in this future: a client that goes away
    // mid-scrape drops the handler, and a slot freed there would admit another
    // read while the first was still walking. Only `/metrics` takes either, so
    // a queue of scrapes never holds up generation.
    match tokio::task::spawn_blocking(move || {
        let _slot = slot;
        multiproc::exposition(&dir)
    })
    .await
    {
        Ok(Ok(mut body)) => {
            // The scheduler's rendering, then this process's own request series:
            // one exposition, both halves written by the same scrape.
            if let Some(accountant) = provider.accountant.as_ref() {
                if !body.is_empty() && body.last() != Some(&b'\n') {
                    body.push(b'\n');
                }
                body.extend_from_slice(accountant.exposition().as_bytes());
            }
            (
                StatusCode::OK,
                [(CONTENT_TYPE, multiproc::CONTENT_TYPE)],
                body,
            )
                .into_response()
        }
        Ok(Err(reason)) => collection_failed(&reason),
        // The reader panicked: the router survives, the sample is lost.
        Err(e) => collection_failed(&e.to_string()),
    }
}

/// A scrape the dir could not answer. The reason is logged, and the client gets
/// a generic server error — a traceback of the filesystem in an exposition file
/// helps nobody who is not already watching the server's logs.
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
    use tower::util::ServiceExt;

    use multiproc::test_support::{counter_db, temp_metrics_dir};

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

    /// A provider over its own empty multiprocess dir: what a metrics launch
    /// looks like before the scheduler has written a sample.
    fn provider_for(tag: &str) -> (Provider, PathBuf) {
        let dir = temp_metrics_dir(tag);
        let provider =
            Provider::new(dir.clone()).with_accountant(Accountant::new(&ServerArgs::default()));
        (provider, dir)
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

    /// Metrics on: the scheduler's own samples, the version content type, both
    /// paths, and the request series appended — everything a scrape is made of,
    /// read off the real file format the scheduler's writers leave behind.
    #[tokio::test]
    async fn serves_the_dir_on_both_paths() {
        let (provider, dir) = provider_for("both-paths");
        for (i, pid) in [(3.0f64, "1"), (5.0, "2")] {
            std::fs::write(
                dir.join(format!("counter_{pid}.db")),
                counter_db("sglang:test_total_partial", i),
            )
            .unwrap();
        }
        for path in ["/metrics", "/metrics/"] {
            let response = get_metrics(Some(provider.clone()), path).await;
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(
                response.headers()[CONTENT_TYPE],
                multiproc::CONTENT_TYPE,
                "{path}: content type"
            );
            let body = body_of(response).await;
            assert!(
                body.starts_with("# HELP sglang:test_total_partial_total test counter\n"),
                "{path}: {body}"
            );
            assert!(
                body.contains("sglang:test_total_partial_total 8.0"),
                "{path}: the two writer processes did not merge: {body}"
            );
            assert!(
                body.contains(
                    r##"sglang:num_requests_total{engine_type="unified",is_streaming="false",model_name=""} 0"##
                ),
                "{path}: the request series were not appended: {body}"
            );
        }
    }

    /// The publisher's entry point hands over the dir's rendering alone: the
    /// scheduler's samples, none of this process's request series.
    #[test]
    fn scheduler_snapshot_leaves_the_request_series_to_the_route() {
        let (provider, dir) = provider_for("snapshot");
        std::fs::write(dir.join("counter_1.db"), counter_db("tokens", 2.0)).unwrap();
        let body = String::from_utf8(provider.scheduler_snapshot().unwrap()).unwrap();
        assert!(body.contains("tokens_total 2.0"), "{body}");
        assert!(
            !body.contains("sglang:num_requests_total"),
            "the accountant series leaked into the scheduler-only snapshot: {body}"
        );
    }

    /// The reader re-walks the dir every scrape: a scheduler sample that lands
    /// between two scrapes is in the second one, not a replay of the first.
    #[tokio::test]
    async fn the_second_scrape_sees_the_new_samples() {
        let (provider, dir) = provider_for("fresh");
        std::fs::write(dir.join("counter_1.db"), counter_db("scraped", 1.0)).unwrap();
        let first = body_of(get_metrics(Some(provider.clone()), "/metrics").await).await;
        assert!(first.contains("scraped_total 1.0"), "{first}");

        std::fs::write(dir.join("counter_2.db"), counter_db("scraped", 5.0)).unwrap();
        let second = body_of(get_metrics(Some(provider), "/metrics").await).await;
        assert!(
            second.contains("scraped_total 6.0"),
            "a stale scrape was served: {second}"
        );
    }

    /// A scrape the dir cannot answer — here a file caught half-committed — is
    /// a generic 500, and does not poison the route for the next scrape.
    #[tokio::test]
    async fn a_failed_scrape_is_generic_and_recovers() {
        let (provider, dir) = provider_for("corrupted");
        let file = dir.join("counter_1.db");
        std::fs::write(&file, &counter_db("tokens", 1.0)[..12]).unwrap();

        let failed = get_metrics(Some(provider.clone()), "/metrics").await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_of(failed).await;
        assert!(!body.contains("counter_1"), "internals leaked: {body}");
        assert_eq!(body, "metrics collection failed\n");

        // The writer finishes the record; the next scrape answers, whole.
        std::fs::write(&file, counter_db("tokens", 7.0)).unwrap();
        let recovered = get_metrics(Some(provider), "/metrics").await;
        assert_eq!(recovered.status(), StatusCode::OK);
        assert!(body_of(recovered).await.contains("tokens_total 7.0"));
    }

    /// An unreadable dir is a failed collection, not an empty one — and the
    /// same scrape answers once the dir is back (no stale-cache fallback).
    #[tokio::test]
    async fn a_missing_dir_fails_the_scrape_and_the_next_one_works() {
        let (provider, dir) = provider_for("gone");
        std::fs::remove_dir(&dir).unwrap();
        let failed = get_metrics(Some(provider.clone()), "/metrics").await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body_of(failed).await, "metrics collection failed\n");

        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("counter_1.db"), counter_db("tokens", 1.0)).unwrap();
        assert_eq!(
            get_metrics(Some(provider), "/metrics").await.status(),
            StatusCode::OK
        );
    }

    /// More simultaneous scrapes than slots: they queue on the semaphore
    /// instead of being turned away, and each one re-reads the dir.
    #[tokio::test]
    async fn concurrent_scrapes_all_get_answered() {
        let (provider, dir) = provider_for("concurrent");
        std::fs::write(dir.join("counter_1.db"), counter_db("tokens", 1.0)).unwrap();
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
        let (provider, dir) = provider_for("append");
        std::fs::write(
            dir.join("counter_1.db"),
            counter_db("sglang:num_running_reqs", 0.0),
        )
        .unwrap();

        let first = body_of(get_metrics(Some(provider.clone()), "/metrics").await).await;
        assert!(
            first.starts_with("# HELP sglang:num_running_reqs_total test counter\n"),
            "the scheduler's rendering moved: {first}"
        );
        assert!(
            first.contains(
                r##"sglang:num_requests_total{engine_type="unified",is_streaming="false",model_name=""} 0"##
            ),
            "the request series were not appended: {first}"
        );

        book(provider.accountant().unwrap(), true, 1, 0, &[(1, 0.0)]);
        let second = body_of(get_metrics(Some(provider), "/metrics").await).await;
        assert!(
            second.contains(
                r##"sglang:num_requests_total{engine_type="unified",is_streaming="true",model_name=""} 1"##
            ),
            "the scrape replayed a stale request series"
        );
    }
}
