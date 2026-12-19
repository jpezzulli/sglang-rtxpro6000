//! Router assembly and the shared handler state: every endpoint module
//! registers its routes here, and [`serve`] runs the assembled app on the
//! pre-bound listener until shutdown.

use std::sync::Arc;

use axum::Router;

use super::anthropic;
use super::disaggregation::bootstrap as pd_bootstrap;
use super::{auth, common, grafana_live, log, metrics, native_api, openai};
use crate::message::config::{ApiKey, ServerArgs};
use crate::tokenizer_manager::from_scheduler::ActivityCounter;
use crate::tokenizer_manager::tokenizer::TextTokenizer;
use crate::tokenizer_manager::wiring::Senders;

/// Shared handler state: submission handles, immutable server configuration,
/// and the API-owned chat formatter.
///
/// axum clones the router state into **every** request, so it is mounted as
/// `Arc<AppState>` — one refcount bump per request instead of cloning each
/// `flume::Sender` and the chat formatter. Deliberately not `Clone`, so it
/// can only be shared through that `Arc`.
pub(super) struct AppState {
    pub(super) senders: Senders,
    pub(super) response_buf: usize,
    pub(super) server_args: Arc<ServerArgs>,
    pub(super) chat_formatter: Option<openai::ChatFormatter>,
    /// The tokenizer pool's own instance, shared (not a second one): the only
    /// route that needs to encode without generating is
    /// `/v1/messages/count_tokens`. `None` under `skip_tokenizer_init`, where
    /// chat — and with it every route behind it — is already disabled.
    pub(super) tokenizer: Option<Arc<dyn TextTokenizer>>,
    /// Response heartbeat (bumped per drained ring frame).
    pub(super) response_activity: ActivityCounter,
}

pub async fn serve(
    listener: std::net::TcpListener,
    senders: Senders,
    response_buf: usize,
    server_args: Arc<ServerArgs>,
    // The one loaded tokenizer, shared with the tokenizer pool and the detok
    // shards rather than reloaded here.
    tokenizer: Option<Arc<dyn TextTokenizer>>,
    response_activity: ActivityCounter,
    // The runtime's shutdown signal, shared with every worker stage: it fires
    // (disconnects) when `Runtime::request_shutdown` drops the sender, at
    // which point `serve` stops accepting and its in-flight handlers are
    // aborted with the api runtime.
    shutdown: flume::Receiver<()>,
    // The `/metrics` provider: the multiprocess dir the native reader renders,
    // and the request series this process owns, named by the scheduler when
    // `--enable-metrics` is set (see `lib.rs`). `None` — metrics off, or a
    // standalone boot with no dir to read — mounts no route at all.
    scrape: Option<metrics::Provider>,
    // The launch `--api-key`, handed over privately by `RustServer.launch` (it is
    // not a `ServerArgs` field, so it cannot reach `/server_info`). Unset — the
    // case for every server started without the flag — and the listener stays
    // open, as it has always been.
    api_key: ApiKey,
) {
    // Optional Grafana Live push (PENNY_GRAFANA_LIVE_URL): one publisher on this
    // runtime, started here rather than in `build_app` so a router test that
    // drives the assembled app cannot start a second one, and here at the top so
    // it is up before the first request rather than somewhere behind the
    // listener. `None` (metrics off, standalone boot) costs one log line and no
    // task; a scheduler snapshot is handed over as a closure so this module does
    // not depend on the metrics renderer beyond that one call.
    grafana_live::start(
        scrape.clone().map(|provider| {
            Arc::new(move || provider.scheduler_snapshot()) as grafana_live::Snapshot
        }),
        // A second handle on the runtime's shutdown signal: the publisher stops
        // with serving, and the runtime tearing down behind `serve` stops it too.
        shutdown.clone(),
    );

    let chat_formatter = openai::load_chat_support(&server_args);
    let state = Arc::new(AppState {
        senders,
        response_buf,
        server_args: server_args.clone(),
        chat_formatter,
        tokenizer,
        response_activity,
    });
    let app = build_app(state, scrape, api_key);

    // The listener was already bound synchronously in `runtime::start` (so a port
    // conflict fails startup); adopt it into the tokio reactor here.
    let listener = match tokio::net::TcpListener::from_std(listener) {
        Ok(l) => l,
        Err(e) => {
            tracing::error!(error = %e, "failed to adopt pre-bound listener");
            return;
        }
    };
    // `with_connect_info` exposes the peer address to the access-log middleware.
    let serve = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    );
    tokio::select! {
        r = serve => {
            if let Err(e) = r {
                tracing::error!(error = %e, "axum serve exited");
            }
        }
        _ = shutdown.recv_async() => {
            tracing::info!("shutdown: stopping accepts, aborting in-flight handlers");
        }
    }
}

/// Assemble the listener router: every endpoint module merged, the API-key gate
/// over the whole of it, then access logging outside the gate. Split out of
/// [`serve`] so a test can drive the router the listener actually serves on
/// (routing, gate, all of it) without binding a port.
pub(super) fn build_app(
    state: Arc<AppState>,
    scrape: Option<metrics::Provider>,
    api_key: ApiKey,
) -> Router {
    let server_args = state.server_args.clone();
    // Each endpoint module registers its own routes and merges here.
    let router = Router::new()
        .merge(common::routes())
        .merge(native_api::routes())
        .merge(openai::routes())
        .merge(anthropic::routes())
        .merge(metrics::routes(scrape));

    // No body limit, matching the Python server.
    let mut app = router
        .layer(axum::extract::DefaultBodyLimit::disable())
        .with_state(state);

    // Prefill-only KV bootstrap registry. Merged AFTER `with_state` — its
    // router carries its own Arc<Registry> state, so it cannot merge into the
    // Router<Arc<AppState>> above — and BEFORE the gate below, so bootstrap
    // traffic is authorized like everything else.
    if server_args.enable_pd_bootstrap() {
        let (routes, sweeper) = pd_bootstrap::router_and_sweeper();
        tokio::spawn(sweeper); // cancelled with the runtime on shutdown
        app = app.merge(routes);
        tracing::info!("PD KV bootstrap registry mounted on the api listener");
    }

    // The API-key boundary, over the FINAL router: one check, on every route
    // above, before a handler reads a body. Inside the access log below, so a
    // rejection is logged like any other request.
    let app = auth::apply(app, api_key);

    // Apply logging and access log middleware.
    log::apply(app, &server_args)
}
