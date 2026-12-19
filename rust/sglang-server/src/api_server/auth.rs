//! The API-key boundary of the listener — the Rust port of
//! `python/sglang/srt/utils/auth.py::decide_request_auth`.
//!
//! One gate over the FINAL router (mounted by `app::build_app`): it runs after
//! routing but before any handler touches the request body, and it covers every
//! route the listener mounts — including the PD KV bootstrap registry, which is
//! merged after the app state.
//!
//! The policy is copied from Python, not reinvented:
//!
//! * `OPTIONS` and any path starting `/health` or `/metrics` is public, so
//!   liveness probes and Prometheus scrapes never need the secret;
//! * everything else is a *normal* route: with a key configured it requires
//!   `Authorization: Bearer <api_key>` compared in constant time, and without one
//!   it answers unauthenticated, exactly as an unkeyed server always did;
//! * the `admin_optional` / `admin_force` levels of that contract belong to the
//!   control-plane endpoints Python owns (weight updates, profiling, cache
//!   flush, …) — this listener mounts none of them, so an `admin_api_key`
//!   authorizes nothing here and a normal route never accepts it (Python's normal
//!   branch demands `api_key` even when an admin key is also configured).

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::message::config::ApiKey;

/// Install the gate on the assembled listener router. With no key configured the
/// router comes back untouched: an unkeyed server pays for no middleware at all,
/// as Python likewise only adds its own when a key exists.
pub(super) fn apply(app: Router, api_key: ApiKey) -> Router {
    let Some(key) = api_key.into_key() else {
        tracing::debug!("api listener: no api key configured, all routes are open");
        return app;
    };
    tracing::info!(
        "api listener: enforcing the api key on every route except /health*, /metrics* and OPTIONS"
    );
    app.layer(axum::middleware::from_fn_with_state(Arc::new(key), gate))
}

/// One request, one look at its `Authorization` header, no body read.
async fn gate(State(key): State<Arc<String>>, req: Request, next: Next) -> Response {
    if is_public(&req) {
        return next.run(req).await;
    }
    match authorized(req.headers(), &key) {
        true => next.run(req).await,
        false => unauthorized(),
    }
}

/// CORS preflight plus the health/metrics prefixes — by prefix, as Python does,
/// which is what makes `/health_generate` and `/metrics/` public as well.
fn is_public(req: &Request) -> bool {
    let path = req.uri().path();
    *req.method() == Method::OPTIONS || path.starts_with("/health") || path.starts_with("/metrics")
}

/// `Authorization: Bearer <key>`, parsed the way Python parses it (split at the
/// first space, scheme matched case-insensitively, the remainder is the token
/// verbatim) and compared in constant time so a wrong value costs the same
/// however many leading bytes it shares with the key.
fn authorized(headers: &HeaderMap, key: &str) -> bool {
    let Some(authorization) = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let Some((scheme, token)) = authorization.split_once(' ') else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer")
        && constant_time_eq::constant_time_eq(token.as_bytes(), key.as_bytes())
}

/// Python's `ORJSONResponse({"error": "Unauthorized"}, status_code=401)`. The
/// key is never echoed back, so a wrong guess cannot read it.
fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [(CONTENT_TYPE, "application/json")],
        r#"{"error":"Unauthorized"}"#,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::app::{AppState, build_app};
    use crate::api_server::metrics::Provider;
    use crate::message::config::{RuntimeConfig, ServerArgs};
    use crate::tokenizer_manager::wiring::Senders;
    use axum::body::Body;
    use axum::extract::ConnectInfo;
    use axum::http::{Method, Request, StatusCode};
    use tower::util::ServiceExt;

    const KEY: &str = "launch-key-abcdef0123456789";

    /// State whose scheduler side is already gone: the intake receiver is dropped,
    /// so every submit fails fast with a 503 and every route answers — no pipeline
    /// to fake, and no health-probe timer to wait out.
    fn state() -> Arc<AppState> {
        let (tok_manager_tx, intake) = flume::unbounded();
        drop(intake);
        Arc::new(AppState {
            senders: Senders {
                tok_manager_tx,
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

    fn app(api_key: ApiKey) -> Router {
        build_app(state(), None, api_key)
    }

    fn keyed() -> ApiKey {
        ApiKey::new(Some(KEY.to_string()))
    }

    async fn ask(
        app: Router,
        method: Method,
        path: &str,
        header: Option<&str>,
        body: &'static str,
    ) -> Response {
        let mut builder = Request::builder().method(method).uri(path);
        if let Some(header) = header {
            builder = builder.header(AUTHORIZATION, header);
        }
        if !body.is_empty() {
            builder = builder.header(CONTENT_TYPE, "application/json");
        }
        app.oneshot(
            builder
                // The real listener injects the peer address (`with_connect_info`)
                // for the access log that wraps the gate.
                .extension(ConnectInfo(
                    "127.0.0.1:1".parse::<std::net::SocketAddr>().unwrap(),
                ))
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap()
    }

    async fn get(app: Router, path: &str, header: Option<&str>) -> Response {
        ask(app, Method::GET, path, header, "").await
    }

    async fn post(app: Router, path: &str, header: Option<&str>, body: &'static str) -> Response {
        ask(app, Method::POST, path, header, body).await
    }

    async fn text(response: Response) -> String {
        String::from_utf8(
            axum::body::to_bytes(response.into_body(), 1 << 16)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap()
    }

    /// No key = the service this listener replaced: every route answers without
    /// an `Authorization` header.
    #[tokio::test]
    async fn unkeyed_listener_serves_everything() {
        let response = get(app(ApiKey::new(None)), "/get_model_info", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        // The empty key is unset, as Python's truthiness check treats it.
        let response = get(app(ApiKey::new(Some(String::new()))), "/model_info", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        // A real generate reaches the (gone) scheduler: a 503 from submission,
        // not a 401 from a gate nobody configured.
        let response = post(
            app(ApiKey::new(None)),
            "/generate",
            None,
            "{\"text\":\"hi\"}",
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// Absent, wrong, mis-schemed and malformed headers are all a 401 with
    /// Python's body; only the exact bearer token passes.
    #[tokio::test]
    async fn absent_or_wrong_key_is_unauthorized() {
        for header in [
            None,
            Some("Bearer not-the-key"),
            Some("Bearer  launch-key-abcdef0123456789"), // the token IS the remainder
            Some("bearerx launch-key-abcdef0123456789"),
            Some("Basic launch-key-abcdef0123456789"),
            Some("launch-key-abcdef0123456789"),
            Some("Bearer"),
        ] {
            let response = get(app(keyed()), "/get_model_info", header).await;
            assert_eq!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "must reject {header:?}"
            );
            let body = text(response).await;
            assert_eq!(body, r#"{"error":"Unauthorized"}"#);
            assert!(!body.contains(KEY), "the key must not be echoed: {body}");
        }

        let response = get(
            app(keyed()),
            "/get_model_info",
            Some(&format!("Bearer {KEY}")),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        // The scheme is case-insensitive, as in Python.
        let response = get(app(keyed()), "/model_info", Some(&format!("BEARER {KEY}"))).await;
        assert_eq!(response.status(), StatusCode::OK);
    }

    /// Health and metrics stay scrapeable/liveness-able with a key configured,
    /// and a preflight is answered without one. `/health` shares the deep probe
    /// only while `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` is on — a knob read at
    /// router build, so this test accepts either public answer it can produce (the
    /// plain 200, or a probe 503 with no scheduler behind it). What it must never
    /// get is a 401.
    #[tokio::test]
    async fn health_metrics_and_options_are_public() {
        let health = get(app(keyed()), "/health", None).await.status();
        assert!(
            matches!(health, StatusCode::OK | StatusCode::SERVICE_UNAVAILABLE),
            "/health must stay public, got {health}"
        );
        // The deep probe always runs on `/health_generate` regardless of that knob,
        // and this state has no scheduler to answer it: unhealthy, not unauthorized.
        assert_eq!(
            get(app(keyed()), "/health_generate", None).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        for path in ["/metrics", "/metrics/"] {
            let (app, dir) = scraping_app();
            let response = get(app, path, None).await;
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            std::fs::remove_dir_all(dir).ok();
        }
        let response = ask(
            app(keyed()),
            Method::OPTIONS,
            "/v1/chat/completions",
            None,
            "",
        )
        .await;
        assert_ne!(response.status(), StatusCode::UNAUTHORIZED);
    }

    /// Every data route the listener mounts — native generate, the OpenAI
    /// surface, the Anthropic surface, the config endpoints — and even a path
    /// that matches nothing at all, is behind the gate. With the key, a malformed
    /// body is the handler's problem (a 4xx from parsing), never a 401.
    #[tokio::test]
    async fn every_data_route_is_gated() {
        let unauthorized = [
            (Method::POST, "/generate"),
            (Method::PUT, "/generate"),
            (Method::POST, "/v1/completions"),
            (Method::POST, "/v1/chat/completions"),
            (Method::POST, "/v1/responses"),
            (Method::POST, "/v1/messages"),
            (Method::POST, "/v1/messages/count_tokens"),
            (Method::GET, "/v1/models"),
            (Method::GET, "/v1/models/x"),
            (Method::GET, "/server_info"),
            (Method::GET, "/get_model_info"),
            (Method::GET, "/model_info"),
            (Method::GET, "/no-such-route"),
        ];
        for (method, path) in unauthorized {
            let response = ask(app(keyed()), method.clone(), path, None, "{}").await;
            assert_eq!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {path}"
            );
        }

        let authorized = [
            (Method::POST, "/generate"),
            (Method::POST, "/v1/completions"),
            (Method::POST, "/v1/chat/completions"),
            (Method::POST, "/v1/responses"),
            (Method::POST, "/v1/messages"),
            (Method::POST, "/v1/messages/count_tokens"),
            (Method::GET, "/server_info"),
            (Method::GET, "/v1/models"),
        ];
        for (method, path) in authorized {
            let response = ask(
                app(keyed()),
                method.clone(),
                path,
                Some(&format!("Bearer {KEY}")),
                "{not json",
            )
            .await;
            assert_ne!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {path} passed the gate"
            );
        }
    }

    /// The value is readable by nothing but the gate: a config dump — which is
    /// what a boot failure or a tracing line would print — says only that a key
    /// was configured.
    #[test]
    fn debug_never_prints_the_key() {
        let mut cfg = RuntimeConfig::default();
        cfg.rust_server_args.api_key = keyed();
        let dump = format!("{cfg:?}");
        assert!(dump.contains("ApiKey(set)"), "{dump}");
        assert!(!dump.contains(KEY), "the key leaked into Debug: {dump}");
        assert!(!format!("{:?}", RuntimeConfig::default()).contains("ApiKey(set)"));
    }

    /// A `/metrics` router needs a provider, and the provider now needs
    /// nothing but a multiprocess dir to read: a real, empty one stands in —
    /// the valid zero-sample snapshot the reader answers with a bare 200 —
    /// and it lives for the GET, cleaned by the caller. The dir comes back
    /// with the router because "cleaned up after" cannot run while the
    /// scrape still needs the path it was given.
    fn scraping_app() -> (Router, std::path::PathBuf) {
        let dir =
            crate::api_server::metrics::multiproc::test_support::temp_metrics_dir("auth-gate");
        (
            build_app(state(), Some(Provider::new(dir.clone())), keyed()),
            dir,
        )
    }
}
