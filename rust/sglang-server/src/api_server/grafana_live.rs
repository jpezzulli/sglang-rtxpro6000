//! Optional Grafana Live push: the one place this server talks to a dashboard
//! over a socket instead of waiting to be scraped.
//!
//! The feature exists only if the operator says so: [`start`] (called from the
//! top of [`serve`](super::app::serve), so on the API runtime this process already
//! has, and never from the router assembly a test can drive) reads
//! `PENNY_GRAFANA_LIVE_URL` and `PENNY_GRAFANA_LIVE_TOKEN_FILE` and returns without
//! a thread, a read or a connection when neither is set. With both set, one
//! publisher task runs once a second: it takes the scheduler's own Prometheus
//! exposition through
//! [`metrics::Provider::scheduler_snapshot`](super::metrics::Provider), selects the
//! aggregate numbers documented for this channel, and pushes them as one Influx
//! line-protocol text frame. No HTTP polling, no callback into Python, and nothing
//! on the inference path — the numbers come from files the scheduler already
//! writes, read on the blocking pool, one snapshot in flight.
//!
//! Failure stays local. A rejected URL, an unreadable credential, a refused or
//! redirected handshake, a connection that dies, a snapshot that fails: each costs
//! one sanitized warning and a retry behind a bounded backoff, and none of them
//! touches serving or the `/metrics` route. Skipped seconds are not queued either
//! — the channel carries the state of *now*, so a slow second loses a sample
//! rather than building a backlog behind it.
//!
//! Nothing here puts a credential, a credential path, or a raw URL in the log.
//! That is not only a matter of what this module formats: tungstenite traces the
//! *whole serialized handshake request* — `Authorization` included — through the
//! `log` bridge, and it traces the bytes of every frame it reads, so an endpoint
//! that echoes our own credential back is enough to put it in the log after the
//! handshake. Every future that touches this socket, the handshake and the whole
//! session behind it, is therefore polled under a scoped no-op subscriber
//! ([`quiet`]). The publisher's own lifecycle logs stay outside that scope, and
//! global log levels stay exactly as the launch set them.
//!
//! `ws://` (no TLS, credential in the clear) is only for a trusted test or local
//! network. `wss://` verifies the peer with rustls against the bundled webpki
//! roots, and a redirect is an error rather than a follow: a `Location` header is
//! one easy way to end up sending a Bearer token somewhere the operator did not
//! point it.

use std::collections::HashMap;
use std::future::Future;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures::{SinkExt, StreamExt};
use tokio_tungstenite::MaybeTlsStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::{Error as WsError, Message};
use tracing::instrument::WithSubscriber;
use tracing::subscriber::NoSubscriber;
use tracing::{debug, info, warn};

/// The whole of the configuration surface, and both halves are needed: a URL
/// alone would push anonymously, and an unauthenticated push to a channel anybody
/// can name is a metric that anybody can forge.
pub(super) const URL_ENV: &str = "PENNY_GRAFANA_LIVE_URL";
pub(super) const TOKEN_FILE_ENV: &str = "PENNY_GRAFANA_LIVE_TOKEN_FILE";

/// The Grafana Live push route, after any reverse-proxy prefix; one identifier
/// after it is the channel this server publishes to (`pennyroyal` for the verified
/// channel).
const PUSH_PATH: &str = "/api/live/push/";

const TICK: Duration = Duration::from_secs(1);
/// A handshake slower than this is an endpoint that is not there; the backoff
/// below, not the timeout, decides when to try again.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// A write slower than this is a socket that stopped carrying bytes. Cancelling a
/// send mid-frame is only ever a cancelled *send* here: the whole stream is
/// dropped and re-handshaked, so the partial frame cannot be followed by a second
/// half of something else.
const WRITE_TIMEOUT: Duration = Duration::from_secs(2);
/// The budget for the goodbye. An endpoint that has stopped listening must not
/// make our shutdown slower than the write path already allows.
const CLOSE_TIMEOUT: Duration = Duration::from_millis(250);
/// Reconnect pauses, first a second then doubling to a minute: Live push is a
/// convenience rather than a service to page for, and a Grafana that is down
/// should cost a handshake a minute, not a tight loop.
const BACKOFF_FIRST: Duration = Duration::from_secs(1);
const BACKOFF_MAX: Duration = Duration::from_secs(60);
/// Frames that have to go out before a connection counts as a working one, and
/// so earns the short first pause again. A peer that answers the handshake and
/// hangs up (a proxy in front of a stopped Grafana) would otherwise be told, at
/// the `101`, that it is healthy.
const HEALTHY_PUSHES: u32 = 3;
/// The token file's ceiling. A credential is tens of bytes; past this the file
/// is not a credential, and the read stops rather than streaming through it.
const TOKEN_FILE_MAX: usize = 4096;
/// Inbound bounds for a channel this server only ever writes to. Grafana answers
/// a push with small control frames and may echo a frame back, so anything larger
/// is a channel (or a port) that was never meant for this socket: tungstenite says
/// so, the connection is dropped, and the pause below decides when to try again.
const MAX_INBOUND_BYTES: usize = 16 * 1024;

/// Where the numbers come from: the scheduler's exposition bytes, or the reason
/// this one read failed. Boxed rather than naming
/// [`metrics::Provider`](super::metrics::Provider) so that the selection, the
/// formatting and the configuration below are checkable with no multiprocess dir
/// behind them; `app.rs` closes the one provider over its snapshot method.
pub(super) type Snapshot = Arc<dyn Fn() -> Result<Vec<u8>, String> + Send + Sync>;

type Live = tokio_tungstenite::WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

/// A validated endpoint. Deliberately not `Debug`: what the operator typed in
/// `PENNY_GRAFANA_LIVE_URL` is only safe to log once [`validate`] has said so, and
/// even then only the channel part of it is logged, because that is the one piece
/// with a charset that cannot spell a credential.
struct Config {
    url: String,
    channel: String,
    token_file: String,
}

impl Config {
    fn from_env() -> Result<Option<Self>, String> {
        configured(env(URL_ENV)?, env(TOKEN_FILE_ENV)?)
    }
}

/// The pair rule, in one place: both halves or neither.
fn configured(url: Option<String>, token_file: Option<String>) -> Result<Option<Config>, String> {
    match (url, token_file) {
        // Nothing configured: not a warning, the feature is simply absent.
        (None, None) => Ok(None),
        // Half configured either way: the operator meant something, so the one
        // warning says which half is missing. An endpoint with no credential
        // file is not an anonymous endpoint, it is a mistake.
        (Some(_), None) => Err(format!("{URL_ENV} is set without {TOKEN_FILE_ENV}")),
        (None, Some(_)) => Err(format!("{TOKEN_FILE_ENV} is set without {URL_ENV}")),
        (Some(url), Some(token_file)) => {
            let (url, channel) = validate(&url)?;
            Ok(Some(Config {
                url,
                channel,
                token_file,
            }))
        }
    }
}

/// One environment variable, `None` when absent or blank (blank counts as absent,
/// as it does everywhere else on this launch surface).
fn env(name: &str) -> Result<Option<String>, String> {
    match std::env::var_os(name) {
        None => Ok(None),
        Some(value) => match value.into_string() {
            Ok(value) if value.trim().is_empty() => Ok(None),
            Ok(value) => Ok(Some(value)),
            Err(_) => Err(format!("{name} is not valid UTF-8")),
        },
    }
}

/// Reject every URL this channel cannot use, and return it with its channel id.
/// The rules are named and the value is not: an operator who reaches for
/// `wss://admin:grafana@host/…` gets their password back in the log if the warning
/// prints the URL it disliked.
fn validate(url: &str) -> Result<(String, String), String> {
    let bad = |rule: &str| Err(format!("{URL_ENV} {rule}"));
    if !(url.starts_with("ws://") || url.starts_with("wss://")) {
        return bad("must be a ws:// or wss:// URL");
    }
    if url.contains('@') {
        // Credentials in a URL are the one spelling that puts a secret in a place
        // this module promises not to print.
        return bad("must carry no credentials (the credential belongs in the token file)");
    }
    if url.contains('?') || url.contains('#') {
        return bad("must carry no query or fragment");
    }
    if url.chars().any(char::is_whitespace) {
        return bad("must contain no whitespace");
    }
    let Some((_, after_scheme)) = url.split_once("://") else {
        return bad("must name a host");
    };
    // The path keeps its own leading slash, so the route below is matched as a
    // whole segment and not as the tail of a host.
    let Some(slash) = after_scheme.find('/') else {
        return bad(&format!("must carry the path {PUSH_PATH}<channel>"));
    };
    let (authority, path) = (&after_scheme[..slash], &after_scheme[slash..]);
    if !well_formed(authority) {
        return bad("must name a host, and a port if it gives one");
    }
    // A reverse-proxy mount (`wss://host/grafana/api/live/push/pennyroyal`) is the
    // normal deployment, so the route is searched for rather than assumed to start
    // the path. What follows it is one segment and nothing else: a nested path is
    // not a channel id, and the charset is what makes the channel safe to log.
    match path.rsplit_once(PUSH_PATH) {
        Some((_, channel)) if is_channel(channel) => Ok((url.to_owned(), channel.to_owned())),
        _ => bad(&format!("must carry the path {PUSH_PATH}<channel>")),
    }
}

/// A host or bracketed IPv6 literal, and a port if one was given. Anything this
/// authority would not have connected to anyway is better rejected here, where
/// the warning names the rule, than on a socket three minutes from now.
fn well_formed(authority: &str) -> bool {
    let (host, port) = match authority.rsplit_once(':') {
        // `[::1]:3000` splits at the port after the bracket; `[::1]` alone has no
        // port, and a host that already contains a colon is a bare IPv6 literal.
        Some((host, port)) if !host.contains(':') || host.ends_with(']') => (host, Some(port)),
        _ => (authority, None),
    };
    !host.is_empty()
        && host.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'[' | b']' | b':')
        })
        && port.is_none_or(|port| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()))
}

/// A channel id: one segment of the characters a Grafana Live channel is built
/// from, which is also the whole set of characters safe to put in a log.
fn is_channel(channel: &str) -> bool {
    !channel.is_empty()
        && channel
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The credential, off the async runtime. The file is the operator's (mode 0600,
/// rotated by their own tooling): this reads it once at startup, never writes it,
/// and the header value is the only thing that leaves.
///
/// Opened non-blocking, because an operator who points the path at a FIFO would
/// otherwise park a blocking-pool worker in `open` — through the handshake it was
/// meant to feed, and through the shutdown join behind it. What is opened has to
/// be a regular file: a secret mounted through a symlink is still a regular file
/// at the end of it, and a directory or a device is not a credential.
fn credential(path: &str) -> Result<HeaderValue, String> {
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK) // a FIFO must not park this worker in `open`
        .open(path)
        .map_err(|e| io_reason(&e))?;
    let meta = file.metadata().map_err(|e| io_reason(&e))?;
    if !meta.is_file() {
        return Err(format!("{TOKEN_FILE_ENV} is not a regular file"));
    }
    if meta.len() > TOKEN_FILE_MAX as u64 {
        return Err(format!("{TOKEN_FILE_ENV} is too large"));
    }
    // Bounded twice over: the size it claims was checked above, and the read stops
    // one byte past the limit in case the file grew in between. Anything that has
    // to be truncated is not a credential.
    let mut contents = vec![0u8; TOKEN_FILE_MAX + 1];
    let mut read = 0;
    while read < contents.len() {
        match file.read(&mut contents[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(io_reason(&e)),
        }
    }
    if read > TOKEN_FILE_MAX {
        return Err(format!("{TOKEN_FILE_ENV} is too large"));
    }
    let contents = String::from_utf8(contents[..read].to_vec())
        .map_err(|_| format!("{TOKEN_FILE_ENV} is not UTF-8"))?;
    bearer(&contents)
}

/// The reason an IO failure happened, and never the OS message: that one carries
/// the path, and the path is the operator's, not ours to repeat.
fn io_reason(error: &std::io::Error) -> String {
    let why = match error.kind() {
        std::io::ErrorKind::NotFound => "does not exist",
        std::io::ErrorKind::PermissionDenied => "is not readable",
        std::io::ErrorKind::InvalidInput => "is not a usable path",
        _ => "could not be read",
    };
    format!("{TOKEN_FILE_ENV} {why}")
}

async fn credential_on_blocking_pool(path: String) -> Result<HeaderValue, String> {
    match tokio::task::spawn_blocking(move || credential(&path)).await {
        Ok(result) => result,
        // Only a panic in the read itself can land here, and it says nothing
        // about what was in the file.
        Err(_) => Err(format!("{TOKEN_FILE_ENV} could not be read")),
    }
}

/// A `Bearer` header from a token file's contents. Trimmed, because everything
/// that writes a token writes a trailing newline; rejected otherwise, because a
/// value with a newline in it is two headers. The token itself never reaches the
/// message, and the value is marked sensitive so nothing that formats it as a
/// debug header gets to print it either.
fn bearer(contents: &str) -> Result<HeaderValue, String> {
    let token = contents.trim();
    if token.is_empty() {
        return Err("the token file is empty".to_owned());
    }
    if token.contains(['\r', '\n', '\0']) {
        return Err("the token file does not hold one line".to_owned());
    }
    let mut header = format!("Bearer {token}")
        .parse::<HeaderValue>()
        .map_err(|_| "the token is not a valid HTTP header value".to_owned())?;
    // Not the leak fix on its own — tungstenite logs the serialized request, not
    // this value's `Debug` — but the value should not be printable anywhere else
    // either.
    header.set_sensitive(true);
    Ok(header)
}

/// Why tungstenite could not finish a handshake, in a handful of words that are
/// safe to log. Its own `Display` is not: one URL error variant quotes the URL
/// back, and the URL is operator text. A response status is a number, so that much
/// is kept — it is the difference between "Grafana is down" and "the token was
/// refused", which is the thing the operator will ask.
fn ws_reason(error: &WsError) -> String {
    match error {
        WsError::Http(response) => format!(
            "the endpoint answered the handshake with status {}",
            response.status().as_u16()
        ),
        WsError::Io(error) => format!(
            "the socket {}",
            match error.kind() {
                std::io::ErrorKind::ConnectionRefused => "was refused",
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => "timed out",
                std::io::ErrorKind::NotConnected | std::io::ErrorKind::BrokenPipe => "was closed",
                std::io::ErrorKind::PermissionDenied => "could not be opened",
                _ => "could not be used",
            }
        ),
        WsError::Tls(_) => "TLS could not verify the endpoint".to_owned(),
        WsError::Url(_) => "the URL is not one this client can dial".to_owned(),
        WsError::WriteBufferFull(_) => "the socket buffer was full".to_owned(),
        _ => "the handshake was not a WebSocket upgrade".to_owned(),
    }
}

/// Start the publisher if it was asked for, and only if what it needs is here. One
/// warning per misconfiguration, then this module is done with it: Live push
/// disabling itself is never a reason serving changed shape.
pub(super) fn start(scrape: Option<Snapshot>, shutdown: flume::Receiver<()>) {
    let config = match Config::from_env() {
        Ok(Some(config)) => config,
        Ok(None) => return,
        Err(reason) => {
            warn!(%reason, "Grafana Live push disabled");
            return;
        }
    };
    let Some(snapshot) = scrape else {
        warn!(
            channel = %config.channel,
            "{URL_ENV} is set but metrics are off: start with --enable-metrics"
        );
        return;
    };
    info!(channel = %config.channel, "Grafana Live push starting");
    tokio::spawn(publisher(config, snapshot, shutdown));
}

async fn publisher(config: Config, snapshot: Snapshot, shutdown: flume::Receiver<()>) {
    // The credential is read once, up front, on the blocking pool: a file that
    // cannot be read is a misconfiguration, and the answer to one of those is to
    // say it and stop, not to reconnect forever behind a warning nobody reads.
    let token = match credential_on_blocking_pool(config.token_file.clone()).await {
        Ok(header) => header,
        Err(reason) => {
            warn!(%reason, channel = %config.channel, "Grafana Live push disabled");
            return;
        }
    };

    let mut prefill = Prefill::default();
    let mut pause = Duration::ZERO;
    loop {
        let pushed = match handshake(&config.url, token.clone()).await {
            Err(reason) => {
                warn!(%reason, channel = %config.channel, "Grafana Live push is unavailable");
                0
            }
            Ok(mut ws) => {
                info!(channel = %config.channel, "Grafana Live push connected");
                // The session as well as the handshake: what tungstenite logs
                // about a frame it *read* is the endpoint's business, and an
                // endpoint that echoes the authorization it was given (a debug
                // proxy, the wrong port, a support tool) writes our credential
                // into the server log the moment the handshake is over. The
                // lifecycle lines above and below stay outside the scope: this
                // mutes the socket, nothing but the socket.
                let session = quiet(run(&mut ws, &snapshot, &mut prefill, &shutdown)).await;
                if session.shutdown {
                    return; // nothing to reconnect to
                }
                debug!(
                    channel = %config.channel,
                    pushed = session.pushed,
                    "Grafana Live push connection ended"
                );
                session.pushed
            }
        };
        pause = next_pause(pause, pushed);
        // Pause between attempts, and pause interruptibly: shutdown must not have
        // to wait out a backoff it does not care about.
        tokio::select! {
            _ = shutdown.recv_async() => return,
            _ = tokio::time::sleep(pause) => {}
        }
    }
}

/// How long to wait before the next handshake. A connection that pushed is a
/// connection that worked, and earns the first pause again; everything else — a
/// refused socket, and a peer that completes the handshake and hangs up before a
/// frame is out — doubles it up to the ceiling.
fn next_pause(after: Duration, pushed: u32) -> Duration {
    if pushed >= HEALTHY_PUSHES {
        BACKOFF_FIRST
    } else {
        (after * 2).max(BACKOFF_FIRST).min(BACKOFF_MAX)
    }
}

/// Handshake to one endpoint, with the credential in the request, polled under
/// [`quiet`]: what tungstenite says about the request it is about to send is all
/// of it, headers and all.
async fn handshake(url: &str, token: HeaderValue) -> Result<Live, String> {
    let mut request = url
        .into_client_request()
        .map_err(|_| "handshake request".to_owned())?;
    request.headers_mut().insert("authorization", token);
    let config = WebSocketConfig::default()
        .max_message_size(Some(MAX_INBOUND_BYTES))
        .max_frame_size(Some(MAX_INBOUND_BYTES));
    let connected = tokio_tungstenite::connect_async_with_config(request, Some(config), false);
    let (ws, _) = tokio::time::timeout(CONNECT_TIMEOUT, quiet(connected))
        .await
        .map_err(|_| format!("handshake timed out in {CONNECT_TIMEOUT:?}"))?
        .map_err(|e| ws_reason(&e))?;
    Ok(ws)
}

/// Poll a future that touches the Live socket with no subscriber at all, for the
/// duration of each of its polls: [`handshake`] and [`run`] are the two callers,
/// and everything the WebSocket library says about the request it sent, the
/// response it parsed, the frames it read and the close it wrote stays unheard.
///
/// The leak this closes is not ours. Tungstenite traces the serialized handshake
/// request, `Authorization` included, and it traces received frame bytes, both with
/// `log` — and `tracing`'s log bridge asks the *current* dispatcher whether a
/// record is wanted. So a no-op subscriber on the socket's own futures is enough:
/// `NoSubscriber` answers `Interest::never()` when a callsite registers and `false`
/// to `enabled`, which are precisely the two questions the native macros and the
/// bridge ask. [`WithSubscriber`] installs it per poll rather than per task, so no
/// thread guard is held across an await, no global level moves, and the rest of the
/// server's logging — including this module's, from [`start`] down — is untouched.
fn quiet<F: Future>(socket: F) -> impl Future<Output = F::Output> {
    socket.with_subscriber(NoSubscriber::new())
}

/// How one connected session ended: whether it was asked to, and how many frames
/// the endpoint actually got.
struct Session {
    pushed: u32,
    shutdown: bool,
}

/// Push once a second until the connection dies or shutdown fires.
async fn run(
    ws: &mut Live,
    snapshot: &Snapshot,
    prefill: &mut Prefill,
    shutdown: &flume::Receiver<()>,
) -> Session {
    let mut tick = tokio::time::interval(TICK);
    // The one backlog rule: a second that was missed is a second that never
    // happened, so the publisher neither queues it nor races to catch up.
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    tick.tick().await; // `interval` is ready at once; the channel is per-second from now
    let mut pushed = 0;
    loop {
        tokio::select! {
            // The read arm is what keeps the connection honest: a Live keepalive
            // ping is answered by tungstenite from the read that saw it (a pong
            // the socket would not take goes out with the next write, which is
            // never more than a second away), and a close frame or a server that
            // vanished is noticed here rather than at the next push. Anything the
            // endpoint sends unprompted is a reply to a channel we only write to:
            // read, and thrown away.
            frame = ws.next() => match frame {
                Some(Ok(Message::Close(_))) => {
                    goodbye(ws).await;
                    return Session { pushed, shutdown: false };
                }
                Some(Err(_)) | None => return Session { pushed, shutdown: false },
                Some(Ok(_)) => {}
            },
            _ = shutdown.recv_async() => {
                goodbye(ws).await;
                return Session { pushed, shutdown: true };
            },
            _ = tick.tick() => {
                let Some(line) = push_once(snapshot, prefill).await else { continue };
                if !matches!(
                    tokio::time::timeout(WRITE_TIMEOUT, ws.send(Message::text(line))).await,
                    Ok(Ok(()))
                ) {
                    // A socket that would not take a frame in the budget gets no
                    // goodbye: it is the reason the frame did not arrive.
                    return Session { pushed, shutdown: false };
                }
                pushed += 1;
            }
        }
    }
}

/// Say goodbye within a budget: an endpoint that is gone must not make our own
/// shutdown slower than the write path already lets it be.
async fn goodbye(ws: &mut Live) {
    let _ = tokio::time::timeout(CLOSE_TIMEOUT, ws.close(None)).await;
}

/// One frame's bytes, or `None` when this second has nothing honest to say: a
/// snapshot that failed, panicked, was unreadable, or reported none of the
/// families this channel reads. An empty snapshot is deliberately the same as a
/// failed one — ten zeros that came from nowhere read as an idle, healthy server,
/// which is the lie this whole module has to avoid telling.
async fn push_once(snapshot: &Snapshot, prefill: &mut Prefill) -> Option<String> {
    let read = snapshot.clone();
    let bytes = tokio::task::spawn_blocking(move || read())
        .await
        .ok()?
        .ok()?;
    let values = select(&bytes)?;
    let at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    Some(line(
        &values,
        prefill.rate(values.prefill_total, Instant::now()),
        at,
    ))
}

/// The selected numbers of one snapshot, or `None` when it carried none of the
/// families this channel reads as a usable total. That is the guard against the
/// false idle server:
/// an exposition that was empty, undecodable, all-other-families or all-other-ranks
/// says nothing about this scheduler, and ten zeros fabricated from it would read
/// as one that was healthy and doing nothing. Undecodable bytes are only ever a
/// model name's problem, never a number's.
///
/// A snapshot can carry one series per independent data-parallel replica, so each
/// field is aggregated across the distinct `dp_rank` values it appears under,
/// counting every replica once and letting the exposition's ordering decide nothing:
/// additive gauges and the prefill-compute counter are summed, and the two
/// speculative-decoding numbers are averaged over the replicas that report them
/// (see [`Values`]). A series with no `dp_rank` label is the ordinary one-replica
/// case and forms a single group on its own, which reproduces the old
/// take-one-value result exactly.
fn select(bytes: &[u8]) -> Option<Values> {
    // The first value seen for each `(field, dp_rank)`: one number per field per
    // independent replica, so a duplicated label set cannot be counted twice while
    // the order the replicas were emitted in decides nothing. The absent `dp_rank`
    // is the empty key, the single-replica group.
    let mut per_rank: HashMap<(Field, String), f64> = HashMap::new();
    // The `priority` a replica's own scalar reports — its base. A nonempty value
    // here is an operator's `--extra-metric-labels`, not a breakdown level, so a
    // queue total carrying that same value is a total too. Absent means unrecorded.
    let mut base: HashMap<String, String> = HashMap::new();
    // Queue totals whose nonempty `priority` could not be matched yet because this
    // replica's scalar had not been read when the line came first.
    let mut deferred: Vec<(Field, String, f64, String)> = Vec::new();
    for line in String::from_utf8_lossy(bytes).lines() {
        let Some((name, labels, value)) = parse(line) else {
            continue;
        };
        if !owning_rank(&labels) || !value.is_finite() {
            // A `tp_rank`/`pp_rank` other than zero is another replica's number,
            // and `NaN`/`±Inf` have no spelling in line protocol: publishing one
            // would take the whole frame down with it. `dp_rank` is the opposite:
            // every data-parallel rank is a real replica whose number belongs in
            // the aggregate, so it is not filtered here but grouped on below.
            continue;
        }
        let field = match name {
            "sglang:gen_throughput" => Field::GenTps,
            "sglang:num_running_reqs" => Field::Running,
            "sglang:num_queue_reqs" => Field::Queued,
            "sglang:kv_used_tokens" => Field::KvUsed,
            "sglang:max_total_num_tokens" => Field::KvCapacity,
            "sglang:hicache_host_used_tokens" => Field::HiCacheUsed,
            "sglang:hicache_host_total_tokens" => Field::HiCacheCapacity,
            "sglang:spec_accept_rate" => Field::AcceptRate,
            "sglang:spec_accept_length" => Field::AcceptLength,
            // The exact name and the exact mode:
            // `sglang:dp_cooperation_realtime_tokens_total` is a different family
            // whose name merely ends in this one, and this family's `decode` and
            // `prefill_cache` children are not prefill compute.
            "sglang:realtime_tokens_total" if label(&labels, "mode") == "prefill_compute" => {
                Field::Prefill
            }
            _ => continue,
        };
        let rank = label(&labels, "dp_rank");
        let priority = label(&labels, "priority");
        // Only the two queue families split into a total (`priority` absent or
        // empty) plus a breakdown per priority level, so a nonempty priority is
        // meaningless for them UNLESS it equals this replica's own base — an
        // operator may stamp every series with `priority`, and the queue total then
        // carries that too. A scalar has no such breakdown, so it is kept whatever
        // its `priority` says, and it is what reveals that base. A nonempty queue
        // priority that is neither matched nor matchable is a real breakdown, and a
        // snapshot that reported nothing but one is still the no-data it was, not
        // ten zeros.
        let matched_base = base.get(rank).is_some_and(|was| was == priority);
        if priority.is_empty() || !matches!(field, Field::Running | Field::Queued) {
            if !priority.is_empty() {
                base.entry(rank.to_owned())
                    .or_insert_with(|| priority.to_owned());
            }
            per_rank.entry((field, rank.to_owned())).or_insert(value);
        } else if matched_base {
            per_rank.entry((field, rank.to_owned())).or_insert(value);
        } else {
            deferred.push((field, rank.to_owned(), value, priority.to_owned()));
        }
    }
    // Resolve the deferred queue totals now that every scalar has reported its
    // replica's base: accept only the ones that match, and only where that replica
    // did not also report a plain empty-priority total (which was taken directly).
    for (field, rank, value, priority) in deferred {
        if base.get(&rank).is_some_and(|was| *was == priority) {
            per_rank.entry((field, rank)).or_insert(value);
        }
    }
    if per_rank.is_empty() {
        // Not one usable number from any family this channel reads: nothing honest
        // to push, so no frame — see the false-idle guard on this function.
        return None;
    }

    // Fold the per-replica values into one number per field: a sum for the
    // quantities that add across replicas, a mean for the two rates whose true
    // per-window weight the exposition does not carry. A field no replica reported
    // stays absent, exactly as a family the scheduler never wrote.
    let mut sums: HashMap<Field, (f64, usize)> = HashMap::new();
    for ((field, _), value) in per_rank {
        let slot = sums.entry(field).or_insert((0.0, 0));
        slot.0 += value;
        slot.1 += 1;
    }
    let summed = |field: Field| sums.get(&field).map(|(total, _)| *total);
    let averaged = |field: Field| sums.get(&field).map(|(total, n)| *total / *n as f64);
    let mut out = Values::default();
    out.gen_tps = summed(Field::GenTps);
    out.running = summed(Field::Running);
    out.queued = summed(Field::Queued);
    out.kv_used = summed(Field::KvUsed);
    out.kv_capacity = summed(Field::KvCapacity);
    out.hicache_used = summed(Field::HiCacheUsed);
    out.hicache_capacity = summed(Field::HiCacheCapacity);
    out.prefill_total = summed(Field::Prefill);
    out.accept_rate = averaged(Field::AcceptRate);
    out.accept_length = averaged(Field::AcceptLength);
    Some(out)
}

/// One reported field, and (by [`select`]'s fold) whether it adds or averages
/// across data-parallel replicas. Merely the key of the per-replica accumulator.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Field {
    GenTps,
    Prefill,
    Running,
    Queued,
    KvUsed,
    KvCapacity,
    HiCacheUsed,
    HiCacheCapacity,
    AcceptRate,
    AcceptLength,
}

/// The published numbers as they were reported, already aggregated across the
/// snapshot's data-parallel replicas (see [`select`]: additive numbers summed, the
/// two speculative-decoding numbers averaged over the replicas that report them).
/// A family the scheduler never wrote is absent rather than zero — hicache and
/// speculative decoding create theirs only when the feature is on — and the zeros
/// are the caller's to interpret, see [`reported`].
#[derive(Default)]
struct Values {
    gen_tps: Option<f64>,
    // A per-replica average, not a window-weighted rate: the exposition carries the
    // two speculative-decoding gauges already reduced to a rate and a length, with
    // no accepted/proposed token counters to weight them back together by, so the
    // honest aggregate over replicas is their unweighted mean.
    accept_rate: Option<f64>,
    accept_length: Option<f64>,
    prefill_total: Option<f64>,
    running: Option<f64>,
    queued: Option<f64>,
    kv_used: Option<f64>,
    kv_capacity: Option<f64>,
    hicache_used: Option<f64>,
    hicache_capacity: Option<f64>,
}

/// `name{a="1",b="two"} 3.5` into its parts. Comment lines, blank lines and
/// anything that does not end in a number are not samples. Neither is a line with
/// an explicit trailing timestamp: this exposition never writes one, and reading
/// its `1700000000…` as a value would be a wrong number rather than a missing one.
fn parse(line: &str) -> Option<(&str, Vec<(&str, &str)>, f64)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let (head, value) = line.rsplit_once(char::is_whitespace)?;
    let (name, labels) = match head.split_once('{') {
        Some((name, labels)) => (name, labels_of(labels.strip_suffix('}')?)?),
        None => (head, Vec::new()),
    };
    Some((name, labels, value.parse().ok()?))
}

/// `a="1",b=\"2"` into pairs. Values stay as the exposition escaped them: this
/// only ever compares a label value against a rank number or a mode name, and a
/// `\"` inside a model name must not be allowed to move the boundary of the next
/// label and mis-select a series.
fn labels_of(section: &str) -> Option<Vec<(&str, &str)>> {
    let bytes = section.as_bytes();
    let mut out = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let name_at = at;
        while bytes[at] != b'=' {
            at += 1;
            if at == bytes.len() {
                return Some(out); // trailing junk: the pairs read so far are real
            }
        }
        let name = &section[name_at..at];
        at += 1;
        if bytes.get(at) != Some(&b'"') {
            return None; // a label value is always quoted
        }
        at += 1;
        let value_at = at;
        while at < bytes.len() {
            match bytes[at] {
                b'"' => break,
                // An escape protects the byte after it, a `\"` included.
                b'\\' => at += 1,
                _ => {}
            }
            at += 1;
        }
        if at == bytes.len() {
            return None; // unterminated value
        }
        out.push((name, &section[value_at..at]));
        at += 1;
        while bytes.get(at) == Some(&b',') {
            at += 1;
        }
    }
    Some(out)
}

fn label<'a>(labels: &[(&'a str, &'a str)], key: &str) -> &'a str {
    labels
        .iter()
        .find(|(k, _)| *k == key)
        .map_or("", |(_, v)| v)
}

/// One owning rank per replica set: a series that declares `tp_rank` or `pp_rank`
/// is the server's own number only at rank zero of that dimension, and nothing
/// here is ever multiplied by the tensor-parallel width — a rank's gauge is that
/// rank's view of one shared cache, not a share of it.
fn owning_rank(labels: &[(&str, &str)]) -> bool {
    !labels
        .iter()
        .any(|(k, v)| (*k == "tp_rank" || *k == "pp_rank") && *v != "0")
}

/// A number as the scheduler reported it, or the zero its own `MetricsStats`
/// carries for a gauge that was never set: a feature that is off reports nothing,
/// and the channel's field set is fixed for this supported profile.
fn reported(value: Option<f64>) -> f64 {
    value.filter(|v| v.is_finite()).unwrap_or(0.0)
}

/// A 0..1 ratio: a missing operand, a denominator of zero (a cache that reported
/// no capacity) and a non-finite quotient all say nothing, which is zero here, and
/// a numerator that overran its denominator reports full rather than 1.04.
fn ratio(used: Option<f64>, total: Option<f64>) -> f64 {
    match (reported(used), reported(total)) {
        (used, total) if total > 0.0 => (used / total).clamp(0.0, 1.0),
        _ => 0.0,
    }
}

/// The frame: measurement `inference`, ten aggregate float fields, no tags at all
/// (no model name, no prompt, no host — a channel anybody who knows the URL can
/// push to is not where request detail belongs), and the send time in nanoseconds.
/// Every field is present every second, because a Live channel whose columns change
/// shape underneath a panel is a broken panel.
fn line(values: &Values, prefill_tps: f64, at_ns: u128) -> String {
    format!(
        concat!(
            "inference generation_tps={},prefill_tps={},running={},queued={},",
            "kv_usage={},hicache_usage={},kv_used_tokens={},kv_capacity_tokens={},",
            "acceptance_rate={},acceptance_length={} {}\n"
        ),
        reported(values.gen_tps),
        prefill_tps,
        reported(values.running),
        reported(values.queued),
        ratio(values.kv_used, values.kv_capacity),
        ratio(values.hicache_used, values.hicache_capacity),
        reported(values.kv_used),
        reported(values.kv_capacity),
        // The rate is already a fraction of the drafts proposed, so the range
        // guard costs one more call to `ratio` and nothing else.
        ratio(values.accept_rate, Some(1.0)),
        reported(values.accept_length),
        at_ns,
    )
}

/// The baseline of the one number no single snapshot can carry:
/// `realtime_tokens_total` is cumulative, so prefill throughput is its delta over
/// the *real* span between two reads — not the tick period, which is what drifts
/// when a snapshot is slow or a second is skipped, and a drifted denominator is a
/// wrong rate rather than a missing one.
#[derive(Default)]
struct Prefill {
    baseline: Option<(f64, Instant)>,
}

impl Prefill {
    fn rate(&mut self, total: Option<f64>, now: Instant) -> f64 {
        let Some(total) = total else {
            return 0.0; // not reported this second: leave the baseline where it is
        };
        let mut rate = 0.0;
        if let Some((was, at)) = self.baseline {
            let elapsed = now.saturating_duration_since(at).as_secs_f64();
            // A smaller value is a reset collector — a scheduler restart counts
            // its own tokens from zero again — for which the window is real and
            // the delta is nonsense: this second says nothing and re-bases. Same
            // for a span of zero, which would divide the delta by nothing.
            if total >= was && elapsed.is_finite() && elapsed > 0.0 {
                rate = (total - was) / elapsed;
            }
        }
        self.baseline = Some((total, now));
        rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scheduler's own label set at the owning rank, as the reader sorts it.
    const OWNER: &str = concat!(
        "engine_type=\"unified\",model_name=\"Qwen3-Next\",",
        "moe_ep_rank=\"0\",pp_rank=\"0\",tp_rank=\"0\""
    );

    /// A token that is not a real one, and easy to spot if it ever turns up in a
    /// message that should not have carried it.
    const TOKEN: &str = "opaque-value";

    fn exposition() -> String {
        [
            ("sglang:gen_throughput", "131.5"),
            ("sglang:num_running_reqs", "12"),
            ("sglang:num_queue_reqs", "3"),
            ("sglang:kv_used_tokens", "4096"),
            ("sglang:max_total_num_tokens", "16384"),
            ("sglang:hicache_host_used_tokens", "1024"),
            ("sglang:hicache_host_total_tokens", "4096"),
            ("sglang:spec_accept_rate", "0.75"),
            ("sglang:spec_accept_length", "2.5"),
            (
                "sglang:realtime_tokens_total{mode=\"prefill_compute\"}",
                "1000",
            ),
        ]
        .into_iter()
        .map(|(name, value)| format!("# TYPE {name} gauge\n{name}{{{OWNER}}} {value}\n"))
        .collect()
    }

    fn selected() -> Values {
        select(exposition().as_bytes()).expect("a snapshot with samples")
    }

    #[test]
    fn line_carries_the_documented_schema() {
        let out = line(&selected(), 42.0, 1_700_000_000_123_456_789);
        assert_eq!(
            out,
            "inference generation_tps=131.5,prefill_tps=42,running=12,queued=3,kv_usage=0.25,\
             hicache_usage=0.25,kv_used_tokens=4096,kv_capacity_tokens=16384,acceptance_rate=0.75,\
             acceptance_length=2.5 1700000000123456789\n"
        );
        // Measurement, fields, timestamp: three parts, so there is no tag
        // section, and every field is a number (no quotes anywhere in a payload
        // that is allowed no strings).
        let parts: Vec<&str> = out.trim_end().split(' ').collect();
        assert_eq!(parts[0], "inference");
        assert_eq!(parts.len(), 3);
        assert!(!out.contains('"'), "{out}");
        assert_eq!(parts[2].len(), 19, "nanoseconds since the epoch");
        assert_eq!(
            parts[1]
                .split(',')
                .map(|field| field.split_once('=').unwrap().0)
                .collect::<Vec<_>>(),
            [
                "generation_tps",
                "prefill_tps",
                "running",
                "queued",
                "kv_usage",
                "hicache_usage",
                "kv_used_tokens",
                "kv_capacity_tokens",
                "acceptance_rate",
                "acceptance_length",
            ],
            "the stable field set, in the documented order"
        );
    }

    #[test]
    fn an_unreported_number_is_the_schedulers_zero_not_a_missing_field() {
        // Hierarchical cache off, no speculative decoding, no capacity reported.
        let out = line(&Values::default(), 0.0, 1);
        for field in [
            "hicache_usage=0",
            "kv_usage=0",
            "kv_capacity_tokens=0",
            "acceptance_rate=0",
            "acceptance_length=0",
        ] {
            assert!(out.contains(field), "{out}");
        }
    }

    #[test]
    fn a_ratio_needs_a_denominator_and_stays_in_range() {
        assert_eq!(ratio(Some(1.0), None), 0.0);
        assert_eq!(ratio(Some(1.0), Some(0.0)), 0.0);
        assert_eq!(ratio(Some(1.0), Some(f64::NAN)), 0.0);
        assert_eq!(ratio(Some(3.0), Some(2.0)), 1.0, "over-full reads as full");
        assert_eq!(ratio(Some(-1.0), Some(2.0)), 0.0);
        assert_eq!(ratio(Some(0.75), Some(1.0)), 0.75);
    }

    #[test]
    fn selection_is_exact_and_takes_one_owning_rank() {
        let text = [
            &format!("sglang:realtime_tokens_total{{mode=\"prefill_compute\",{OWNER}}} 100")[..],
            &format!(
                "sglang:dp_cooperation_realtime_tokens_total{{mode=\"prefill_compute\",{OWNER}}} 99"
            ),
            &format!("sglang:realtime_tokens_total{{mode=\"decode\",{OWNER}}} 98"),
            &format!("sglang:realtime_tokens_total{{mode=\"prefill_cache\",{OWNER}}} 97"),
            &format!("sglang:max_total_num_tokens_swa{{{OWNER}}} 96"),
            &format!("sglang:kv_used_tokens{{tp_rank=\"1\",pp_rank=\"0\",{OWNER}}} 95"),
            &format!("sglang:kv_used_tokens{{tp_rank=\"0\",pp_rank=\"0\",{OWNER}}} 94"),
            &format!("sglang:gen_throughput{{pp_rank=\"2\",{OWNER}}} 93"),
            &format!("sglang:gen_throughput{{{OWNER}}} 92"),
            &format!("sglang:spec_accept_length{{{OWNER}}} 2.5"),
        ]
        .join("\n");
        let values = select(text.as_bytes()).unwrap();
        assert_eq!(
            values.kv_used,
            Some(94.0),
            "the owning rank, not the first line"
        );
        assert_eq!(values.gen_tps, Some(92.0), "pipeline rank zero");
        assert_eq!(
            values.prefill_total,
            Some(100.0),
            "the cooperative family is a different family, and only compute counts"
        );
        assert_eq!(
            values.kv_capacity, None,
            "the swa gauge is a different family"
        );
        assert_eq!(
            values.accept_length,
            Some(2.5),
            "tokens per step, as reported"
        );
    }

    /// Regression: two independent data-parallel replicas must each be counted once
    /// whatever order the exposition emitted them in. The old first-wins selector
    /// published the idle replica's `0` or the active one's `125` for `gen_tps`, and
    /// `100` or `300` for the KV capacity, purely on input order.
    #[test]
    fn independent_dp_ranks_aggregate_once_each_whatever_their_order() {
        // `dp_rank` 0 is idle, `dp_rank` 1 is active, and the two report uneven
        // totals. Also present: a non-owner (`tp_rank="1"`) series, an identical
        // duplicate total, and a per-priority breakdown, none of which may be
        // counted. The speculative gauges are reported by different subsets of the
        // replicas on purpose, so each averages over the replicas that report it.
        let mut lines = vec![
            "sglang:gen_throughput{dp_rank=\"0\"} 0".to_owned(),
            "sglang:gen_throughput{dp_rank=\"1\"} 125".to_owned(),
            "sglang:num_running_reqs{dp_rank=\"0\",priority=\"\"} 3".to_owned(),
            "sglang:num_running_reqs{dp_rank=\"0\",priority=\"\"} 3".to_owned(),
            "sglang:num_running_reqs{dp_rank=\"0\",priority=\"high\"} 5".to_owned(),
            "sglang:num_running_reqs{dp_rank=\"1\",priority=\"\"} 2".to_owned(),
            "sglang:max_total_num_tokens{dp_rank=\"0\"} 100".to_owned(),
            "sglang:max_total_num_tokens{dp_rank=\"1\"} 300".to_owned(),
            "sglang:kv_used_tokens{dp_rank=\"0\"} 40".to_owned(),
            "sglang:kv_used_tokens{dp_rank=\"1\"} 60".to_owned(),
            "sglang:kv_used_tokens{tp_rank=\"1\",dp_rank=\"1\"} 9999".to_owned(),
            "sglang:spec_accept_rate{dp_rank=\"0\"} 0.25".to_owned(),
            "sglang:spec_accept_rate{dp_rank=\"1\"} 0.75".to_owned(),
            "sglang:spec_accept_length{dp_rank=\"1\"} 3".to_owned(),
            "sglang:realtime_tokens_total{mode=\"prefill_compute\",dp_rank=\"0\"} 10".to_owned(),
            "sglang:realtime_tokens_total{mode=\"prefill_compute\",dp_rank=\"1\"} 30".to_owned(),
            "sglang:realtime_tokens_total{mode=\"prefill_compute\",dp_rank=\"1\"} 30".to_owned(),
        ];
        let forward = select(lines.join("\n").as_bytes()).unwrap();
        lines.reverse();
        let reversed = select(lines.join("\n").as_bytes()).unwrap();

        for values in [forward, reversed] {
            // Additive gauges and the prefill counter sum once per replica: the
            // duplicate adds nothing, the breakdown and the non-owner add nothing.
            assert_eq!(values.gen_tps, Some(125.0), "0 + 125, not the first line");
            assert_eq!(values.running, Some(5.0), "3 + 2, one each");
            assert_eq!(values.prefill_total, Some(40.0), "10 + 30, deduped");
            // KV usage comes from summed used and summed capacity, not the mean of
            // each replica's ratio (which would be 0.3 here, not 0.25).
            assert_eq!(values.kv_used, Some(100.0), "40 + 60, non-owner dropped");
            assert_eq!(
                values.kv_capacity,
                Some(400.0),
                "100 + 300, not the first line"
            );
            assert_eq!(
                ratio(values.kv_used, values.kv_capacity),
                0.25,
                "over the sums"
            );
            // Per-replica averages, each over the replicas that reported that gauge.
            assert_eq!(values.accept_rate, Some(0.5), "mean of 0.25 and 0.75");
            assert_eq!(values.accept_length, Some(3.0), "one replica reported it");
            assert_eq!(values.queued, None, "no replica reported it");
            assert_eq!(values.hicache_used, None);
            assert_eq!(values.hicache_capacity, None);
            // The published ratio field agrees with the summed numerator/denominator.
            let frame = line(&values, 0.0, 1);
            assert!(
                frame.contains("kv_used_tokens=100,kv_capacity_tokens=400"),
                "{frame}"
            );
            assert!(frame.contains("kv_usage=0.25,"), "{frame}");
        }
    }

    /// Regression: `--extra-metric-labels '{"priority":"production"}'` stamps that
    /// label on every series, so a blanket skip of any nonempty `priority` used to
    /// drop the whole dashboard. The scalar base then makes the queue total that
    /// carries it a total, while a genuine per-priority breakdown (`low`) still
    /// counts for nothing — in either emission order.
    #[test]
    fn a_custom_priority_label_keeps_scalars_and_matches_queue_totals() {
        let mut lines = vec![
            "sglang:num_running_reqs{dp_rank=\"0\",priority=\"production\"} 3".to_owned(),
            "sglang:num_running_reqs{dp_rank=\"0\",priority=\"low\"} 9".to_owned(),
            "sglang:gen_throughput{dp_rank=\"0\",priority=\"production\"} 125".to_owned(),
            "sglang:max_total_num_tokens{dp_rank=\"0\",priority=\"production\"} 400".to_owned(),
            "sglang:realtime_tokens_total{mode=\"prefill_compute\",dp_rank=\"0\",priority=\"production\"} 10"
                .to_owned(),
        ];
        let forward = select(lines.join("\n").as_bytes()).unwrap();
        lines.reverse();
        let reversed = select(lines.join("\n").as_bytes()).unwrap();
        for values in [forward, reversed] {
            // Every scalar is kept despite the custom label; the queue total whose
            // `priority` equals the replica's base survives, the breakdown does not.
            assert_eq!(
                values.gen_tps,
                Some(125.0),
                "scalar kept whatever its label"
            );
            assert_eq!(values.kv_capacity, Some(400.0), "scalar kept, not None");
            assert_eq!(values.prefill_total, Some(10.0));
            assert_eq!(
                values.running,
                Some(3.0),
                "the base-matched total, not the `low` breakdown"
            );
        }
    }

    #[test]
    fn only_prefill_compute_feeds_the_rate() {
        let with_a_counter = |labels: &str| {
            let text = format!(
                "sglang:gen_throughput{{{OWNER}}} 1\nsglang:realtime_tokens_total{{{labels}}} 90\n"
            );
            select(text.as_bytes()).unwrap().prefill_total
        };
        assert_eq!(
            with_a_counter("mode=\"prefill_compute\",{OWNER}"),
            Some(90.0)
        );
        assert_eq!(with_a_counter("mode=\"decode\",{OWNER}"), None);
        assert_eq!(with_a_counter("mode=\"prefill_cache\",{OWNER}"), None);
        // The family with no `mode` label at all is not a compute child either.
        assert_eq!(with_a_counter(OWNER), None);
    }

    #[test]
    fn a_snapshot_with_nothing_to_say_is_nothing_to_push() {
        assert!(select(b"").is_none());
        let help_only = b"# HELP sglang:gen_throughput t\n# TYPE sglang:gen_throughput gauge\n";
        assert!(select(help_only).is_none());
        // Not a sample either: a value that is not a number, and a line with a
        // timestamp on it (which would otherwise read as a huge one).
        assert!(select(b"sglang:gen_throughput{tp_rank=\"0\"} \"x\"\n").is_none());
        assert!(select(b"sglang:gen_throughput{tp_rank=\"0\"} 1 1700000000000\n").is_none());
        assert!(select(b"sglang:gen_throughput\n").is_none());
        // Samples that are not this channel's, and samples that belong to another
        // replica, are both nothing to push.
        assert!(select(b"sglang:routing_time_seconds{tp_rank=\"0\"} 1\n").is_none());
        assert!(select(b"sglang:gen_throughput{tp_rank=\"3\"} 1\n").is_none());
        // A per-priority breakdown of a read family is that family appearing, but
        // not a usable total: a snapshot whose only line is one is no-data, not the
        // ten-zero idle frame the old first-wins flag used to publish.
        assert!(select(b"sglang:num_running_reqs{dp_rank=\"1\",priority=\"1\"} 5\n").is_none());
        // A `NaN` gauge is a real sample with nowhere to go, and it takes nothing
        // else down: the other field on the same snapshot still says its number.
        let values = select(
            b"sglang:spec_accept_rate{tp_rank=\"0\"} NaN\nsglang:gen_throughput{tp_rank=\"0\"} 1\n",
        )
        .unwrap();
        assert_eq!(values.accept_rate, None);
        assert_eq!(values.gen_tps, Some(1.0));
    }

    #[test]
    fn labels_survive_escaped_quotes_in_their_neighbours() {
        let (name, labels, value) =
            parse("sglang:gen_throughput{model_name=\"a\\\"b\",tp_rank=\"0\"} 7").unwrap();
        assert_eq!(name, "sglang:gen_throughput");
        assert_eq!(value, 7.0);
        assert_eq!(label(&labels, "model_name"), "a\\\"b");
        assert!(owning_rank(&labels));
        // An escaped quote is a character of its own value, not the end of it:
        // the label after it is still where it was.
        let (_, labels, _) =
            parse("sglang:gen_throughput{model_name=\"a\\\"b\",tp_rank=\"1\"} 7").unwrap();
        assert_eq!(label(&labels, "model_name"), "a\\\"b");
        assert_eq!(label(&labels, "tp_rank"), "1");
        assert!(!owning_rank(&labels));
        // A value that never closes is not a label section at all.
        assert!(parse("sglang:gen_throughput{tp_rank=\"0").is_none());
        assert!(parse("sglang:gen_throughput{tp_rank=0} 7").is_none());
    }

    #[test]
    fn the_rate_is_a_delta_over_real_elapsed_time() {
        let t = Instant::now();
        let mut prefill = Prefill::default();
        assert_eq!(prefill.rate(Some(100.0), t), 0.0, "no window yet");
        assert_eq!(prefill.rate(Some(150.0), t + Duration::from_secs(2)), 25.0);
        // A slow snapshot that skipped seconds widened the window with it.
        assert_eq!(prefill.rate(Some(250.0), t + Duration::from_secs(6)), 25.0);
        assert_eq!(
            prefill.rate(Some(9.0), t + Duration::from_secs(7)),
            0.0,
            "reset"
        );
        assert_eq!(
            prefill.rate(Some(29.0), t + Duration::from_secs(9)),
            10.0,
            "re-based"
        );
        assert_eq!(
            prefill.rate(None, t + Duration::from_secs(20)),
            0.0,
            "not reported"
        );
        assert_eq!(
            prefill.rate(Some(49.0), t + Duration::from_secs(22)),
            (49.0 - 29.0) / 13.0,
            "a missing second stretched the window, it did not lose the baseline"
        );
        assert_eq!(
            prefill.rate(Some(49.0), t),
            0.0,
            "never a negative rate, never a rewind"
        );
    }

    #[test]
    fn the_url_and_the_token_are_a_pair() {
        // Both, or neither: a URL on its own is not an anonymous endpoint.
        let config = configured(
            Some("wss://grafana.local/api/live/push/pennyroyal".to_owned()),
            Some("/run/secrets/grafana_token".to_owned()),
        )
        .unwrap()
        .expect("a configured endpoint");
        assert_eq!(config.url, "wss://grafana.local/api/live/push/pennyroyal");
        assert_eq!(config.channel, "pennyroyal");
        assert_eq!(config.token_file, "/run/secrets/grafana_token");
        assert!(configured(None, None).unwrap().is_none(), "off, silently");
        // Either half on its own: one warning, and it says which half is missing.
        assert_eq!(
            configured(Some("wss://h/api/live/push/pennyroyal".to_owned()), None)
                .map(|_| ())
                .unwrap_err(),
            format!("{URL_ENV} is set without {TOKEN_FILE_ENV}")
        );
        assert_eq!(
            configured(None, Some("/run/secrets/grafana_token".to_owned()))
                .map(|_| ())
                .unwrap_err(),
            format!("{TOKEN_FILE_ENV} is set without {URL_ENV}")
        );
    }

    #[test]
    fn the_url_rule_names_itself_and_never_repeats_what_it_rejected() {
        for url in [
            "wss://user:opaque@grafana.local:3000/api/live/push/pennyroyal",
            "https://grafana.local/api/live/push/pennyroyal",
            "wss:///api/live/push/pennyroyal",
            "wss://grafana.local",
            "wss://grafana.local/",
            "wss://grafana.local/api/live/push/",
            "wss://grafana.local/api/live/push/pennyroyal/extra",
            "wss://grafana.local/api/live/push/pen.ney",
            "wss://grafana.local/api/live/push/opaque?token=opaque",
            "wss://grafana.local/api/live/push/opaque#frag",
            "ws://grafana.local/api /live/push/opaque",
            // Malformed authorities: an empty host, an empty port, a port that is
            // not a number, and a host that is only a scheme's punctuation.
            "wss://:3000/api/live/push/opaque",
            "wss://grafana.local:/api/live/push/opaque",
            "wss://grafana.local:port/api/live/push/opaque",
        ] {
            let error = configured(Some(url.to_owned()), Some("/run/secrets/token".to_owned()))
                .map(|_| ())
                .unwrap_err();
            assert!(error.starts_with(URL_ENV), "{error}");
            assert!(
                !error.contains("opaque"),
                "{error} repeats the rejected value"
            );
            assert!(!error.contains(url), "{error} repeats the rejected value");
        }
        for url in [
            "ws://127.0.0.1:3000/api/live/push/pennyroyal",
            "wss://grafana.local/api/live/push/pennyroyal",
            // A reverse-proxy mount is the normal deployment.
            "wss://edge.local/grafana/api/live/push/pennyroyal",
            "wss://edge.local:8443/a/b/api/live/push/sglang_inference-2",
            // A bracketed IPv6 literal with its port.
            "ws://[::1]:3000/api/live/push/pennyroyal",
        ] {
            assert_eq!(validate(url).unwrap().0, url);
        }
        // Blank counts as absent, on both halves.
        assert!(
            configured(None, Some(" ".to_owned()))
                .map(|_| ())
                .unwrap_err()
                .contains(URL_ENV)
        );
    }

    #[test]
    fn the_credential_is_one_trimmed_sensitive_bearer_header() {
        let header = bearer(&format!("{TOKEN}\n")).unwrap();
        assert_eq!(header.to_str().unwrap(), format!("Bearer {TOKEN}"));
        assert!(
            header.is_sensitive(),
            "the value should not be printable elsewhere"
        );
        assert_eq!(
            bearer(&format!("  {TOKEN}\r\n")).unwrap().to_str().unwrap(),
            format!("Bearer {TOKEN}")
        );
        for contents in ["", "\n \n", "opaque\nmore\n", "opaque\0", "opaque\u{1}"] {
            let error = bearer(contents)
                .err()
                .unwrap_or_else(|| panic!("{contents:?} accepted"));
            assert!(!error.contains("opaque"), "{error} leaks the token");
        }
    }

    #[test]
    fn a_credential_file_is_a_small_regular_file() {
        let dir = std::env::temp_dir().join("penny-grafana-live-credential-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("token");
        let path = path.to_str().unwrap();

        std::fs::write(&path, format!("{TOKEN}\n")).unwrap();
        assert_eq!(credential(path).unwrap(), format!("Bearer {TOKEN}"));

        // The message says what is wrong with the file and never names it, because
        // where the operator keeps their credentials is not for the log to say.
        std::fs::write(&path, "").unwrap();
        assert!(credential(path).unwrap_err().contains("empty"));
        // The failure says what is wrong and where the setting is, never the path
        // the operator chose for their secrets.
        assert!(!credential(path).unwrap_err().contains(path));
        std::fs::write(&path, vec![b'a'; TOKEN_FILE_MAX + 1]).unwrap();
        assert!(credential(path).unwrap_err().contains("too large"));
        std::fs::remove_file(&path).unwrap();
        let missing = credential(path).unwrap_err();
        assert_eq!(missing, format!("{TOKEN_FILE_ENV} does not exist"));
        // A directory is opened, not blocked on, and is not a credential.
        assert_eq!(
            credential(dir.to_str().unwrap()).unwrap_err(),
            format!("{TOKEN_FILE_ENV} is not a regular file")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_diagnostic_never_carries_the_url_or_the_token() {
        use tokio_tungstenite::tungstenite::error::UrlError;
        use tokio_tungstenite::tungstenite::http::{Response, StatusCode};

        // The one error variant whose own display quotes the URL back.
        let quoted = WsError::Url(UrlError::UnableToConnect(format!(
            "wss://user:{TOKEN}@grafana.local/api/live/push/pennyroyal"
        )));
        let reason = ws_reason(&quoted);
        assert!(
            !reason.contains(TOKEN) && !reason.contains("wss://"),
            "{reason}"
        );
        assert!(reason.contains("the URL"), "{reason}");
        // A refused token, on the other hand, is worth a number: it is the answer
        // the operator will ask for, and it is not a secret.
        let denied = WsError::Http(Box::new(
            Response::builder()
                .status(StatusCode::UNAUTHORIZED)
                .body(None)
                .unwrap(),
        ));
        assert!(ws_reason(&denied).contains("401"), "{}", ws_reason(&denied));
        // And an IO failure is a kind, never the OS's sentence about it.
        let refused = WsError::Io(std::io::Error::from(std::io::ErrorKind::ConnectionRefused));
        assert_eq!(ws_reason(&refused), "the socket was refused");
    }

    #[test]
    fn only_a_connection_that_pushed_earns_a_short_pause() {
        // The first failure, and the doubling behind it, capped.
        assert_eq!(next_pause(Duration::ZERO, 0), BACKOFF_FIRST);
        assert_eq!(next_pause(BACKOFF_FIRST, 2), BACKOFF_FIRST * 2);
        assert_eq!(next_pause(BACKOFF_MAX, 0), BACKOFF_MAX);
        // A peer that completes the handshake and hangs up has pushed nothing, so
        // it is not the healthy endpoint that earned the pause reset.
        assert_eq!(next_pause(BACKOFF_MAX, HEALTHY_PUSHES - 1), BACKOFF_MAX);
        assert_eq!(next_pause(BACKOFF_MAX, HEALTHY_PUSHES), BACKOFF_FIRST);
    }

    /// Stands in for the server's own logging: it counts what it is given, so a
    /// test can tell a muted handshake from a muted server.
    #[derive(Clone, Default)]
    struct Logged(Arc<std::sync::atomic::AtomicUsize>);

    impl Logged {
        fn seen(&self) -> usize {
            self.0.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl tracing::Subscriber for Logged {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn register_callsite(
            &self,
            _: &'static tracing::Metadata<'static>,
        ) -> tracing::subscriber::Interest {
            tracing::subscriber::Interest::always()
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::Id {
            tracing::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::Id, _: &tracing::Id) {}
        fn enter(&self, _: &tracing::Id) {}
        fn exit(&self, _: &tracing::Id) {}

        fn event(&self, _: &tracing::Event<'_>) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[tokio::test]
    async fn nothing_the_socket_logs_can_be_seen_by_the_server() {
        // The mechanism [`handshake`] and [`run`] both rely on, checked with no
        // endpoint to talk to: what the socket logs — tungstenite's serialized
        // request, its parsed response, its frame bytes, all of it through the
        // `log` bridge, which asks the same current dispatcher — never reaches the
        // server's subscriber, the scope ends with each future, and the next one is
        // quiet too.
        let logged = Logged::default();
        let _server = tracing::subscriber::set_default(logged.clone());
        quiet(async { tracing::info!("opaque") }).await;
        assert_eq!(
            logged.seen(),
            0,
            "the socket logged where the credential could be seen"
        );
        tracing::info!("opaque");
        assert_eq!(logged.seen(), 1, "the quiet scope outlived the socket work");
        quiet(async { quiet(async { tracing::info!("opaque") }).await }).await;
        assert_eq!(logged.seen(), 1, "a nested session was not quiet either");
    }

    #[tokio::test]
    async fn a_failed_snapshot_pushes_nothing() {
        let cases: [Snapshot; 2] = [
            // The reader said no.
            Arc::new(|| Err("no multiprocess dir".to_owned())),
            // The reader could not be run at all.
            Arc::new(|| panic!("the reader fell over")),
        ];
        for snapshot in cases {
            let mut prefill = Prefill::default();
            assert_eq!(push_once(&snapshot, &mut prefill).await, None);
        }
        // And the loop still had nothing to fall behind: the next good second
        // publishes, with no frame queued up behind the failed one.
        let snapshot: Snapshot = Arc::new(|| Ok(exposition().into_bytes()));
        let mut prefill = Prefill::default();
        assert!(push_once(&snapshot, &mut prefill).await.is_some());
    }

    #[tokio::test]
    async fn a_refused_endpoint_waits_and_shutdown_ends_it() {
        // A port nothing listens on: the handshake is refused at once, so the
        // publisher is sitting in its pause — which is exactly where shutdown has
        // to find it, rather than behind a pause or a reconnect storm.
        let (tx, rx) = flume::unbounded::<()>();
        let file = token_file();
        let config = Config {
            url: "ws://127.0.0.1:1/api/live/push/pennyroyal".to_owned(),
            channel: "pennyroyal".to_owned(),
            token_file: file.clone(),
        };
        let snapshot: Snapshot = Arc::new(|| Ok(Vec::new()));
        let task = tokio::spawn(publisher(config, snapshot, rx));
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(tx);
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .expect("the publisher stopped on shutdown instead of finishing its pause")
            .expect("the publisher did not panic");
        std::fs::remove_file(file).unwrap();
    }

    /// A token file for the tests that need a live publisher: the credential is
    /// read before the first handshake, so a missing one would disable the task
    /// and the test would prove nothing.
    fn token_file() -> String {
        let path = std::env::temp_dir().join("penny-grafana-live-publisher-token");
        std::fs::write(&path, format!("{TOKEN}\n")).unwrap();
        path.to_str().unwrap().to_owned()
    }

    #[test]
    fn the_environment_is_the_documented_two() {
        assert_eq!(URL_ENV, "PENNY_GRAFANA_LIVE_URL");
        assert_eq!(TOKEN_FILE_ENV, "PENNY_GRAFANA_LIVE_TOKEN_FILE");
    }
}
