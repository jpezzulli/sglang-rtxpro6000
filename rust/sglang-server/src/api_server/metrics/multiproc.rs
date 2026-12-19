//! The native reader for the scheduler's `prometheus_client` multiprocess dir.
//!
//! This is `prometheus_client.multiprocess.MultiProcessCollector` — and the
//! `generate_latest` text format it feeds — re-implemented over the same `.db`
//! files the scheduler's own writers produce
//! (`prometheus_client.mmap_dict.MmapedDict`): the 4-byte committed length, the
//! length-prefixed JSON key padded to an 8-byte boundary, and the
//! value/timestamp pair. Files are read with ordinary buffered IO, and only
//! through the committed boundary each header declares, so a writer appending
//! concurrently is either fully before or fully after this scrape — never
//! half-read — and a file caught mid-commit fails the scrape, which the next
//! one re-reads and answers (nothing is cached to go stale).
//!
//! Mirrored semantics (the supported file types, and nothing else):
//!   * `counter_<pid>.db`, `summary_<pid>.db`: samples summed across pids; the
//!     counter's HELP/TYPE name is the family plus `_total`, the file's sample
//!     names already carry the suffix.
//!   * `histogram_<pid>.db`: bucket samples (the writer stores them per-bucket,
//!     not cumulative) summed per `le` and re-emitted cumulative in numeric
//!     `le` order; `_count` is the bucket total, `_sum` is summed across pids.
//!   * `gauge_<mode>_<pid>.db`: per the mode — `all`/`liveall` keep every
//!     process's own value under a `pid` label, `sum`/`livesum` add, `min`,
//!     `max`, `mostrecent` (and their `live` variants) merge on the value, the
//!     extreme, or the newest timestamp, dropping `pid`. `live*` files may
//!     vanish mid-scrape (`mark_process_dead`), which is a skip, not an error.
//!   * `gaugehistogram_`, `info_`, `stateset_`, `unknown_`: summed, and
//!     rendered under the type `generate_latest` maps them to.
//!
//! What is deliberately NOT mirrored: exemplars and per-sample timestamps
//! (multiprocess files carry neither through to the text format), and
//! OpenMetrics — the Python mount served `generate_latest`, so this does too,
//! published under [`CONTENT_TYPE`], our version of it.
//!
//! The exposition primitives below are shared with the Rust request series
//! (`super::Accountant`), so both halves of a scrape render through the same
//! escape and number rules as Python's `generate_latest`.

use std::collections::BTreeMap;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The content type this exposition is published as: `generate_latest`'s own,
/// as the Python mount served it.
pub(crate) const CONTENT_TYPE: &str = "text/plain; version=1.0.0; charset=utf-8";

/// Render every sample the multiprocess dir currently holds, or the reason it
/// could not: a missing or unreadable dir, a stray `.db`, or a file caught
/// half-committed is a failed collection — never an empty-looking one.
pub(crate) fn exposition(dir: &Path) -> Result<Vec<u8>, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    let entries = dir
        .read_dir()
        .map_err(|e| format!("cannot read metrics dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("metrics dir: {e}"))?;
        let path = entry.path();
        // The glob the Python collector runs is `*.db`, matched on the name
        // and nothing else; anything non-regular behind that name is rejected
        // by `read_db` rather than waited on — a scrape must never park a
        // blocking-pool thread in an open() that a writer owes it.
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".db"))
        {
            files.push(path);
        }
    }
    files.sort();
    scrape_files(&files)
}

/// The per-file half of [`exposition`], split out so the deletion race is
/// testable without parking a writer on the other side of the readdir.
fn scrape_files(files: &[PathBuf]) -> Result<Vec<u8>, String> {
    let mut collector = Collector::default();
    for path in files {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("{}: not a readable metrics file name", path.display()))?;
        let source = parse_source(name)?;
        let values = match read_db(path) {
            Ok(values) => values,
            // A live-gauge file deleted by `mark_process_dead` between the
            // listing and this open is the race Python tolerates: skip it.
            // Anything else that cannot be opened fails the collection.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && source.live_gauge => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        for (key, value, timestamp) in values {
            collector.add(&source, key, value, timestamp)?;
        }
    }
    Ok(collector.render())
}

/// The typed prefix of one file name (`counter_1.db`, `gauge_liveall_1.db`, …).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Counter,
    Gauge,
    Histogram,
    Summary,
    GaugeHistogram,
    Info,
    StateSet,
    Unknown,
}

/// What one file's name says about its entries.
struct Source {
    kind: Kind,
    /// The gauge mode, for a `gauge_<mode>_<pid>.db` file; empty otherwise.
    mode: String,
    live_gauge: bool,
    /// The writing process, from the name's last part — the `pid` label a
    /// gauge file's samples gain in `_read_metrics`.
    pid: String,
}

fn parse_source(name: &str) -> Result<Source, String> {
    // The Python collector splits the same name the same way and raises on a
    // type `Metric` does not know when it builds one; failing here with the
    // file named is the same verdict, earlier.
    let mut parts = name.split('_');
    let kind = match parts.next().unwrap_or_default() {
        "counter" => Kind::Counter,
        "gauge" => Kind::Gauge,
        "histogram" => Kind::Histogram,
        "summary" => Kind::Summary,
        "gaugehistogram" => Kind::GaugeHistogram,
        "info" => Kind::Info,
        "stateset" => Kind::StateSet,
        "unknown" => Kind::Unknown,
        other => {
            return Err(format!(
                "{name}: not a prometheus multiprocess file (invalid metric type {other})"
            ));
        }
    };
    let mode = if kind == Kind::Gauge {
        match parts.next() {
            Some(mode) if !mode.is_empty() => mode.to_string(),
            _ => return Err(format!("{name}: gauge file without a multiprocess mode")),
        }
    } else {
        String::new()
    };
    let live_gauge = mode
        .strip_prefix("live")
        .is_some_and(|rest| !rest.is_empty());
    // `_read_metrics`' own split: the pid is the segment after the type (and
    // after the mode, for gauges), with the `.db` suffix taken off.
    let parts: Vec<&str> = name.split('_').collect();
    let pid = match parts.get(if kind == Kind::Gauge { 2 } else { 1 }) {
        Some(pid) => pid.strip_suffix(".db").unwrap_or(*pid).to_string(),
        None => String::new(),
    };
    Ok(Source {
        kind,
        mode,
        live_gauge,
        pid,
    })
}

/// One file's committed entries: (json key, value, timestamp).
fn read_db(path: &Path) -> std::io::Result<Vec<(String, f64, f64)>> {
    // O_NONBLOCK on purpose: a fifo (or anything else that would block) at a
    // `*.db` name opens at once, and the fstat below turns it away — the
    // supported input is a regular file, and no scrape ever waits on a
    // writer's side of a pipe.
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(std::io::Error::other("not a regular metrics file"));
    }
    // The teardown tests' one-shot hand-off (see `test_sync`), scoped to
    // the armed file: any other path — and every non-test run — sees nothing.
    #[cfg(test)]
    test_sync::rendezvous(path);
    let mut header = [0u8; 4];
    // A file shorter than the length prefix is a failed read, as it is for
    // Python's `struct.unpack_from` on the short first block.
    file.read_exact(&mut header)?;
    let used = i32::from_le_bytes(header);
    if used <= 8 {
        // A fresh file, or one whose only commit is the header: the snapshot
        // Python's loop condition reads as no values.
        return Ok(Vec::new());
    }
    let used = used as usize;
    // Validate before allocating what a corrupt header claims: the writer
    // grows capacity before committing into it, so a used past the end of
    // the (regular, sized) file is corruption, not a race. The size above
    // is snapshotted *before* the header was read, so a writer that grew
    // the file and published a larger `used` in that window looks short
    // until the still-open fd is re-stat'ed — only a used past the *fresh*
    // size is genuinely truncated.
    if used as u64 > metadata.len() && used as u64 > file.metadata()?.len() {
        return Err(std::io::Error::other(
            "used bytes run past the end of file (truncated or corrupt)",
        ));
    }
    let mut data = vec![0u8; used];
    data[..4].copy_from_slice(&header);
    file.read_exact(&mut data[4..])?;
    parse_entries(&data, used).map_err(std::io::Error::other)
}

/// A test-only, one-shot, time-bounded pause inside [`read_db`], armed for
/// one exact file: the armed test learns the moment a scrape is inside that
/// file's read and releases it, so teardown can be proven to land
/// mid-scrape on a plain file — no pipes, no production special-casing.
/// Any other path (including other tests', run in parallel) sails past an
/// armed rendezvous untouched, and the pause cannot be consumed by them.
#[cfg(test)]
pub(crate) mod test_sync {
    use std::path::{Path, PathBuf};
    use std::sync::mpsc::{Receiver, Sender};
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    struct Armed {
        file: PathBuf,
        entered: Sender<()>,
        release: Receiver<()>,
    }

    static ARM: OnceLock<Mutex<Option<Armed>>> = OnceLock::new();

    pub(crate) fn arm(file: impl Into<PathBuf>, entered: Sender<()>, release: Receiver<()>) {
        ARM.get_or_init(Default::default)
            .lock()
            .unwrap()
            .replace(Armed {
                file: file.into(),
                entered,
                release,
            });
    }

    pub(crate) fn rendezvous(path: &Path) {
        // One-shot, and only ever on the armed file.
        let mut slot = ARM.get_or_init(Default::default).lock().unwrap();
        if !slot.as_ref().is_some_and(|armed| armed.file == path) {
            return;
        }
        let armed = slot.take().expect("just matched");
        drop(slot);
        let _ = armed.entered.send(());
        // Bounded even if the test forgets to release.
        let _ = armed.release.recv_timeout(Duration::from_secs(5));
    }
}

/// Walk one file's entry list (`mmap_dict._read_all_values`, with its bounds
/// checks and its stop at the committed boundary). `data` is the file's first
/// `used` bytes; entries start at offset 8.
fn parse_entries(data: &[u8], used: usize) -> Result<Vec<(String, f64, f64)>, String> {
    let mut entries = Vec::new();
    let mut pos = 8usize; // offset of the length prefix being read
    while pos < used {
        if pos + 4 > used {
            return Err("entry length runs past the committed region".into());
        }
        let n = i32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        let n = usize::try_from(n).map_err(|_| "negative entry length")?;
        // Python's bound is `n + pos > used`; keeping `pos + 4 + n` inside
        // is the same verdict with the length prefix accounted for.
        if pos + 4 + n > used {
            return Err("Read beyond file size detected, file is corrupted.".into());
        }
        let key = std::str::from_utf8(&data[pos + 4..pos + 4 + n])
            .map_err(|_| "entry key is not valid UTF-8")?
            .to_string();
        // The writer pads every key to the next 8-byte boundary *after* the
        // length prefix — and when the length alone aligns it still writes a
        // full 8 pad (`8 - (n + 4) % 8` never collapses to 0).
        pos += 4 + n + (8 - (n + 4) % 8);
        if pos + 16 > used {
            return Err("entry value runs past the committed region".into());
        }
        entries.push((
            key,
            f64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()),
            f64::from_le_bytes(data[pos + 8..pos + 16].try_into().unwrap()),
        ));
        pos += 16;
    }
    Ok(entries)
}

/// The accumulated state of one scrape: the `metrics` dict
/// `_read_metrics`/`_accumulate_metrics` build, keyed by family name.
#[derive(Default)]
struct Collector {
    families: BTreeMap<String, Family>,
}

/// One family. The first file to name it fixes its type and help (as in
/// Python); for gauges, each file re-assigns the mode, so the last one seen
/// wins there, also as in Python.
struct Family {
    kind: Kind,
    help: String,
    mode: String,
    /// (sample name, labels) -> accumulated value. Labels sorted by name.
    values: BTreeMap<(String, Vec<(String, String)>), f64>,
    /// For a histogram: labels-without-`le` -> `le` (numeric key, so the
    /// ladder sorts and merges by value) -> (the writer's own `le` spelling,
    /// echoed verbatim so a float both sides can spell differently cannot
    /// drift the series identity) -> summed, *not yet* cumulative count.
    buckets: BTreeMap<Vec<(String, String)>, BTreeMap<F64, (String, f64)>>,
    /// For `mostrecent` gauges: the newest timestamp each sample has beaten.
    stamps: BTreeMap<(String, Vec<(String, String)>), f64>,
}

/// A total-ordered `f64` for map keys (`+Inf` sorts last, as the writer's
/// ladder wants; NaN can only arrive from a `NaN` bucket label and has a
/// defined seat, as it has nowhere sensible to sort).
#[derive(Clone, Copy, PartialEq)]
struct F64(f64);

impl Eq for F64 {}

impl Ord for F64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for F64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Family {
    fn new(kind: Kind, help: String, mode: String) -> Self {
        Self {
            kind,
            help,
            mode,
            values: BTreeMap::new(),
            buckets: BTreeMap::new(),
            stamps: BTreeMap::new(),
        }
    }
}

impl Collector {
    /// Fold one committed entry, per `_read_metrics` + `_accumulate_metrics`.
    fn add(
        &mut self,
        source: &Source,
        key: String,
        value: f64,
        timestamp: f64,
    ) -> Result<(), String> {
        // The key is `[family, sample_name, labels, help]` as `mmap_key`
        // wrote it with `json.dumps(..., sort_keys=True)`.
        let parsed: Vec<Value> = serde_json::from_str(&key)
            .map_err(|e| format!("metrics key is not JSON: {e} ({key})"))?;
        let [family, sample, labels, help] = parsed.as_slice() else {
            return Err(format!("metrics key is not a 4-element list: {key}"));
        };
        let family = json_str(family, "family name")?;
        let sample = json_str(sample, "sample name")?;
        let help = json_str(help, "help text")?;
        let mut label_map: BTreeMap<String, String> = BTreeMap::new();
        for (name, value) in labels
            .as_object()
            .ok_or_else(|| format!("metrics key labels are not an object: {key}"))?
        {
            label_map.insert(name.clone(), json_str(value, "label value")?);
        }
        let labels: Vec<(String, String)> = label_map.into_iter().collect();

        let family = self
            .families
            .entry(family)
            .or_insert_with(|| Family::new(source.kind, help, source.mode.clone()));
        if source.kind == Kind::Gauge {
            // `labels_key + (('pid', pid),)`, and `_read_metrics` re-assigns
            // the mode for every gauge file.
            let mut labels = labels;
            labels.push(("pid".to_string(), source.pid.clone()));
            labels.sort();
            family.mode = source.mode.clone();
            return accumulate(family, sample, labels, value, timestamp);
        }
        accumulate(family, sample, labels, value, timestamp)
    }

    /// `generate_latest(registry)`: one HELP/TYPE pair per family and its
    /// sample lines. Family and sample order are irrelevant to the format, so
    /// both come out in the maps' sorted order.
    fn render(&self) -> Vec<u8> {
        let mut out = String::new();
        for (name, fam) in &self.families {
            // The OpenMetrics-to-Prometheus munging `generate_latest` does.
            let (mname, mtype) = match fam.kind {
                Kind::Counter => (format!("{name}_total"), "counter"),
                Kind::Histogram | Kind::GaugeHistogram => (name.clone(), "histogram"),
                Kind::Info => (format!("{name}_info"), "gauge"),
                Kind::StateSet | Kind::Gauge => (name.clone(), "gauge"),
                Kind::Summary => (name.clone(), "summary"),
                Kind::Unknown => (name.clone(), "untyped"),
            };
            family(&mut out, &mname, mtype, &fam.help);
            for (labels, buckets) in &fam.buckets {
                let mut cumulative = 0.0f64;
                for (_, (spelling, count)) in buckets {
                    cumulative += count;
                    let with_le = pushed(labels, "le", spelling.clone());
                    sample(
                        &mut out,
                        &format!("{name}_bucket"),
                        &refs(&with_le),
                        &number(cumulative),
                    );
                }
                // The count is the bucket total, not the file's own `_count`
                // (Python overwrites it with `acc`).
                sample(
                    &mut out,
                    &format!("{name}_count"),
                    &refs(labels),
                    &number(cumulative),
                );
            }
            for ((sample_name, labels), value) in &fam.values {
                if fam.kind == Kind::Histogram && sample_name == &format!("{name}_count") {
                    continue; // replaced by the bucket total above
                }
                sample(&mut out, sample_name, &refs(labels), &number(*value));
            }
        }
        out.into_bytes()
    }
}

/// `_accumulate_metrics` for one sample. The family's own kind decides the
/// rules (a later file of a different type folds under the first type's, as
/// it does in Python); a gauge's mode decides only the gauge arm.
fn accumulate(
    family: &mut Family,
    sample: String,
    labels: Vec<(String, String)>,
    value: f64,
    timestamp: f64,
) -> Result<(), String> {
    match family.kind {
        Kind::Histogram => {
            let mut labels = labels;
            let le = labels.iter().position(|(name, _)| name == "le");
            if let Some(at) = le {
                let spelling = labels.remove(at).1;
                // `float(l[1])` in Python: an unparsable `le` raises out of
                // `collect`, which is a failed collection, not a dropped
                // bucket. The number keys the merge; the string is kept for
                // the line the scrape will print.
                let le = spelling.parse::<f64>().map_err(|_| {
                    format!("histogram bucket label le={spelling:?} is not a number")
                })?;
                family
                    .buckets
                    .entry(labels)
                    .or_default()
                    .entry(F64(le))
                    .and_modify(|count| count.1 += value)
                    .or_insert((spelling, value));
                return Ok(());
            }
            // `_sum`, `_count` (kept only so a family that also has buckets
            // replaces it at render, as Python does), and anything else the
            // writer stored without an `le`: summed.
            *family.values.entry((sample, labels)).or_default() += value;
        }
        Kind::Gauge => {
            let merge = family.mode.strip_prefix("live").unwrap_or(&family.mode);
            let keep_pid = !matches!(merge, "min" | "max" | "sum" | "mostrecent");
            let key = (sample, labels);
            if keep_pid {
                // `all`, `liveall`, and anything unrecognized: every process
                // keeps its own line, last entry for it wins.
                family.values.insert(key, value);
                return Ok(());
            }
            let (sample, mut labels) = key;
            labels.retain(|(name, _)| name != "pid");
            let key = (sample, labels);
            match merge {
                "min" => {
                    // `setdefault(value)`, then replace on the smaller one.
                    let current = *family.values.entry(key.clone()).or_insert(value);
                    if value < current {
                        family.values.insert(key, value);
                    }
                }
                "max" => {
                    let current = *family.values.entry(key.clone()).or_insert(value);
                    if value > current {
                        family.values.insert(key, value);
                    }
                }
                "sum" => {
                    *family.values.entry(key).or_default() += value;
                }
                _ => {
                    // `mostrecent`: the newest timestamp wins, and a sample
                    // whose timestamp never beat the zero floor exports no
                    // line at all — Python behaves exactly this way, which is
                    // why a `mostrecent` gauge without timestamps renders as
                    // a bare HELP/TYPE until someone sets with a time.
                    let current = family.stamps.entry(key.clone()).or_insert(0.0);
                    if *current < timestamp {
                        family.values.insert(key, value);
                        *current = timestamp;
                    }
                }
            }
        }
        // Counter, Summary, GaugeHistogram, Info, StateSet, Unknown:
        // `samples[labels][(name, labels)] += value`.
        _ => {
            *family.values.entry((sample, labels)).or_default() += value;
        }
    }
    Ok(())
}

fn json_str(value: &Value, what: &str) -> Result<String, String> {
    value
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| format!("metrics key {what} is not a string"))
}

fn pushed(labels: &[(String, String)], key: &str, value: String) -> Vec<(String, String)> {
    let mut with = labels.to_vec();
    with.push((key.to_string(), value));
    with
}

fn refs(labels: &[(String, String)]) -> Vec<(&str, &str)> {
    labels
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect()
}

// ── exposition primitives ───────────────────────────────────────────────────

/// `# HELP` then `# TYPE` for one family, the help text escaped as
/// `generate_latest` escapes a documentation string.
pub(crate) fn family(out: &mut String, name: &str, kind: &str, help: &str) {
    out.push_str("# HELP ");
    out.push_str(&escape_metric_name(name));
    out.push(' ');
    out.push_str(&help.replace('\\', "\\\\").replace('\n', "\\n"));
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(&escape_metric_name(name));
    out.push(' ');
    out.push_str(kind);
    out.push('\n');
}

/// One sample line, its labels sorted by name and its values escaped exactly
/// as `prometheus_client` does for the Prometheus text format.
pub(crate) fn sample(out: &mut String, name: &str, labels: &[(&str, &str)], value: &str) {
    let mut sorted: Vec<&(&str, &str)> = labels.iter().collect();
    sorted.sort_unstable_by_key(|(key, _)| *key);
    out.push_str(&escape_metric_name(name));
    if !sorted.is_empty() {
        out.push('{');
        for (i, (key, val)) in sorted.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&escape_label_name(key));
            out.push_str("=\"");
            out.push_str(
                &val.replace('\\', "\\\\")
                    .replace('\n', "\\n")
                    .replace('"', "\\\""),
            );
            out.push('"');
        }
        out.push('}');
    }
    out.push(' ');
    out.push_str(value);
    out.push('\n');
}

/// `openmetrics.escape_metric_name(s, UNDERSCORES)`: a name in the legacy
/// metric character set (`[a-zA-Z_:][a-zA-Z0-9_:]*`) passes through whole;
/// otherwise every rune that set rejects becomes `_`. Label names (`-` the
/// `:`) and a leading digit are rejected the same way, so
/// `tenant.region` → `tenant_region` and `部署` → `__` — exactly what
/// the Python collector writes for the same file.
pub(crate) fn escape_metric_name(name: &str) -> String {
    escape_identifier(name, true)
}

/// `openmetrics.escape_label_name(s, UNDERSCORES)` — and the reserved
/// `__` prefix is "not legacy-valid" there either, as in
/// `_is_valid_legacy_labelname`.
pub(crate) fn escape_label_name(name: &str) -> String {
    escape_identifier(name, false)
}

fn escape_identifier(name: &str, metric: bool) -> String {
    // The `_is_legacy_{metric,labelname}_rune` pair: letters, `_`, and (not
    // first) digits, plus `:` anywhere for metric names.
    let valid_first = |c: char| c.is_ascii_alphabetic() || c == '_' || (metric && c == ':');
    let valid_rest = |c: char| valid_first(c) || c.is_ascii_digit();
    let whole_valid = !name.is_empty() && {
        let mut chars = name.chars();
        let first = chars.next().is_some_and(valid_first);
        first && chars.all(|c| valid_rest(c))
    };
    if whole_valid {
        return name.to_string();
    }
    name.chars()
        .enumerate()
        .map(|(i, c)| {
            if i == 0 && valid_first(c) || i > 0 && valid_rest(c) {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// `prometheus_client`'s `floatToGoString`: the shortest round-trip decimal —
/// Python's `repr`, fixed notation while the point stays in reach, exponent
/// form past it — with Go's exponent rewrite for a positive value whose point
/// sits past seven digits (`1000000.0` renders as `1e+06`, exactly as Python's
/// collector writes it) and the `.0` a whole float always carries, so `le` and
/// every sample read the way the scheduler's own families do.
pub(crate) fn number(value: f64) -> String {
    if value == f64::INFINITY {
        return "+Inf".to_string();
    }
    if value == f64::NEG_INFINITY {
        return "-Inf".to_string();
    }
    if value.is_nan() {
        return "NaN".to_string();
    }
    let (sign, digits, n) = shortest_digits(value);
    let s = if n >= -4 && n < 16 {
        fixed(&sign, &digits, n)
    } else {
        let mantissa = if digits.len() == 1 {
            digits.clone()
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        format!(
            "{sign}{mantissa}e{}{:02}",
            if n < 0 { '-' } else { '+' },
            n.abs()
        )
    };
    // floatToGoString's own pass, on the repr it just produced.
    match s.find('.') {
        Some(dot) if value > 0.0 && dot > 6 => {
            let (head, frac) = s.split_at(dot);
            let digits = format!("{}.{}{}", &head[..1], &head[1..], &frac[1..]);
            format!("{}e+{:02}", digits.trim_end_matches(['0', '.']), dot - 1)
        }
        _ => s,
    }
}

/// The shortest round-trip digits `{:e}` yields, split into sign, digits (no
/// point, no trailing zeros) and decimal exponent (`0.d₁… × 10^(n+1)`).
fn shortest_digits(value: f64) -> (String, String, isize) {
    let raw = format!("{value:e}");
    let (mantissa, exponent) = raw.split_once('e').expect("exponential always emits one");
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    let digits = mantissa
        .trim_start_matches('-')
        .replace('.', "")
        .trim_end_matches('0')
        .to_string();
    (
        sign.to_string(),
        if digits.is_empty() {
            "0".into()
        } else {
            digits
        },
        exponent.parse::<isize>().expect("a numeric exponent"),
    )
}

/// `repr`'s fixed notation: the digits with the point at `n`, zero-padded on
/// whichever side the point runs past them, always with a fractional part
/// (Python's repr of a float never ends at the point).
fn fixed(sign: &str, digits: &str, n: isize) -> String {
    if n < 0 {
        return format!("{sign}0.{}{digits}", "0".repeat((-n) as usize - 1));
    }
    let width = n as usize + 1;
    let (head, tail) = if digits.len() >= width {
        digits.split_at(width)
    } else {
        (digits, "")
    };
    let pad = "0".repeat(width - head.len());
    if tail.is_empty() {
        format!("{sign}{head}{pad}.0")
    } else {
        format!("{sign}{head}{pad}.{tail}")
    }
}

/// `floatToGoString` for an observation count: Python holds the cumulative
/// bucket sums as floats, so a bucket line reads `5.0` where a counter line
/// reads `5`.
pub(crate) fn exact(value: u64) -> String {
    format!("{value}.0")
}

// ── test fixtures ─────────────────────────────────────────────────────────────
//
// The record/file builders are the writer's layout transcribed, kept here so
// the parent module's route tests scrape real files through the same builder
// as the reader's own tests.

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// One writer's committed record: the exact bytes
    /// `MmapedDict._init_value` leaves behind — length, key, space padding to
    /// the boundary (a full 8 when the length alone aligns), the two doubles.
    pub(crate) fn record(
        family: &str,
        name: &str,
        labels: &[(&str, &str)],
        help: &str,
        value: f64,
        timestamp: f64,
    ) -> Vec<u8> {
        let mut labels: Vec<(&str, &str)> = labels.to_vec();
        labels.sort();
        // `json.dumps(..., sort_keys=True)`'s exact spelling for the shapes
        // these fixtures use: `", "` and `": "` separators, ASCII escapes.
        let json = |text: &str| Value::String(text.to_string()).to_string();
        let object = labels
            .iter()
            .map(|(k, v)| format!("{}: {}", json(k), json(v)))
            .collect::<Vec<_>>()
            .join(", ");
        let key = format!(
            "[{}, {}, {{{object}}}, {}]",
            json(family),
            json(name),
            json(help)
        )
        .into_bytes();
        let n = key.len();
        let mut out = Vec::new();
        out.extend_from_slice(&(n as i32).to_le_bytes());
        out.extend_from_slice(&key);
        out.extend(std::iter::repeat_n(b' ', 8 - (n + 4) % 8));
        out.extend_from_slice(&value.to_le_bytes());
        out.extend_from_slice(&timestamp.to_le_bytes());
        out
    }

    /// The bytes of a whole `.db` file: header, records, then the writer's
    /// preallocated (uninitialised) capacity, which the reader must never
    /// touch past the committed boundary.
    pub(crate) fn db(records: &[Vec<u8>]) -> Vec<u8> {
        let used: usize = 8 + records.iter().map(Vec::len).sum::<usize>();
        let mut out = Vec::new();
        out.extend_from_slice(&(used as i32).to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        for record in records {
            out.extend_from_slice(record);
        }
        out.resize(1 << 16, b'\xc7');
        out
    }

    /// Bytes of a one-record `counter_<pid>.db`, as a writer process leaves it.
    pub(crate) fn counter_db(family: &str, value: f64) -> Vec<u8> {
        db(&[record(
            family,
            &format!("{family}_total"),
            &[],
            "test counter",
            value,
            0.0,
        )])
    }

    /// A fresh scratch directory for one test's multiprocess dir.
    pub(crate) fn temp_metrics_dir(tag: &str) -> PathBuf {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sglang-multiproc-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{counter_db, db, record, temp_metrics_dir as temp_dir};
    use super::*;

    #[test]
    fn records_are_laid_out_exactly_as_the_writer_lays_them() {
        // Computed with `prometheus_client.mmap_dict` itself (struct, json):
        // key `["fam", "fam_total", {"a": "x"}, "help"]` is 40 bytes, so the
        // pad is 4 and the record 64; `used` is 72. The same key through
        // `record()` must be byte-identical, and the reader must find the
        // value the writer packed.
        const GOLDEN: &[u8] = &[
            72, 0, 0, 0, 0, 0, 0, 0, 40, 0, 0, 0, 91, 34, 102, 97, 109, 34, 44, 32, 34, 102, 97,
            109, 95, 116, 111, 116, 97, 108, 34, 44, 32, 123, 34, 97, 34, 58, 32, 34, 120, 34, 125,
            44, 32, 34, 104, 101, 108, 112, 34, 93, 32, 32, 32, 32, 0, 0, 0, 0, 0, 0, 69, 64, 0, 0,
            0, 0, 0, 0, 0, 0,
        ];
        let one = record("fam", "fam_total", &[("a", "x")], "help", 42.0, 0.0);
        assert_eq!(db(&[one]), {
            let mut want = GOLDEN.to_vec();
            want.resize(1 << 16, b'\xc7');
            want
        });
        let parsed = parse_entries(&GOLDEN[..72], 72).expect("a committed record");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, r#"["fam", "fam_total", {"a": "x"}, "help"]"#);
        assert_eq!(parsed[0].1, 42.0);
        assert_eq!(parsed[0].2, 0.0);
    }

    /// Counters from two writer processes sum into one family line, and the
    /// family is published under the `_total` name the samples already carry.
    #[test]
    fn counters_merge_across_files() {
        let dir = temp_dir("counters");
        std::fs::write(dir.join("counter_1.db"), counter_db("fc", 3.0)).unwrap();
        std::fs::write(dir.join("counter_2.db"), counter_db("fc", 5.0)).unwrap();
        let text = String::from_utf8(exposition(&dir).unwrap()).unwrap();
        assert!(
            text.contains("# TYPE fc_total counter\n") && text.contains("fc_total 8.0"),
            "{text}"
        );
    }

    /// Histograms: the writer stores per-bucket counts; the scrape renders
    /// them summed across pids, cumulative, in numeric `le` order, with the
    /// count from the bucket total and the sum across pids.
    #[test]
    fn histograms_render_cumulative_in_numeric_le_order() {
        let dir = temp_dir("histograms");
        let bucket =
            |le: &str, count: f64| record("fh", "fh_bucket", &[("le", le)], "hist", count, 0.0);
        std::fs::write(
            dir.join("histogram_1.db"),
            db(&[
                // A tie value: Rust's shortest form of this float ends in
                // 313, the writer's (Python's) in 312 — the line must carry
                // the writer's spelling, untouched, wherever it sorts.
                bucket("6.151199340820312e-05", 0.0),
                bucket("10.0", 1.0),
                bucket("100.0", 2.0),
                bucket("+Inf", 1.0),
                record("fh", "fh_sum", &[], "hist", 4.0, 0.0),
                record("fh", "fh_count", &[], "hist", 4.0, 0.0),
            ]),
        )
        .unwrap();
        std::fs::write(
            dir.join("histogram_2.db"),
            db(&[
                bucket("10.0", 2.0),
                bucket("100.0", 3.0),
                bucket("+Inf", 5.0),
            ]),
        )
        .unwrap();
        // "10" sorts before "100" by text and after it by value; the render
        // must follow the value, with each line the running total — and the
        // file's own `_count` (4.0) must give way to the bucket total.
        let text = String::from_utf8(exposition(&dir).unwrap()).unwrap();
        let lines: Vec<&str> = text.lines().filter(|l| l.starts_with("fh_")).collect();
        assert_eq!(
            lines,
            [
                r#"fh_bucket{le="6.151199340820312e-05"} 0.0"#,
                r#"fh_bucket{le="10.0"} 3.0"#,
                r#"fh_bucket{le="100.0"} 8.0"#,
                r#"fh_bucket{le="+Inf"} 14.0"#,
                "fh_count 14.0",
                "fh_sum 4.0",
            ],
            "{lines:?}"
        );
    }

    /// Gauge modes, one scrape: `liveall` keeps every pid's line, `livesum`
    /// adds across pids, `livemostrecent` follows the newest timestamp (file
    /// order must not matter) — and, mirroring the Python collector, exports
    /// no line at all when nothing ever carried a timestamp.
    #[test]
    fn gauge_modes_follow_the_collector() {
        let dir = temp_dir("gauges");
        std::fs::write(
            dir.join("gauge_liveall_1.db"),
            db(&[record("ga", "ga", &[], "g", 1.0, 0.0)]),
        )
        .unwrap();
        std::fs::write(
            dir.join("gauge_liveall_2.db"),
            db(&[record("ga", "ga", &[], "g", 2.0, 0.0)]),
        )
        .unwrap();
        std::fs::write(
            dir.join("gauge_livesum_1.db"),
            db(&[record("gs", "gs", &[("k", "a")], "g", 1.0, 0.0)]),
        )
        .unwrap();
        std::fs::write(
            dir.join("gauge_livesum_2.db"),
            db(&[record("gs", "gs", &[("k", "a")], "g", 2.0, 0.0)]),
        )
        .unwrap();
        std::fs::write(
            dir.join("gauge_livemostrecent_1.db"),
            db(&[
                record("gm", "gm", &[], "g", 1.0, 100.0),
                record("gmn", "gmn", &[], "g", 7.0, 50.0),
            ]),
        )
        .unwrap();
        std::fs::write(
            dir.join("gauge_livemostrecent_2.db"),
            db(&[
                record("gm", "gm", &[], "g", 2.0, 200.0),
                record("gmn", "gmn", &[], "g", 9.0, 25.0),
            ]),
        )
        .unwrap();
        std::fs::write(
            dir.join("gauge_mostrecent_3.db"),
            db(&[record("gz", "gz", &[], "g", 42.0, 0.0)]),
        )
        .unwrap();
        let text = String::from_utf8(exposition(&dir).unwrap()).unwrap();
        assert!(
            text.contains(r#"ga{pid="1"} 1.0"#) && text.contains(r#"ga{pid="2"} 2.0"#),
            "liveall must keep one line per pid: {text}"
        );
        assert!(
            text.contains(r#"gs{k="a"} 3.0"#),
            "livesum must add across pids and drop the pid: {text}"
        );
        assert!(
            text.contains("gm 2.0"),
            "mostrecent must follow the newest timestamp, not the last file: {text}"
        );
        assert!(
            text.contains("gmn 7.0"),
            "the newer-timestamped value must win across files: {text}"
        );
        assert!(
            text.contains("# TYPE gz gauge") && !text.contains("gz 42.0"),
            "a mostrecent gauge with no timestamp exports no line: {text}"
        );
    }

    /// A valid snapshot with nothing in it — a fresh file, and an untouched
    /// dir — scrapes as nothing, not as a failure.
    #[test]
    fn empty_snapshots_scrape_empty() {
        let dir = temp_dir("empty");
        std::fs::write(dir.join("counter_1.db"), db(&[])).unwrap();
        assert_eq!(exposition(&dir).unwrap(), b"");
        std::fs::remove_file(dir.join("counter_1.db")).unwrap();
        assert_eq!(exposition(&dir).unwrap(), b"");
    }

    /// Malformed and truncated files fail the scrape — and the next scrape of
    /// a repaired dir answers again, because there is nothing cached to serve.
    #[test]
    fn malformed_scrapes_fail_and_the_next_recovers() {
        let dir = temp_dir("corrupt");
        let path = dir.join("counter_1.db");
        // A header claiming more committed region than the file holds.
        std::fs::write(&path, [72, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert!(exposition(&dir).is_err(), "a truncated file scraped clean");
        // A committed record cut in half.
        let good = counter_db("fc", 1.0);
        std::fs::write(&path, &good[..12]).unwrap();
        assert!(exposition(&dir).is_err(), "a half record scraped clean");
        // A key that is not the 4-part JSON the writer writes.
        let mut broken = good.clone();
        broken[12] = b'x';
        std::fs::write(&path, &broken).unwrap();
        assert!(exposition(&dir).is_err(), "a broken key scraped clean");
        // Repaired: the good file answers, with no trace of the bad scrapes.
        std::fs::write(&path, &good).unwrap();
        let text = String::from_utf8(exposition(&dir).unwrap()).unwrap();
        assert!(text.contains("fc_total 1.0"), "{text}");
    }

    /// The `mark_process_dead` race: a live-gauge file that vanished between
    /// the listing and the open is a skip, while a vanished counter file is
    /// the failure Python would raise on.
    #[test]
    fn a_vanished_live_gauge_skips_and_any_other_file_does_not() {
        let dir = temp_dir("deleted");
        let live = dir.join("gauge_liveall_7.db");
        let gone = dir.join("gauge_liveall_8.db");
        let counter = dir.join("counter_9.db");
        std::fs::write(&live, db(&[record("ga", "ga", &[], "g", 1.0, 0.0)])).unwrap();
        std::fs::write(&counter, counter_db("fc", 1.0)).unwrap();
        assert!(parse_source("gauge_liveall_7.db").unwrap().live_gauge);
        assert!(!parse_source("gauge_all_7.db").unwrap().live_gauge);

        // Only the vanished live file listed: the scrape answers off the
        // file that is still there.
        let text = scrape_files(&[gone.clone(), live]).unwrap();
        assert!(
            String::from_utf8(text)
                .unwrap()
                .contains(r#"ga{pid="7"} 1.0"#)
        );
        // A vanished non-live file is an error…
        std::fs::remove_file(&counter).unwrap();
        assert!(
            scrape_files(&[counter]).is_err(),
            "a vanished counter was skipped"
        );
        // …and so is a stray `.db` the collector cannot type.
        std::fs::write(dir.join("notes.db"), b"not a metrics file").unwrap();
        assert!(exposition(&dir).is_err(), "a stray .db scraped clean");
    }

    /// Label and help text reach the wire as `generate_latest` escapes them.
    #[test]
    fn label_and_help_text_are_escaped() {
        let dir = temp_dir("escapes");
        std::fs::write(
            dir.join("counter_1.db"),
            db(&[record(
                "fe",
                "fe_total",
                &[("k", "a\"b\\c\nd")],
                "help \\ and\nnewline",
                1.0,
                0.0,
            )]),
        )
        .unwrap();
        let text = String::from_utf8(exposition(&dir).unwrap()).unwrap();
        assert!(
            text.contains(r#"# HELP fe_total help \\ and\nnewline"#),
            "{text}"
        );
        assert!(text.contains(r#"fe_total{k="a\"b\\c\nd"} 1.0"#), "{text}");
    }

    /// floatToGoString, ported: whole floats carry `.0`, big ones Go's
    /// exponent form (the `1e+06` rewrite included), tiny ones Python's repr,
    /// and the specials their names.
    #[test]
    fn numbers_render_as_float_to_go_string() {
        for (value, want) in [
            (0.1, "0.1"),
            (1.0, "1.0"),
            (42.0, "42.0"),
            (0.002, "0.002"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e-7, "1e-07"),
            (100000.0, "100000.0"),
            (1000000.0, "1e+06"),
            (1234567.0, "1.234567e+06"),
            (2400.0, "2400.0"),
            (1e16, "1e+16"),
            (-3.5, "-3.5"),
            (-0.0, "-0.0"),
            // The real ones a live 3.3 snapshot surfaced: long-digit bounds
            // from an exponential ladder, mid-magnitude, repr keeps whole.
            (1.389073474362286, "1.389073474362286"),
            (106.74814798599316, "106.74814798599316"),
            (f64::INFINITY, "+Inf"),
            (f64::NEG_INFINITY, "-Inf"),
        ] {
            assert_eq!(number(value), want, "number({value})");
        }
        assert_eq!(number(f64::NAN), "NaN");
    }

    /// The exact `--bucket-*` ladder a live scheduler registers —
    /// `exponential_buckets(start=0.001, width=1.62, length=30)` — rendered
    /// bound by bound as the installed library's `floatToGoString` renders
    /// it (the expected strings below are its output, verbatim).
    #[test]
    fn the_exponential_ladder_renders_bound_by_bound_as_python_does() {
        let expected = [
            "0.001",
            "0.0016200000000000001",
            "0.0026244000000000007",
            "0.004251528",
            "0.006887475360000002",
            "0.011157710083200004",
            "0.018075490334784006",
            "0.029282294342350097",
            "0.047437316834607154",
            "0.07684845327206359",
            "0.12449449430074302",
            "0.20168108076720373",
            "0.3267233508428701",
            "0.5292918283654495",
            "0.8574527619520282",
            "1.389073474362286",
            "2.2502990284669036",
            "3.6454844261163837",
            "5.905684770308542",
            "9.567209327899839",
            "15.49887911119774",
            "25.10818416014034",
            "40.67525833942735",
            "65.89391850987231",
            "106.74814798599316",
            "172.93199973730896",
            "280.1498395744405",
            "453.84274011059364",
            "735.2252389791618",
            "1191.064887146242",
        ];
        // Round-tripping each spelling reproduces the very f64 the library's
        // `start * width ** i` produced (these are shortest-round-trip forms),
        // so this pins the formatter's output on the ladder's own values
        // without importing anyone's notion of `pow`.
        for want in expected {
            let bound = want.parse::<f64>().expect("a bound");
            assert_eq!(number(bound), want, "ladder bound {bound:?}");
        }
    }

    /// Identifiers the writer is allowed to hold (utf-8 label names, dotted
    /// names via `--extra-metric-labels` and the like) reach the wire under
    /// `generate_latest`'s default underscore escaping — label VALUES do not.
    #[test]
    fn identifiers_are_escaped_as_generate_latest_escapes_them() {
        let dir = temp_dir("escaping");
        std::fs::write(
            dir.join("counter_1.db"),
            db(&[record(
                "test.dotted",
                "test.dotted_total",
                &[("tenant.region", "cn·east"), ("部署", "生产")],
                "help",
                1.0,
                0.0,
            )]),
        )
        .unwrap();
        let text = String::from_utf8(exposition(&dir).unwrap()).unwrap();
        assert!(text.contains("# HELP test_dotted_total help"), "{text}");
        assert!(text.contains("# TYPE test_dotted_total counter"), "{text}");
        assert!(
            // Sorted by the RAW names (what the collector sorts), escaped on
            // the way out — `tenant.region` < `部署` < nothing escaped.
            text.contains(r#"test_dotted_total{tenant_region="cn·east",__="生产"} 1.0"#),
            "{text}"
        );
    }

    /// A `*.db` name that is a pipe is rejected as fast as a directory is —
    /// the open is nonblocking and the regular-file gate turns it away, so
    /// the scrape never parks on a writer that the multiprocess protocol
    /// does not even allow here. (The guard is also what keeps a stray fifo
    /// from hanging the bounded route forever.)
    #[cfg(unix)]
    #[test]
    fn a_pipe_at_a_db_name_is_rejected_without_waiting() {
        let dir = temp_dir("pipe");
        let fifo = dir.join("counter_1.db");
        let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o644) }, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(exposition(&dir)).ok());
        let outcome = rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("a pipe at a .db name blocked the scrape");
        assert!(
            outcome.is_err(),
            "a pipe scraped as if it were a file: {outcome:?}"
        );
    }

    /// A `*.db` name that is a directory fails the collection, as opening a
    /// directory fails it for the Python collector.
    #[test]
    fn a_directory_at_a_db_name_fails_the_scrape() {
        let dir = temp_dir("stray-dir");
        std::fs::create_dir(dir.join("counter_1.db")).unwrap();
        assert!(exposition(&dir).is_err(), "a directory db scraped clean");
    }
}
