"""The native `/metrics` scrape against the real `prometheus_client` file format.

`RustServer.launch` hands the Rust api server the multiprocess dir the scheduler
writes; the route now renders it in Rust — no callback, no interpreter per
scrape. So this checks the replacement where it can be checked on a CPU: a child
interpreter writes real `prometheus_client` multiprocess files (a writer process
is exactly what those files are made of), the embedded Rust server scrapes them
back over its own listener, and what comes out is what the Python mount's own
`MultiProcessCollector` + `generate_latest` say the same dir holds — the
reference here is the installed library rendering the same bytes, so anything
the reader merges, sums, accumulates, or must not invent has nowhere to hide.

Covered by the shape of what the writers write: counters summing across pids,
histograms coming back cumulative with `le` labels the collector itself would
emit (including a 30-bound exponential ladder, every spelling the library's
`floatToGoString` gives them), identifiers escaping to the same underscored
identity, `livemostrecent` gauges following the timestamps their `set` stamps
for them and `liveall` gauges keeping one line per pid (whose file
`mark_process_dead` can delete), and the next scrape seeing what landed
between two scrapes.

Usage:
python3 -m unittest test_rust_server_metrics_scrape
"""

import os
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from prometheus_client import CollectorRegistry, generate_latest, multiprocess

from sglang.srt.rust_extensions import load_rust_extension
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_rust_server_built

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

# One child process's worth of scheduler telemetry, all of it under one name
# prefix so the scrape can be read back sample by sample. `SGLANG_TEST_SCRAPE_*`
# carry the values this run contributes.
_WRITE_SAMPLE = """
import os
from prometheus_client import Counter, Gauge, Histogram

# The same list `sglang.srt.observability.utils.exponential_buckets` builds
# for `sglang:per_stage_req_latency_seconds` — inlined so the writer child
# stays a `prometheus_client`-only import.
LADDER = [0.001 * (1.62**i) for i in range(30)]

env = os.environ.get
Counter("test_rust_scrape_tokens", "tokens counted", ["phase"]).labels("decode").inc(
    float(env("SGLANG_TEST_SCRAPE_COUNTER"))
)
# Identifiers outside the legacy character set — the shape
# --extra-metric-labels hands the collectors. The text format renders them
# through generate_latest's underscore escaping (test_rust_scrape.dotted ->
# test_rust_scrape_dotted_total, tenant.region -> tenant_region, 部署 -> __),
# and the reader must land on the same identities the library does.
Counter("test_rust_scrape.dotted", "dotted name", ["phase", "tenant.region", "部署"]).labels(
    "decode", "cn", "prod"
).inc(1)
Histogram(
    "test_rust_scrape_latency",
    "latency counted",
    ["phase"],
    # The first bound is a tie float: Rust's shortest spelling of it ends in
    # 313, the writer's (Python's repr) in 312 — a distinct Prometheus label.
    # The reader echoes the file's own `le` string verbatim, so this line
    # survives with the writer's identity; it sorts and accumulates by value.
    buckets=(6.151199340820312e-05, 0.1, 1.0, 60.0, 1e6),
).labels("decode").observe(float(env("SGLANG_TEST_SCRAPE_OBSERVE")))
# The exact ladder shape sglang registers for per-stage latency; its 30
# `floatToGoString` spellings are parity fuel for the reader's formatter.
Histogram(
    "test_rust_scrape_exp",
    "exponential",
    ["phase"],
    buckets=LADDER,
).labels("decode").observe(0.5)
Gauge(
    "test_rust_scrape_running",
    "requests running",
    ["phase"],
    multiprocess_mode="livemostrecent",
).labels("decode").set(float(env("SGLANG_TEST_SCRAPE_GAUGE")))
Gauge(
    "test_rust_scrape_queue",
    "requests queued",
    ["phase"],
    multiprocess_mode="liveall",
).labels("decode").set(float(env("SGLANG_TEST_SCRAPE_QUEUE")))
"""


def _server_args(ext, host: str, port: int):
    """The minimal tokenizer-free boot config — same one the route tests use,
    kept local so this file runs standalone."""
    return ext.ServerArgs(
        model_path="dummy",
        served_model_name="dummy",
        tokenizer_path="",
        revision=None,
        load_format=None,
        weight_version=None,
        host=host,
        port=port,
        log_level="info",
        log_level_http=None,
        chat_template=None,
        tool_call_parser=None,
        reasoning_parser=None,
        default_chat_template_kwargs=None,
        stream_response_default_include_usage=False,
        tokenizer_worker_num=1,
        detokenizer_worker_num=1,
        skip_tokenizer_init=True,
        incremental_streaming_output=False,
        disaggregation_mode=ext.DisaggregationMode.Null,
        model_config=ext.ModelConfig(
            context_len=2048,
            vocab_size=1024,
            is_multimodal=False,
            default_sampling_params=ext.DefaultSamplingParams(),
        ),
        preferred_sampling_params=None,
        allow_auto_truncate=False,
        enable_return_hidden_states=False,
        enable_cache_report=False,
        num_reserved_tokens=0,
        version="0.0.0",
        max_total_num_tokens=1024,
    )


def _free_host_port():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    host, port = probe.getsockname()
    probe.close()
    return host, port


def _samples(text: str):
    """The exposition's test-sample lines, whole, as a comparable set.

    Lines, not the library parser's samples: that parser rejects the `__`
    label the escaper legitimately produces for a utf-8 label name, so the
    set of *rendered sample lines* is the strongest shared ground — every
    le spelling, every escaped identity, every value, text for text."""
    return {
        line
        for line in text.splitlines()
        if line.startswith("test_rust_scrape")
    }


def _le_values(samples, family: str):
    """{le: value} for one histogram family, read off the rendered lines."""
    out = {}
    for line in samples:
        if line.startswith(f"{family}_bucket{{"):
            le = line.split('le="', 1)[1].split('"', 1)[0]
            out[le] = float(line.rsplit(" ", 1)[1])
    return out


def _label_values(samples, name: str, label: str):
    out = set()
    for line in samples:
        if line.startswith(f"{name}{{") and f'{label}="' in line:
            out.add(line.split(f'{label}="', 1)[1].split('"', 1)[0])
    return out


@unittest.skipUnless(is_rust_server_built(), "embedded rust server extension not built")
class TestRustServerMetricsScrape(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.ext = load_rust_extension(
            "sglang.srt.rust_extensions._server", mode="never"
        )

    def setUp(self):
        multiproc_dir = tempfile.TemporaryDirectory()
        self.addCleanup(multiproc_dir.cleanup)
        self.dir = multiproc_dir.name
        env = mock.patch.dict(
            os.environ, {"PROMETHEUS_MULTIPROC_DIR": self.dir}
        )
        env.start()
        self.addCleanup(env.stop)
        self.host, self.port = _free_host_port()
        self.server = self.ext.Server(
            _server_args(self.ext, self.host, self.port),
            http_addr=f"{self.host}:{self.port}",
            metrics_dir=self.dir,
        )
        self.addCleanup(self.server.shutdown)

    def _write(self, *, counter: float, observe: float, gauge: float, queue: float):
        """One writer process does its part, in the dir under test."""
        subprocess.run(
            [sys.executable, "-c", _WRITE_SAMPLE],
            check=True,
            env=dict(
                os.environ,
                SGLANG_TEST_SCRAPE_COUNTER=str(counter),
                SGLANG_TEST_SCRAPE_OBSERVE=str(observe),
                SGLANG_TEST_SCRAPE_GAUGE=str(gauge),
                SGLANG_TEST_SCRAPE_QUEUE=str(queue),
            ),
        )

    def _scrape(self) -> str:
        import requests

        response = requests.get(f"http://{self.host}:{self.port}/metrics", timeout=10)
        self.assertEqual(response.status_code, 200)
        return response.content.decode()

    def _reference(self) -> set:
        """What the Python mount would answer for the very same bytes."""
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=self.dir)
        return _samples(generate_latest(registry).decode())

    def test_the_scrape_matches_the_python_collectors_own_rendering(self):
        self._write(counter=3, observe=0.5, gauge=7, queue=1)
        self.assertEqual(self._samples_of(self._scrape()), self._reference())

    def test_identifiers_escape_the_way_the_library_escapes_them(self):
        # The dotted-name/dotted-label writer above must come back through
        # the reader under exactly the identities the library's collector
        # publishes (the set equality covers all of them; these name the
        # shape the review asked to keep honest).
        self._write(counter=1, observe=0.5, gauge=1, queue=1)
        samples = self._samples_of(self._scrape())
        self.assertIn(
            'test_rust_scrape_dotted_total{phase="decode",tenant_region="cn",__="prod"} 1.0',
            samples,
        )
        self.assertTrue(
            any(
                line.startswith("test_rust_scrape_exp_bucket{")
                and 'le="0.5292918283654495"' in line
                for line in samples
            ),
            "an exponential-ladder bound lost its floatToGoString spelling",
        )

    def test_a_second_writer_process_merges_into_the_next_scrape(self):
        self._write(counter=3, observe=0.5, gauge=7, queue=1)
        first = self._samples_of(self._scrape())

        # A different pid, so a different `.db`, and different values: counters
        # and histogram counts sum across the pair, `liveall` keeps the two
        # pids apart, and `livemostrecent` reports the newest timestamp's.
        self._write(counter=5, observe=2.0, gauge=9, queue=2)
        second = self._samples_of(self._scrape())
        self.assertNotEqual(first, second, "the route served a stale scrape")
        self.assertEqual(second, self._reference())

        self.assertIn(
            'test_rust_scrape_tokens_total{phase="decode"} 8.0',
            second,
            "the two writers' counters did not sum into one series",
        )
        # Observed 0.5 (first child) and 2.0 (second): cumulative per the
        # library's own ladder — nothing below 0.1, one by 1.0, both by 60.0
        # and by the 1e+06 its Go-style spelling gives a million, and the
        # +Inf line carries the count.
        buckets = _le_values(second, "test_rust_scrape_latency")
        self.assertEqual(
            [
                buckets.get(le)
                for le in (
                    "6.151199340820312e-05",
                    "0.1",
                    "1.0",
                    "60.0",
                    "1e+06",
                    "+Inf",
                )
            ],
            [0.0, 0.0, 1.0, 2.0, 2.0, 2.0],
            f"histogram buckets do not accumulate the collector's way: {buckets}",
        )

    def test_gauge_series_carry_what_the_collector_gives_them(self):
        self._write(counter=1, observe=0.5, gauge=7, queue=1)
        self._write(counter=1, observe=0.5, gauge=9, queue=2)
        samples = self._samples_of(self._scrape())
        pids = _label_values(samples, "test_rust_scrape_queue", "pid")
        self.assertEqual(
            len(pids), 2, f"liveall gauges lost a pid: {pids}"
        )
        running = {
            float(line.rsplit(" ", 1)[1])
            for line in samples
            if line.startswith("test_rust_scrape_running{")
        }
        self.assertEqual(
            running,
            {9.0},
            "the mostrecent gauge must report the newest timestamp, once",
        )

    def test_a_dead_writer_loses_its_live_gauges_and_the_dir_still_scrapes(self):
        # `mark_process_dead` is what the launcher runs when a worker exits:
        # the live-gauge files go, the durable ones stay, and the scrape keeps
        # answering with whatever is left — a half-empty scheduler is not a
        # failed collection.
        self._write(counter=3, observe=0.5, gauge=7, queue=1)
        pid = None
        for name in os.listdir(self.dir):
            if name.startswith("gauge_live"):
                pid = name.rsplit("_", 1)[-1].removesuffix(".db")
        self.assertIsNotNone(pid, "the child wrote no live-gauge file")
        multiprocess.mark_process_dead(int(pid), path=self.dir)

        samples = self._samples_of(self._scrape())
        self.assertEqual(samples, self._reference())
        self.assertTrue(
            any(line.startswith("test_rust_scrape_tokens_total{") for line in samples),
            "the counters that survive a process death went missing too",
        )

    def _samples_of(self, exposition: str) -> set:
        return _samples(exposition)


if __name__ == "__main__":
    unittest.main()