"""`/metrics` on the listener of the embedded Rust server.

`SGLANG_RUST_SERVER` moves the api listener from Python to the Rust frontend, and
with it the Prometheus scrape the Python server mounted under `--enable-metrics`.
Since the native reader landed, `/metrics` is served by Rust reading the
scheduler's `PROMETHEUS_MULTIPROC_DIR` files itself — no callback, no interpreter
on the scrape path, no exit cleanup to drain one. These are the things that
transfer has to keep true, checked against the real PyO3 extension and a real
socket (CPU only — no scheduler, no GPU):

* metrics off (no dir) means the route does not exist, on either path, and a
  metrics launch registers no interpreter-exit cleanup anymore;
* a scrape is a 200 with the version content type on both `/metrics` and
  `/metrics/`, and carries the request series the Rust server accounts for
  itself — the families no scheduler sample can supply, appended after
  whatever the dir holds, labelled as python labels them;
* the reader re-walks the dir per scrape: samples written between two scrapes
  are in the second one, not a replay of the first;
* a file the reader cannot parse — or a dir that is gone — is a generic 500,
  and the next scrape of a repaired dir works: a bad sample must not read as
  an empty server, and a failed scrape must not poison the route;
* teardown hands the port back synchronously — idle, after a completed
  scrape, and at interpreter exit with the server still held — because the
  next launch binds that port. (Drop-during-a-live-scrape is pinned in Rust,
  where the reader is: `dropping_the_runtime_frees_the_port_at_once` hand-
  offs inside the read itself, bounded and test-only.)

The exposition itself — the real `prometheus_client` file format, merge
semantics and text rendering — is covered by `test_rust_server_metrics_scrape.py`;
what is under test here is the route and the Python↔Rust boundary in front of
it.

Usage:
python3 -m unittest test_rust_server_metrics_route
"""

import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import requests

from sglang.srt.rust_extensions import load_rust_extension
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_rust_server_built

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

# The content type `generate_latest`'s output is published as — the format
# version the native reader emits.
CONTENT_TYPE = "text/plain; version=1.0.0; charset=utf-8"


def _db(records):
    """The bytes of one multiprocess `.db` file: the 4-byte committed length,
    4 bytes of padding, then records as `MmapedDict._init_value` lays them out
    (length, `json.dumps(..., sort_keys=True)` key, space padding to the next
    8-byte boundary — always at least 1 byte and always 8 when the length
    alone aligns — then the value and timestamp as two doubles), then the
    preallocated capacity."""
    body = b""
    for family, name, labels, help_text, value in records:
        key = json.dumps(
            [family, name, dict(labels), help_text], sort_keys=True
        ).encode()
        body += struct.pack("<i", len(key))
        body += key
        body += b" " * (8 - (len(key) + 4) % 8)
        body += struct.pack("<dd", value, 0.0)
    return struct.pack("<ii", 8 + len(body), 0) + body + b"\xc7" * (1 << 16)


def _server_args(ext, host: str, port: int):
    """A boot config with no tokenizer on disk: the server serves HTTP, which is
    all a scrape needs (and `/generate` would not answer here)."""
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


def _free_host_port() -> tuple[str, int]:
    """A port handed out by the OS and released again: the same trick the
    extension's own runtime tests use to avoid port races."""
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    host, port = probe.getsockname()
    probe.close()
    return host, port


class _ScrapeThread(threading.Thread):
    """One scrape from a background thread, swallowing the disconnect: the
    handler is aborted as teardown takes the runtime down, so an in-flight
    scrape may not get its 200 back and only its timing matters below."""

    def __init__(self, url: str):
        super().__init__(daemon=True)
        self.url = url
        self.ok = False

    def run(self):
        try:
            self.ok = requests.get(self.url, timeout=10).status_code == 200
        except requests.RequestException:
            pass


@unittest.skipUnless(is_rust_server_built(), "embedded rust server extension not built")
class TestRustServerMetricsRoute(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # `never`: a test must not start a cargo build of the frontend.
        cls.ext = load_rust_extension(
            "sglang.srt.rust_extensions._server", mode="never"
        )

    def setUp(self):
        self.host, self.port = _free_host_port()
        self.server = None
        multiproc_dir = tempfile.TemporaryDirectory()
        self.addCleanup(multiproc_dir.cleanup)
        self.dir = multiproc_dir.name

    def tearDown(self):
        if self.server is not None:
            self.server.shutdown()

    def _boot(self, metrics_dir=None):
        registered = []
        with mock.patch("atexit.register", registered.append):
            self.server = self.ext.Server(
                _server_args(self.ext, self.host, self.port),
                http_addr=f"{self.host}:{self.port}",
                metrics_dir=metrics_dir,
            )
        # A scrape never enters the interpreter now, so there is nothing to
        # drain at teardown and no exit cleanup is registered — on either
        # launch.
        self.assertEqual(registered, [], "the boot registered an exit cleanup")
        return self.server

    @property
    def _url(self) -> str:
        return f"http://{self.host}:{self.port}/metrics"

    def _write(self, *files) -> None:
        for name, body in files:
            with open(os.path.join(self.dir, name), "wb") as handle:
                handle.write(body)

    def _rebind(self) -> None:
        """The next launch's bind, in this thread, right now.

        A listener still open behind a released server is an `EADDRINUSE` for the
        next startup, which is what SO_REUSEADDR is there to let you avoid.
        """
        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.host, self.port))
        except OSError as e:
            self.fail(f"the port was not reusable right after the drop: {e}")
        finally:
            sock.close()

    def test_the_route_is_absent_without_a_dir(self):
        self._boot()
        for path in ("", "/"):
            response = requests.get(self._url + path, timeout=10)
            self.assertEqual(
                response.status_code, 404, f"/metrics{path} was mounted anyway"
            )

    def test_a_scrape_carries_the_request_series(self):
        # An empty dir is a valid snapshot: the scheduler has rendered nothing
        # yet, but the seven families this server owns must still be there, in
        # Python's label shape, from the first scrape.
        self._boot(self.dir)
        response = requests.get(self._url, timeout=10)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Content-Type"], CONTENT_TYPE)
        for family in (
            b"# TYPE sglang:num_requests_total counter",
            b"# TYPE sglang:prompt_tokens_total counter",
            b"# TYPE sglang:generation_tokens_total counter",
            b"# TYPE sglang:cached_tokens_total counter",
            b"# TYPE sglang:time_to_first_token_seconds histogram",
            b"# TYPE sglang:inter_token_latency_seconds histogram",
            b"# TYPE sglang:e2e_request_latency_seconds histogram",
        ):
            self.assertIn(
                family,
                response.content,
                f"{family.decode()} is missing from the scrape",
            )
        self.assertIn(
            b'sglang:num_requests_total{engine_type="unified",is_streaming="false"'
            b',model_name="dummy"} 0',
            response.content,
            "the request series are not labelled as python labels them: "
            f"{response.content!r}",
        )

    def test_the_route_answers_both_paths_without_redirecting(self):
        self._boot(self.dir)
        response = requests.get(self._url + "/", timeout=10, allow_redirects=False)
        self.assertEqual(
            response.status_code,
            200,
            "/metrics/ redirected instead of answering (a 307 is a lost scrape)",
        )

    def test_the_scrape_re_reads_the_dir(self):
        counter = (
            "test_rust_route_tokens",
            "test_rust_route_tokens_total",
            (),
            "t",
            3.0,
        )
        self._boot(self.dir)
        self._write(("counter_1.db", _db([counter])))
        first = requests.get(self._url, timeout=10)
        self.assertIn(b"test_rust_route_tokens_total 3.0", first.content)

        # A second writer process, then a bumped first one: every scrape is the
        # dir's current state, never a cached body.
        self._write(("counter_2.db", _db([counter])))
        self._write(
            (
                "counter_1.db",
                _db(
                    [
                        (
                            "test_rust_route_tokens",
                            "test_rust_route_tokens_total",
                            (),
                            "t",
                            5.0,
                        )
                    ]
                ),
            )
        )
        second = requests.get(self._url, timeout=10)
        self.assertIn(
            b"test_rust_route_tokens_total 8.0",
            second.content,
            "the route served a scrape from before the new samples",
        )

    def test_a_malformed_file_is_generic_and_the_next_scrape_works(self):
        self._boot(self.dir)
        whole = _db(
            [("test_rust_route_tokens", "test_rust_route_tokens_total", (), "t", 1.0)]
        )
        self._write(("counter_1.db", whole[:12]))
        failed = requests.get(self._url, timeout=10)
        self.assertEqual(failed.status_code, 500)
        self.assertNotIn(
            "counter_1", failed.text, "the reader's internals reached the scrape"
        )
        self._write(("counter_1.db", whole))
        recovered = requests.get(self._url, timeout=10)
        self.assertEqual(recovered.status_code, 200)
        self.assertIn(b"test_rust_route_tokens_total 1.0", recovered.content)

    def test_a_vanished_dir_fails_the_scrape_and_coming_back_fixes_it(self):
        # Metrics on, dir gone: the Python mount raised per request too — a
        # scrape the reader cannot answer is a 500, not an empty 200 — and the
        # route is fine again the moment the dir is.
        self._boot(self.dir)
        os.rmdir(self.dir)
        failed = requests.get(self._url, timeout=10)
        self.assertEqual(failed.status_code, 500)
        self.assertEqual(failed.text, "metrics collection failed\n")

        os.mkdir(self.dir)
        self._write(
            (
                "counter_1.db",
                _db(
                    [
                        (
                            "test_rust_route_tokens",
                            "test_rust_route_tokens_total",
                            (),
                            "t",
                            2.0,
                        )
                    ]
                ),
            )
        )
        recovered = requests.get(self._url, timeout=10)
        self.assertEqual(recovered.status_code, 200)
        self.assertIn(b"test_rust_route_tokens_total 2.0", recovered.content)

    def test_a_drop_gives_the_port_back_for_reuse(self):
        # Idle, and with metrics off: the synchronous worker cleanup must still
        # have happened by the time the released server returns, and nothing
        # else about that server's teardown changed.
        self._boot()
        self.server = None
        self._rebind()

    def test_a_drop_after_a_served_scrape_gives_the_port_back(self):
        # Metrics on, one full scrape answered, then the ordinary release:
        # the synchronous worker cleanup must still have happened by the
        # time the released server returns, and the next launch must find
        # the port. (The drop-*while-scraping* case is pinned on the Rust
        # side, at the reader itself; a Python test here could only hope to
        # land inside a file read, and faking that with a pipe would be the
        # behavior this reader deliberately does not have.)
        self._boot(self.dir)
        self._write(("counter_1.db", _db([("t", "t_total", (), "h", 1.0)])))
        response = requests.get(self._url, timeout=10)
        self.assertEqual(response.status_code, 200)
        started = time.monotonic()
        self.server = None
        elapsed = time.monotonic() - started
        self._rebind()
        self.assertLess(elapsed, 2.0, f"the drop took {elapsed:.1f}s")

    def test_exit_with_a_live_server(self):
        # Nothing closes the server: main ends with it still referenced, and
        # the interpreter finalizes around it. Before that, a scrape proves
        # the server is genuinely live (not collected early) at the very end
        # of the process's normal life. What may NOT happen is a hang or a
        # nonzero exit — there is no interpreter-side drain left to wait on,
        # so the ordinary Drop is all teardown there is.
        result = subprocess.run(
            [sys.executable, __file__, "exit-with-scrape", self.dir],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


_HELD: list = []


def _exit_with_scrape(multiproc_dir: str) -> None:
    """The child body: a served scrape, then main ends with the server still
    in `_HELD` — the finalization the scheduler's crash path actually takes."""
    ext = load_rust_extension("sglang.srt.rust_extensions._server", mode="never")
    host, port = _free_host_port()
    server = ext.Server(
        _server_args(ext, host, port),
        http_addr=f"{host}:{port}",
        metrics_dir=multiproc_dir,
    )
    _HELD.append(server)
    with open(os.path.join(multiproc_dir, "counter_1.db"), "wb") as handle:
        handle.write(_db([("t", "t_total", (), "h", 1.0)]))
    scrape = _ScrapeThread(f"http://{host}:{port}/metrics")
    scrape.start()
    scrape.join(30)
    assert scrape.ok, "the live server did not answer the last scrape"
    # main ends here, server still referenced by _HELD, nothing closed.


if __name__ == "__main__":
    if sys.argv[1:2] == ["exit-with-scrape"]:
        _exit_with_scrape(sys.argv[2])
    else:
        unittest.main()
