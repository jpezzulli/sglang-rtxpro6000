"""`/metrics` on the listener of the embedded Rust server.

`SGLANG_RUST_SERVER` moves the api listener from Python to the Rust frontend, and
with it the Prometheus scrape the Python server mounted under `--enable-metrics`.
These are the things that transfer has to keep true, checked against the real
PyO3 extension and a real socket (CPU only — no scheduler, no GPU):

* a scrape is served, with the body the provider returned and its content type;
* a second scrape re-renders instead of replaying the first;
* a scrape Python cannot answer is a generic 500, and the next one works — with
  python's body intact at the front and the Rust server's request series appended;
* metrics off (no provider) means the route does not exist;
* teardown finishes a scrape that is in flight rather than stalling on the GIL or
  letting the render survive into interpreter finalization — on every path: the
  explicit ``shutdown()``, the ordinary release of the extension object, and a
  normal interpreter exit with the server still live. All three still hand the
  port back synchronously, so the next launch can bind it.

The exposition itself — a real `prometheus_client` multiprocess dir — is covered
by `test_rust_server_metrics_scrape.py`; what is under test here is the route and
the Python↔Rust boundary in front of it.

Usage:
python3 -m unittest test_rust_server_metrics_route
python3 test_rust_server_metrics_route.py exit-with-active-callback   # child body
"""

import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import requests
from prometheus_client import CONTENT_TYPE_LATEST

from sglang.srt.rust_extensions import load_rust_extension
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_rust_server_built

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

_EXPOSITION = b"# help\nsglang_prometheus_scraped 1\n"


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


class _Provider:
    """A callback that ends on its own, as `generate_latest` does once the
    interpreter hands the GIL back: it stays inside python long enough that a
    teardown starting now has to wait for it, and says so on both sides."""

    def __init__(self, marker: str | None = None, inside: float = 0.25):
        self.entered, self.finished = threading.Event(), threading.Event()
        self.marker, self.inside = marker, inside

    def __call__(self):
        self.entered.set()
        time.sleep(self.inside)
        if self.marker is not None:
            with open(self.marker, "w") as handle:
                handle.write("drained")
        self.finished.set()
        return _EXPOSITION, CONTENT_TYPE_LATEST


def _scrape_quietly(url: str) -> None:
    """One scrape from a background thread, swallowing the disconnect: the handler
    is aborted as teardown takes the runtime down, so an in-flight scrape may not
    get its 200 back and only its timing matters below."""
    try:
        requests.get(url, timeout=10)
    except requests.RequestException:
        pass


def _exit_with_active_callback() -> None:
    """The child body: a scrape in flight, the server still referenced, main done.

    Nothing closes the server and nothing drops it — the interpreter shuts itself
    down around a live server and a live callback, which is what an unhooked
    teardown aborted on. The only thing that can save it is the cleanup the
    extension registered at boot, so the callback writes `SGLANG_TEST_MARKER` on
    its way out and the parent looks for that file and for a clean exit status.
    """
    ext = load_rust_extension("sglang.srt.rust_extensions._server", mode="never")
    host, port = _free_host_port()
    # Long enough that a teardown which cannot hand the GIL back abandons it.
    provider = _Provider(os.environ["SGLANG_TEST_MARKER"], inside=2.0)
    server = ext.Server(
        _server_args(ext, host, port),
        http_addr=f"{host}:{port}",
        metrics_provider=provider,
    )
    threading.Thread(
        target=_scrape_quietly, args=(f"http://{host}:{port}/metrics",), daemon=True
    ).start()
    provider.entered.wait(10)
    # main ends here, with the scrape still inside the callback.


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

    def tearDown(self):
        if self.server is not None:
            self.server.shutdown()

    def _boot(self, metrics_provider=None):
        self.server = self.ext.Server(
            _server_args(self.ext, self.host, self.port),
            http_addr=f"{self.host}:{self.port}",
            metrics_provider=metrics_provider,
        )
        return self.server

    @property
    def _url(self) -> str:
        return f"http://{self.host}:{self.port}/metrics"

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

    def _start_scrape(self) -> threading.Thread:
        thread = threading.Thread(target=_scrape_quietly, args=(self._url,))
        thread.start()
        self.addCleanup(thread.join, 10)
        return thread

    def test_the_route_is_absent_without_a_provider(self):
        self._boot()
        for path in ("", "/"):
            response = requests.get(self._url + path, timeout=10)
            self.assertEqual(
                response.status_code, 404, f"/metrics{path} was mounted anyway"
            )

    def test_a_scrape_is_served_and_re_rendered(self):
        samples = iter([1, 2])

        def provider():
            return (
                _EXPOSITION + f"scraped {next(samples)}\n".encode(),
                CONTENT_TYPE_LATEST,
            )

        self._boot(provider)
        first = requests.get(self._url, timeout=10)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.headers["Content-Type"], CONTENT_TYPE_LATEST)
        self.assertIn(b"scraped 1", first.content)

        second = requests.get(self._url + "/", timeout=10)
        self.assertEqual(
            second.status_code,
            200,
            "/metrics/ redirected instead of answering (a 307 is a lost scrape)",
        )
        self.assertIn(
            b"scraped 2",
            second.content,
            "the route replayed an old scrape instead of asking python again",
        )

    def test_a_failed_scrape_is_generic_and_the_next_one_works(self):
        answers = iter([RuntimeError("the multiprocess dir went away"), None])

        def provider():
            answer = next(answers)
            if answer is not None:
                raise answer
            return _EXPOSITION, CONTENT_TYPE_LATEST

        self._boot(provider)
        failed = requests.get(self._url, timeout=10)
        self.assertEqual(failed.status_code, 500)
        self.assertNotIn(
            "multiprocess", failed.text, "python internals reached the scrape"
        )
        recovered = requests.get(self._url, timeout=10)
        self.assertEqual(recovered.status_code, 200)
        # The provider's own body, whole and first: the request series the Rust
        # server accounts for itself are appended to the scheduler's rendering,
        # never a substitute for it.
        self.assertTrue(
            recovered.content.startswith(_EXPOSITION),
            f"python's rendering did not come through intact: {recovered.content!r}",
        )
        # The seven request families, which no scheduler sample can supply.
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
                recovered.content,
                f"{family.decode()} is missing from the scrape",
            )
        self.assertIn(
            b'sglang:num_requests_total{engine_type="unified",is_streaming="false"'
            b',model_name="dummy"} 0',
            recovered.content,
            "the request series are not labelled as python labels them: "
            f"{recovered.content!r}",
        )

    def _assert_teardown_drains(self, teardown) -> float:
        """Teardown with one scrape inside the callback, and what it owes us."""
        provider = _Provider()
        self._boot(provider)
        scrape = self._start_scrape()
        self.assertTrue(provider.entered.wait(10), "the scrape never reached python")

        started = time.monotonic()
        teardown()
        elapsed = time.monotonic() - started

        # The callback is finite, so waiting for it is bounded — but the wait has
        # to happen, with the GIL handed back: returning here with the render
        # still inside python is what lets it survive into finalization.
        self.assertTrue(
            provider.finished.is_set(),
            "teardown returned with the callback still inside the interpreter",
        )
        self._rebind()
        scrape.join(10)
        self.assertLess(elapsed, 2.0, f"teardown waited {elapsed:.1f}s on the GIL")
        return elapsed

    def test_explicit_shutdown_finishes_the_scrape_in_flight(self):
        self._assert_teardown_drains(lambda: self.server.shutdown())

    def test_a_normal_drop_finishes_the_scrape_in_flight(self):
        # This is the teardown the scheduler actually takes: the object is simply
        # released, by a thread that holds the GIL, which a plain Rust `Drop`
        # cannot put down without help.
        self._assert_teardown_drains(lambda: setattr(self, "server", None))

    def test_boot_registers_the_exit_hook_that_drains_the_callback(self):
        # The cleanup a direct `_server.Server` depends on at exit, called here by
        # hand: what it must do is finish the callback already inside python, and
        # it must be safe to call again after the owner closed the server.
        provider = _Provider(inside=0.5)
        registered = []
        with mock.patch("atexit.register", registered.append):
            self._boot(provider)
        self.assertTrue(registered, "a metrics server registered no exit cleanup")
        self._start_scrape()
        provider.entered.wait(10)

        for hook in registered:
            hook()
        self.assertTrue(
            provider.finished.is_set(),
            "the exit cleanup returned with the callback still inside the interpreter",
        )
        for hook in registered:
            hook()  # idempotent: the owner's close and the drop follow

    def test_a_drop_gives_the_port_back_for_reuse(self):
        # Idle, and with metrics off: the synchronous worker cleanup must still
        # have happened by the time the released server returns, and nothing else
        # about that server's teardown changed — including no exit cleanup, since
        # without the flag there is no callback to drain.
        registered: list = []
        with mock.patch("atexit.register", registered.append):
            self._boot()
        self.assertEqual(
            registered, [], "a server without the flag registered exit cleanup"
        )
        self.server = None
        self._rebind()

    def test_exit_with_an_active_callback_and_a_live_server(self):
        # The case a `Drop` cannot fix: nothing closes or releases the server, and
        # the interpreter is already finalizing when it is freed. Checked on the
        # real exit status of a real interpreter, not on a client's response.
        with tempfile.TemporaryDirectory() as tmpdir:
            marker = os.path.join(tmpdir, "marker")
            result = subprocess.run(
                [sys.executable, __file__, "exit-with-active-callback"],
                env=dict(os.environ, SGLANG_TEST_MARKER=marker),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertTrue(
                os.path.exists(marker),
                f"the callback did not outlive the interpreter: {result.stderr[-2000:]}",
            )


if __name__ == "__main__":
    if sys.argv[1:] == ["exit-with-active-callback"]:
        _exit_with_active_callback()
    else:
        unittest.main()
