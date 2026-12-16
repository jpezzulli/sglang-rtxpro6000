"""The `--api-key` contract on the embedded Rust server's listener.

``SGLANG_RUST_SERVER`` moves the HTTP listener from Python to the Rust frontend,
and with it the API-key gate ``add_api_key_middleware`` puts in front of every
Python route. These tests hold that transfer to the contract in
``sglang.srt.utils.auth.decide_request_auth`` — the reference the Rust port copies
— against the real PyO3 extension and a real socket (CPU only, no scheduler, no
GPU):

* with a key configured, a data route is a 401 with Python's own body unless the
  request carries ``Authorization: Bearer <key>``, and the answer never echoes the
  key back;
* the token has to match exactly, in the bearer scheme — an ``admin_api_key``
  authorizes nothing on this listener, which mounts no admin-level route;
* ``/health*``, ``/metrics*`` and ``OPTIONS`` stay public, so liveness probes and
  Prometheus scrapes need no secret;
* with no key configured, the listener answers unauthenticated, as an unkeyed
  server always has.

The key crosses the boundary as a ``Server(...)`` boot argument and not as a
``ServerArgs`` field, which is also why no response here can carry it: that blob is
what ``/server_info`` is shaped out of.

Usage:
python3 -m unittest test_rust_server_api_key
"""

import os
import socket
import unittest
from unittest import mock

import requests

from sglang.srt.rust_extensions import load_rust_extension
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_rust_server_built

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_KEY = "launch-key-abcdef0123456789"
_UNSET = object()


def _server_args(ext, host: str, port: int, mode=None):
    """A boot config with no tokenizer on disk: the server serves HTTP, which is
    all an authorization check needs."""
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
        log_level_http="warning",
        chat_template=None,
        tool_call_parser=None,
        reasoning_parser=None,
        default_chat_template_kwargs=None,
        stream_response_default_include_usage=False,
        tokenizer_worker_num=1,
        detokenizer_worker_num=1,
        skip_tokenizer_init=True,
        incremental_streaming_output=False,
        disaggregation_mode=ext.DisaggregationMode.Null if mode is None else mode,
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
    """A port the OS just handed out and gave back, so no two listeners here want
    the same fixed number. One listener per test method is what actually keeps the
    next bind free."""
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    host, port = probe.getsockname()
    probe.close()
    return host, port


@unittest.skipUnless(is_rust_server_built(), "embedded rust server extension not built")
class TestRustServerApiKey(CustomTestCase):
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
            self.server = None

    def _boot(self, api_key=_UNSET) -> str:
        kwargs = {} if api_key is _UNSET else {"api_key": api_key}
        self.server = self.ext.Server(
            _server_args(self.ext, self.host, self.port),
            http_addr=f"{self.host}:{self.port}",
            **kwargs,
        )
        return f"http://{self.host}:{self.port}"

    def _get(self, url: str, path: str, token: str | None = None) -> requests.Response:
        headers = {} if token is None else {"Authorization": f"Bearer {token}"}
        return requests.get(f"{url}{path}", headers=headers, timeout=10)

    def test_no_key_argument_leaves_the_listener_open(self):
        url = self._boot()
        self.assertEqual(self._get(url, "/get_model_info").status_code, 200)

    def test_empty_key_is_no_key(self):
        # An empty key is no key, as Python's truthiness check reads it.
        url = self._boot("")
        self.assertEqual(self._get(url, "/model_info").status_code, 200)

    def test_pd_prefill_refuses_a_keyed_listener(self):
        # The PD KV bootstrap registry shares this very port and unchanged KV peers
        # register over it without a token, so a gated listener would strand PD
        # transfers. The constructor has to say so before it binds anything.
        args = _server_args(
            self.ext, self.host, self.port, mode=self.ext.DisaggregationMode.Prefill
        )
        with self.assertRaisesRegex(ValueError, "api-key"):
            self.ext.Server(
                args, http_addr=f"{self.host}:{self.port}", api_key=_KEY
            )
        # Nothing was bound, so the port is still the next launch's to take.
        probe = socket.socket()
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((self.host, self.port))
        finally:
            probe.close()

    def test_data_routes_demand_the_bearer_token(self):
        url = self._boot(_KEY)

        for path in ("/get_model_info", "/model_info", "/v1/models"):
            self.assertEqual(self._get(url, path).status_code, 401, path)

        for header in (
            {"Authorization": f"Bearer {_KEY}wrong"},
            {"Authorization": f"Basic {_KEY}"},
            {"Authorization": _KEY},
            {"Authorization": "Bearer"},
            {"Authorization": f"Bearer  {_KEY}"},
        ):
            response = requests.get(f"{url}/get_model_info", headers=header, timeout=10)
            self.assertEqual(response.status_code, 401, header)
            # A wrong guess cannot read the key out of the answer.
            self.assertNotIn(_KEY, response.text)
            self.assertEqual(response.json(), {"error": "Unauthorized"})

        # The body of a rejected request is never parsed: a generate with no token
        # is a 401 whatever it carries.
        rejected = requests.post(f"{url}/generate", json={"text": "hi"}, timeout=10)
        self.assertEqual(rejected.status_code, 401)
        self.assertEqual(
            self._get(url, "/get_model_info", token=_KEY).status_code,
            200,
        )
        # The scheme is matched case-insensitively, as Python matches it.
        response = requests.get(
            f"{url}/model_info", headers={"Authorization": f"BEARER {_KEY}"}, timeout=10
        )
        self.assertEqual(response.status_code, 200)

    def test_health_metrics_and_preflight_stay_public(self):
        # `/health` shares the deep probe with `/health_generate` unless that env
        # knob says otherwise, and the router reads the knob when it is built — so
        # the override has to cover the boot, not just the GET. Forced off (and
        # `patch.dict` restores the inherited value even if an assert fails) so a
        # schedulerless probe cannot 503 its way out of a public-path check.
        with mock.patch.dict(
            os.environ, {"SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false"}
        ):
            url = self._boot(_KEY)
            self.assertEqual(self._get(url, "/health").status_code, 200)
            # Metrics off means the route does not exist — and not that it is
            # hidden behind a key a scraper would have to be given.
            self.assertEqual(self._get(url, "/metrics").status_code, 404)
            preflight = requests.options(f"{url}/v1/chat/completions", timeout=10)
            self.assertNotEqual(preflight.status_code, 401)


if __name__ == "__main__":
    unittest.main()