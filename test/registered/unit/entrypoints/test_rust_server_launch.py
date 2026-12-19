"""CPU unit tests for the SGLANG_RUST_SERVER=1 launch dispatch.

Proves the embedded Rust recipe dispatches without importing the Python
HTTP app (whose FastAPI ``app`` is constructed at import time -- asserted in
a fresh interpreter child so prior collection cannot skew the proof), that
the real generation warmup still runs -- with the api_key Authorization
header -- before readiness is announced, that warmup/launch errors
propagate with no runtime fallback, that unrelated entrypoints keep Python
dispatch, and that the launch-time server_args logs redact API keys.
"""

import asyncio
import inspect
import os
import subprocess
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import requests

from sglang.launch_server import run_server
from sglang.srt.entrypoints import rust_launch
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HTTP_SERVER_MODULE = "sglang.srt.entrypoints.http_server"
READY_MESSAGE = "The server is fired up and ready to roll!"
API_KEY_HEADER = {"Authorization": "Bearer penny-test-key"}
_CHILD_ENV = "SGLANG_TEST_RUST_DISPATCH_CHILD"
_CHILD_METHOD = "test_a1_child_keeps_app_module_absent"


def _fake_server_args(**overrides):
    fields = dict(
        encoder_only=False,
        smg_grpc_mode=False,
        grpc_mode=False,
        use_ray=False,
        api_key="penny-test-key",
        skip_tokenizer_init=False,
        language_only=False,
        language_model_only=False,
        debug_tensor_dump_input_file=None,
    )
    fields.update(overrides)
    args = SimpleNamespace(**fields)
    args.resolve_once = lambda: None
    args.url = lambda: "http://127.0.0.1:30000"
    args.ssl_verify = lambda: False
    return args


class _Response:
    status_code = 200
    text = ""

    def json(self):
        return {"is_generation": True, "has_image_understanding": False}


class _WarmupPatchMixin:
    """Stubs the process/HTTP edges around the real dispatch and warmup."""

    def _install_context(self):
        override = get_context().override_server_args(
            skip_server_warmup=False, disaggregation_mode="null", dp_size=1
        )
        override.install()
        self.addCleanup(override.restore)

    def _patch_launch(self, events):
        scheduler_init_result = SimpleNamespace(
            block_until_scheduler_exits=lambda: events.append("block")
        )

        def fake_launch_subprocesses(**kwargs):
            events.append("launch")
            self.assertEqual(
                sorted(kwargs),
                [
                    "init_tokenizer_manager_func",
                    "run_detokenizer_process_func",
                    "run_scheduler_process_func",
                    "server_args",
                ],
            )
            return (None, None, None, scheduler_init_result, None, None)

        return patch.object(
            rust_launch.Engine,
            "_launch_subprocesses",
            staticmethod(fake_launch_subprocesses),
        )


class TestRustServerLaunch(_WarmupPatchMixin, unittest.TestCase):
    def test_a_rust_dispatch_never_imports_python_http_app(self):
        # Fresh interpreter: the only proof immune to sibling tests that
        # import the real app during collection. The child runs the single
        # dispatch method below; nothing real is launched.
        child_env = dict(os.environ, **{_CHILD_ENV: "1"})
        python_path = [p for p in sys.path if p]
        if child_env.get("PYTHONPATH"):
            python_path += child_env["PYTHONPATH"].split(os.pathsep)
        child_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_path))
        proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "-v",
                f"TestRustServerLaunch.{_CHILD_METHOD}",
            ],
            env=child_env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"child stdout:\n{proc.stdout[-2000:]}\nchild stderr:\n{proc.stderr[-2000:]}",
        )

    @unittest.skipUnless(
        os.environ.get(_CHILD_ENV) == "1",
        f"fresh-interpreter proof; run by test_a as a child ({_CHILD_ENV}=1)",
    )
    def test_a1_child_keeps_app_module_absent(self):
        # After all test/dispatch imports: the app module is not loaded.
        self.assertNotIn(HTTP_SERVER_MODULE, sys.modules)

        events = []

        def fake_get(url, **kwargs):
            events.append("model_info")
            self.assertEqual(url, "http://127.0.0.1:30000/model_info")
            self.assertEqual(kwargs["headers"], API_KEY_HEADER)
            return _Response()

        def fake_post(url, **kwargs):
            events.append("warmup")
            self.assertEqual(url, "http://127.0.0.1:30000/generate")
            self.assertEqual(kwargs["headers"], API_KEY_HEADER)
            # Readiness must not have been announced before the warmup returns.
            self.assertFalse(any(READY_MESSAGE in line for line in logs.output))
            return _Response()

        self._install_context()
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            self._patch_launch(events),
            patch.object(rust_launch.time, "sleep", lambda _s: None),
            patch.object(rust_launch.requests, "get", fake_get),
            patch.object(rust_launch.requests, "post", fake_post),
            self.assertLogs(rust_launch.logger, "INFO") as logs,
        ):
            run_server(_fake_server_args())

        self.assertEqual(events, ["launch", "model_info", "warmup", "block"])
        self.assertTrue(any(READY_MESSAGE in line for line in logs.output))
        # After the real dispatch: still no Python HTTP app anywhere.
        self.assertNotIn(HTTP_SERVER_MODULE, sys.modules)

    def test_b_launch_callback_runs_between_warmup_and_blocking(self):
        events = []

        def fake_get(url, **kwargs):
            events.append("model_info")
            return _Response()

        def fake_post(url, **kwargs):
            events.append("warmup")
            return _Response()

        self._install_context()
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            self._patch_launch(events),
            patch.object(rust_launch.time, "sleep", lambda _s: None),
            patch.object(rust_launch.requests, "get", fake_get),
            patch.object(rust_launch.requests, "post", fake_post),
        ):
            rust_launch.launch_rust_server(
                _fake_server_args(), launch_callback=lambda: events.append("callback")
            )

        self.assertEqual(
            events, ["launch", "model_info", "warmup", "callback", "block"]
        )

    def test_c_warmup_failure_kills_process_tree_no_fallback(self):
        def broken_get(url, **kwargs):
            raise requests.exceptions.ConnectionError("not listening")

        self._install_context()
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            patch.object(rust_launch.time, "sleep", lambda _s: None),
            patch.object(rust_launch.requests, "get", broken_get),
            patch.object(rust_launch, "kill_process_tree") as kill,
        ):
            warmed = rust_launch._execute_server_warmup(_fake_server_args())

        self.assertFalse(warmed)
        kill.assert_called_once_with(os.getpid())

    def test_d_launch_error_propagates(self):
        self._install_context()
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            patch.object(
                rust_launch.Engine,
                "_launch_subprocesses",
                staticmethod(
                    lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
                ),
            ),
        ):
            with self.assertRaises(RuntimeError):
                rust_launch.launch_rust_server(_fake_server_args())

    def test_e_unrelated_entrypoints_keep_python_dispatch(self):
        calls = []
        # Pin a plain policy so this branch's asyncio.run does not depend on
        # the process-wide loop policy tokenizer_manager installs at import.
        old_policy = asyncio.get_event_loop_policy()
        asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
        self.addCleanup(asyncio.set_event_loop_policy, old_policy)

        encoder_module = ModuleType("sglang.srt.disaggregation.encoder.http_server")
        encoder_module.launch_server = lambda server_args: calls.append("encoder")
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            patch.dict(
                sys.modules,
                {"sglang.srt.disaggregation.encoder.http_server": encoder_module},
            ),
        ):
            run_server(_fake_server_args(encoder_only=True))

        self.assertEqual(calls, ["encoder"])

        grpc_module = ModuleType("sglang.srt.entrypoints.grpc_server")

        async def serve_grpc(server_args):
            calls.append("grpc")

        grpc_module.serve_grpc = serve_grpc
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            patch.dict(
                sys.modules, {"sglang.srt.entrypoints.grpc_server": grpc_module}
            ),
        ):
            run_server(_fake_server_args(smg_grpc_mode=True))

        self.assertEqual(calls, ["encoder", "grpc"])

    def test_f_plain_http_mode_still_dispatches_to_http_server(self):
        calls = []
        module = ModuleType(HTTP_SERVER_MODULE)
        module.launch_server = lambda server_args: calls.append(server_args)
        with (
            envs.SGLANG_RUST_SERVER.override(False),
            patch.dict(sys.modules, {HTTP_SERVER_MODULE: module}),
            patch.object(
                rust_launch,
                "launch_rust_server",
                side_effect=AssertionError("unexpected Rust dispatch"),
            ),
        ):
            run_server(_fake_server_args())

        self.assertEqual(len(calls), 1)

    def test_g_launch_logs_redact_credentials(self):
        from sglang.srt.entrypoints import engine as engine_module

        creds = {
            "api_key": "sk-synthetic-api",
            "admin_api_key": "sk-synthetic-admin",
            "model_path": "/synthetic/model",
        }
        fake_args = SimpleNamespace(resolved_dict=lambda: dict(creds))
        with self.assertLogs(engine_module.logger, "INFO") as logs:
            engine_module.logger.info(
                f"server_args={engine_module._redacted_server_args_for_log(fake_args)}"
            )
        line = logs.output[0]
        self.assertNotIn("sk-synthetic-api", line)
        self.assertNotIn("sk-synthetic-admin", line)
        self.assertIn("***", line)
        self.assertIn("/synthetic/model", line)
        self.assertEqual(creds["api_key"], "sk-synthetic-api")
        self.assertEqual(creds["admin_api_key"], "sk-synthetic-admin")

        # Unset credentials are left alone (no bogus masking noise).
        bare = SimpleNamespace(resolved_dict=lambda: {"api_key": None})
        self.assertIsNone(engine_module._redacted_server_args_for_log(bare)["api_key"])

        # Both INFO launch logs go through the redactor; the /server_info
        # readback projection is untouched.
        src = inspect.getsource(engine_module)
        self.assertEqual(
            src.count("server_args={_redacted_server_args_for_log(server_args)}"), 2
        )
        self.assertNotIn("server_args={server_args.resolved_dict()}", src)
        self.assertIn("**self.tokenizer_manager.server_args.resolved_dict()", src)


if __name__ == "__main__":
    unittest.main()
