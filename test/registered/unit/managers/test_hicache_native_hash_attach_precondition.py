"""HiCache storage attach must not half-enable when the native hash extension
cannot build.

Storage page keys are produced by the C++ hash extension. If it fails to build
or load, every storage lookup silently misses while backups keep writing pages.
``HiCacheController.attach_storage_backend`` therefore preflights the extension
before it creates or enables any backend, so attach raises actionably and leaves
the controller in its prior (storage-disabled) state.
"""

import unittest
from unittest import mock

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.cpp_utils.native_hash import _load_native_hash_module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNativeHashAttachPrecondition(CustomTestCase):
    def test_attach_fails_before_the_backend_when_native_hash_cannot_build(self):
        controller = HiCacheController.__new__(HiCacheController)
        controller.enable_storage = False

        # A build/load failure must propagate; if attach somehow got past the
        # preflight, these stubs keep the test on CPU and prove a backend was
        # never created or enabled.
        with mock.patch.object(
            HiCacheController, "_stop_storage_threads"
        ), mock.patch.object(
            HiCacheController,
            "_generate_storage_config",
            side_effect=AssertionError("backend config built before native-hash check"),
        ), mock.patch(
            "sglang.srt.mem_cache.storage.StorageBackendFactory.create_backend"
        ) as create_backend:
            _load_native_hash_module.cache_clear()
            try:
                with mock.patch(
                    "sglang.srt.utils.cpp_extension_loader.load_extension_with_recovery",
                    side_effect=OSError("openssl/sha.h: No such file"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "libssl-dev"):
                        controller.attach_storage_backend(storage_backend="dynamic")
            finally:
                _load_native_hash_module.cache_clear()

        create_backend.assert_not_called()
        self.assertFalse(controller.enable_storage)


if __name__ == "__main__":
    unittest.main()
