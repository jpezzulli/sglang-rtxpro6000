"""The scrape provider the embedded Rust server serves `/metrics` with.

``RustServer.launch`` hands :func:`_scrape_prometheus` to the Rust api server in
place of the Python api-server's Prometheus mount, so this is the mount's own
contract on the CPU: what a scheduler process wrote to the multiprocess dir comes
back as exposition text under the content type it is published as, what it writes
next comes back on the next scrape, and a scheduler that produced nothing scrapes
as nothing (the Rust route invents no samples of its own).

The write half runs in a child interpreter on purpose: ``prometheus_client``
chooses multiprocess mode when it is first imported, so a child writes the ``.db``
files exactly as a worker does and the scrape only ever reads them back.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from prometheus_client import CONTENT_TYPE_LATEST
from prometheus_client.parser import text_string_to_metric_families

from sglang.srt.managers.rust_server import _scrape_prometheus
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_WRITE_SAMPLE = """
import os
from prometheus_client import Counter

Counter("test_rust_scrape_tokens", "tokens counted", ["phase"]).labels("decode").inc(
    float(os.environ["SGLANG_TEST_SCRAPE_INCREMENT"]))
"""


class TestRustServerMetricsScrape(CustomTestCase):
    def setUp(self):
        multiproc_dir = tempfile.TemporaryDirectory()
        self.addCleanup(multiproc_dir.cleanup)
        env = mock.patch.dict(
            os.environ, {"PROMETHEUS_MULTIPROC_DIR": multiproc_dir.name}
        )
        env.start()
        self.addCleanup(env.stop)
        self.dir = multiproc_dir.name

    def _write(self, increment: float) -> None:
        subprocess.run(
            [sys.executable, "-c", _WRITE_SAMPLE],
            check=True,
            env=dict(os.environ, SGLANG_TEST_SCRAPE_INCREMENT=str(increment)),
        )

    def _scrape(self) -> bytes:
        body, content_type = _scrape_prometheus()
        self.assertEqual(
            content_type,
            CONTENT_TYPE_LATEST,
            "the scrape is not published as prometheus_client's own plaintext",
        )
        return body

    def _counter_value(self, body: bytes) -> float:
        for family in text_string_to_metric_families(body.decode()):
            for sample in family.samples:
                if sample.name == "test_rust_scrape_tokens_total":
                    return sample.value
        self.fail(f"the written counter is missing from the scrape: {body!r}")

    def test_scrape_returns_the_written_samples(self):
        self._write(3)
        self.assertEqual(self._counter_value(self._scrape()), 3.0)

    def test_the_next_scrape_sees_the_new_samples(self):
        self._write(3)
        first = self._scrape()
        self._write(5)
        second = self._scrape()
        self.assertEqual(self._counter_value(first), 3.0)
        self.assertEqual(
            self._counter_value(second),
            8.0,
            "the route served a scrape from before the new samples",
        )

    def test_nothing_written_scrapes_as_nothing(self):
        # A fresh registry: the process/python collectors are not mounted on the
        # scrape either, so an idle scheduler reports zero metrics rather than
        # whatever the scraping process happens to own.
        self.assertEqual(
            list(text_string_to_metric_families(self._scrape().decode())), []
        )


if __name__ == "__main__":
    unittest.main()
