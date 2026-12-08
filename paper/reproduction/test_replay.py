"""Regression checks for a stalled Kaleido export, without launching Chrome."""

import subprocess
import unittest
from time import perf_counter
from unittest.mock import patch

import plotly.graph_objects as go

import replay


class ExportTimeoutTest(unittest.TestCase):
    def test_stalled_export_raises_and_stops_worker(self):
        workers = []
        popen = subprocess.Popen

        def record_worker(*args, **kwargs):
            worker = popen(*args, **kwargs)
            workers.append(worker)
            return worker

        started = perf_counter()
        with patch.object(replay, "PNG_EXPORT_WORKER", "import time; time.sleep(60)"), \
                patch.object(replay.subprocess, "Popen", side_effect=record_worker):
            with self.assertRaisesRegex(TimeoutError, "export stalled"):
                replay.render_png(go.Figure(), timeout=0.5)

        self.assertLess(perf_counter() - started, 10)
        self.assertIsNotNone(workers[0].poll(), "The stalled export worker was left running")

    def test_export_failure_surfaces_renderer_error(self):
        with patch.object(replay, "PNG_EXPORT_WORKER", "raise RuntimeError('renderer failed')"):
            with self.assertRaisesRegex(RuntimeError, "renderer failed"):
                replay.render_png(go.Figure(), timeout=5)


if __name__ == "__main__":
    unittest.main()
