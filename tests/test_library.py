import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rmetric import TrainingMonitor, ReliabilityMonitor


class MonitorTests(unittest.TestCase):
    def test_stdlib_only(self):
        subprocess.run([sys.executable, "-S", "-c",
                        "import rmetric, sys; assert 'torch' not in sys.modules; "
                        "assert 'transformers' not in sys.modules; rmetric.TrainingMonitor()"],
                       cwd=Path(__file__).resolve().parents[1], check=True)

    def test_no_fabricated_worker_population(self):
        m = TrainingMonitor(warmup=0)
        for step in range(1, 51):
            sample = m.observe(step, 1.0, worker_norms=[1.] if step % 2 else None)
            self.assertIsNone(sample["sigma_sq"])
            self.assertEqual(sample["r_metric"], 0)
            self.assertFalse(sample["alert"])
        self.assertIsNone(sample["grad_norm"])

    def test_full_observation_and_default_warning(self):
        m = TrainingMonitor()
        ref = ReliabilityMonitor()
        for i in range(1, 5):
            m.log_hardware_event()
            ref.log_hardware_event(i)
            row = m.observe(i * 10, i ** 2, worker_norms=[1, 1 + i])
            expected = ref.update(i * 10, i, [1, 1 + i], i ** 2)
            self.assertEqual(row["lambda"], i)
            self.assertEqual(row["sigma_sq"], i ** 2 / 4)
            if i > 1:
                self.assertAlmostEqual(row["r_metric"], expected["r_metric"])
            self.assertEqual(row["new_alert"], i == 4)

    def test_notification_on_transition_and_rearm(self):
        seen = []
        with TemporaryDirectory() as directory:
            log = Path(directory) / "nested/events.jsonl"
            m = TrainingMonitor(threshold=.1, warmup=0, on_alert=seen.append, log_path=log)
            with self.assertLogs("rmetric", level="WARNING") as logs:
                for step, loss in enumerate([1., 3., 5., 3., 8.], 1):
                    m.observe(step, loss)
            self.assertEqual(len(logs.records), 2)
            self.assertEqual([r["step"] for r in seen], [2, 5])
            records = list(map(json.loads, log.read_text(encoding="utf8").splitlines()))
            self.assertEqual([r["new_alert"] for r in records], [False, True, False, False, True])
            self.assertEqual(records[-1], m.last_sample)

    def test_nonfinite_is_separate_from_score_and_does_not_poison_history(self):
        m = TrainingMonitor()
        m.observe(1, 1.)
        with self.assertLogs("rmetric"):
            a = m.observe(2, math.nan)
            b = m.observe(3, 2., worker_norms=[math.inf])
        self.assertEqual((a["reason"], b["reason"]), ("nonfinite_loss", "nonfinite_gradient"))
        self.assertTrue(a["new_alert"] and b["new_alert"])
        self.assertIsNone(a["r_metric"])
        json.dumps([a, b], allow_nan=False)
        self.assertEqual(m.observe(4, 3.)["delta_l"], 2.)

    def test_invalid_steps_and_observer_errors(self):
        def bad_handler(sample):
            raise RuntimeError("broken handler")

        m = TrainingMonitor(on_alert=bad_handler)
        m.observe(4, 1.)
        for step in [4, 3, -1, 5.0]:
            with self.assertRaises(ValueError):
                m.observe(step, 1.)
        with self.assertLogs("rmetric", level="ERROR"):
            m.observe(5, math.inf)
        self.assertEqual(m.last_sample["step"], 5)
