import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from main_scripts.benchmark import control_threshold
from main_scripts.evaluation import ROOT, alerts, compare, evaluate, load_runs, parse_log, summarize
from main_scripts.metric import Normalizer, ReliabilityMonitor, WEIGHTS
from main_scripts.real_simulator import configurations, generate, simulate
from main_scripts.release import archived_rows, validate_archive


class MetricTests(unittest.TestCase):
    def test_algorithm_one(self):
        n = Normalizer()
        self.assertAlmostEqual(n.update(2), 1 / (1 + math.exp(2)))
        self.assertAlmostEqual(n.update(2), 1 / (1 + math.exp(.8)))
        self.assertAlmostEqual(n.update(1), 1 / (1 + math.exp(4*(.5-.21))))
        self.assertAlmostEqual(n.update(1.5), 1 / (1 + math.exp(4*(.5-(.7*.21+.3/3)))))

    def test_windows_and_absolute_drift(self):
        m = ReliabilityMonitor()
        for i in range(1, 103):
            r = m.update(i, i, [1, 3], 103-i)
        self.assertEqual(len(m.normalizers[0].history), 100)
        self.assertEqual(len(m.losses), 10)
        self.assertEqual(r["sigma_sq"], 1)
        self.assertEqual(r["delta_l"], 5.5)
        self.assertEqual(m.normalizers[2].history[0], 1.5)
        self.assertEqual(WEIGHTS, (.1, .45, .7))

    def test_rate_and_boundary(self):
        m = ReliabilityMonitor(window_seconds=60)
        m.log_hardware_event(0)
        m.log_hardware_event(10)
        self.assertEqual(m.update(1, 60, [2], 1)["lambda"], 120)
        self.assertEqual(m.update(2, 61, [2], 1)["lambda"], 60)
        self.assertEqual(m.update(3, 71, [2], 1)["lambda"], 0)
        with self.assertRaises(ValueError):
            m.log_hardware_event(50)

    def test_warmup_and_unclipped_score(self):
        m = ReliabilityMonitor(threshold=0.)
        self.assertFalse(m.update(30, 30, [1], 1)["alert"])
        self.assertTrue(m.update(31, 31, [1], 1)["alert"])
        for i in range(32, 63):
            row = m.update(i, i, [1], 1)
        self.assertGreater(row["r_metric"], 1)

    def test_invalid_input_is_not_observed(self):
        m = ReliabilityMonitor()
        for norms, loss in (([], 1), ([math.inf], 1), ([1], math.nan), ([-1], 0)):
            with self.assertRaises(ValueError):
                m.update(1, 1, norms, loss)
        self.assertEqual(m.update(1, 1, [0], 3)["delta_l"], 0)
        with self.assertRaises(ValueError):
            m.update(1, 2, [1], 4)


def example(values, injection=30, failure=50):
    return dict(run_id="one", injection=injection, failure=failure,
                config={"model_type": "test", "fault_injection": {"type": "test"},
                        "alert_thresholds": {"r_metric": .57}},
                samples=[{"step": i*10, "r_metric": v} for i, v in enumerate(values, 1)])


class EvaluationTests(unittest.TestCase):
    def test_crossing_must_be_new(self):
        row = evaluate(example([0, .7, .8, .9, .9]))
        self.assertEqual(row["outcome"], "FN")
        self.assertEqual(row["pre_fault_alerts"], 1)
        self.assertIsNone(row["lead_steps"])

    def test_warning_between_injection_and_crash(self):
        row = evaluate(example([.6, .57, .75, .8], failure=46))
        self.assertEqual(row["first_alert"], 10)
        self.assertEqual(row["warning_step"], 30)
        self.assertEqual(row["lead_steps"], 16)
        self.assertEqual(row["outcome"], "TP")

    def test_simultaneous_is_late(self):
        self.assertEqual(evaluate(example([0, 0, .8], failure=30))["outcome"], "FN")

    def test_confusion_matrix(self):
        rows = [evaluate(example([0, 0, x], failure=f)) for x in (.57, .71) for f in (None, 50)]
        totals = summarize(rows)
        for key in ("precision", "recall", "fpr", "f1"):
            self.assertEqual(totals[key], .5)
        self.assertIsNone(summarize(rows[:1])["recall"])
        self.assertIsNone(summarize(rows[:1])["mean_lead_steps"])

    def test_baselines(self):
        series = [{"step": i, "validation_loss": v} for i, v in enumerate([1, 2, 3, 4, 5])]
        self.assertEqual(alerts(series, "slope", 0, -1), [3])
        self.assertEqual(set(compare([example([1, 2, 3])])), {"r_metric"})
        with self.assertRaises(ValueError):
            evaluate(example([.6]), threshold=math.nan)

    def test_calibration(self):
        controls = [example([v], None, None) for v in (.2, .8, .6)]
        for c in controls:
            c["config"]["warmup_steps"] = 0
        self.assertEqual(control_threshold(controls, .5), .6)
        with self.assertRaises(ValueError):
            control_threshold([example([1])])

    def test_bad_files_fail_closed(self):
        valid = list(simulate(next(configurations(1, 2, 1))))
        with TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                load_runs(td)
            path = Path(td) / "broken.jsonl"
            for bad in ([], valid[:-1], valid[1:], [valid[0], valid[-1]],
                        valid[:2]+valid[1:], [valid[0], dict(valid[1], r_metric=math.nan)] + valid[2:],
                        [e for e in valid if e["event"] != "FAULT_INJECTED"]):
                path.write_text("\n".join(json.dumps(e) for e in bad), encoding="utf8")
                with self.assertRaises(ValueError):
                    parse_log(path)


class DataTests(unittest.TestCase):
    def test_two_independent_seeds_and_no_overwrite(self):
        with TemporaryDirectory() as temp:
            a, b = Path(temp)/"one", Path(temp)/"two"
            self.assertEqual(generate(a, probability=0), 18)
            self.assertEqual(generate(b, probability=0), 18)
            for file in a.glob("*.jsonl"):
                self.assertEqual(file.read_bytes(), (b/file.name).read_bytes())
                self.assertIsNone(parse_log(file)["injection"])
            with self.assertRaises(ValueError):
                generate(a)
            self.assertNotEqual(next(configurations(1, 0, 1)), next(configurations(1, 1, 1)))

    def test_matrix(self):
        matrix = list(configurations(40, 193, .7))
        self.assertEqual(len({r["experiment_id"] for r in matrix}), 720)
        self.assertEqual(len({r["scenario"] for r in matrix}), 6)
        self.assertEqual(len({r["model_type"] for r in matrix}), 3)

    def test_historical_replay(self):
        self.assertEqual(len(load_runs(ROOT / "JSONL")), 3)
        rows = archived_rows()
        self.assertEqual(len(rows), 8)
        self.assertEqual([r["lead_steps"] for r in rows if r["outcome"] == "TP"], [26])
        self.assertEqual([r["outcome"] for r in rows[:3]], ["FN", "FP", "FN"])

    def test_diagnostic_timing(self):
        from main_scripts.historical import validate
        counts = validate(ROOT / "data/archive/diagnostics")
        self.assertEqual(sum(counts.values()), 640)
        self.assertEqual(counts["R-Metric", "before"], 160)

    def test_telemetry(self):
        self.assertEqual(validate_archive(), 1221)
