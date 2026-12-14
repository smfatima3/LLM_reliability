"""Re-score the arithmetic notebook's CPU traces without torch or Jupyter."""
import csv
import json
import logging
from pathlib import Path
from statistics import median
import unittest
from zipfile import ZipFile

from rmetric import TrainingMonitor


class MathLabTests(unittest.TestCase):
    def test_replay_and_independent_stops(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "data/math-cpu/results-v0.1.0.zip"
        with ZipFile(path) as z, self.assertLogs("rmetric", level=logging.WARNING):
            config = json.loads(z.read("settings.json"))
            fault = config["intervention_step"]
            expected = {(s, a) for s in config["seeds"] for a in config["arms"]}
            self.assertEqual(len(expected), 15)
            self.assertEqual({n for n in z.namelist() if n.endswith(".jsonl")},
                             {f"{seed}_{arm}.jsonl" for seed, arm in expected})
            summaries = []
            for table in ("summary.csv", "loss_only.csv"):
                rows = list(csv.DictReader(z.read(table).decode().splitlines()))
                indexed = {(int(r["seed"]), r["arm"]): r for r in rows}
                self.assertEqual(len(rows), len(expected))
                self.assertEqual(set(indexed), expected)
                summaries.append(indexed)
            for seed in config["seeds"]:
                control = list(map(json.loads, z.read(f"{seed}_control.jsonl").splitlines()))
                limit = 2 * median(row["train_loss"] for row in control[fault-21:fault-1])
                for arm in config["arms"]:
                    trace = list(map(json.loads, z.read(f"{seed}_{arm}.jsonl").splitlines()))
                    self.assertEqual([r["step"] for r in trace], list(range(1, len(trace) + 1)))
                    streak = 0
                    alarms = [[], []]
                    monitors = [TrainingMonitor(config["threshold"], warmup=config["warmup"])
                                for _ in range(2)]
                    for r in trace:
                        t = r["step"]
                        if t < fault:
                            for key in ("lr", "train_loss", "validation_loss", "worker_norms"):
                                self.assertEqual(r[key], control[t-1][key])
                        streak = streak + 1 if t >= fault and r["train_loss"] > limit else 0
                        if streak >= config["patience"]:
                            self.assertEqual(t, len(trace))
                            self.assertEqual(r["stop_reason"], "loss_guard")
                        else:
                            self.assertIsNone(r["stop_reason"])
                        for i, monitor in enumerate(monitors):
                            observed = monitor.observe(t, r["validation_loss"],
                                                       worker_norms=None if i else r["worker_norms"])
                            score = r["loss_only_score" if i else "r_metric"]
                            self.assertAlmostEqual(observed["r_metric"], score, places=10)
                            self.assertEqual(observed["new_alert"], r["loss_only_alert" if i else "new_alert"])
                            if observed["new_alert"]:
                                alarms[i].append(t)
                    stop = len(trace) if trace[-1]["stop_reason"] else None
                    if not stop:
                        self.assertEqual(len(trace), config["steps"])
                    for table, steps in zip(summaries, alarms):
                        row = table[seed, arm]
                        eligible = [t for t in steps if stop and t < stop and (arm == "control" or t >= fault)]
                        warning = eligible[0] if eligible else None
                        self.assertEqual(row["stop"], str(stop or ""))
                        self.assertEqual(row["warning"], str(warning or ""))
                        self.assertEqual(row["lead"], str(stop - warning) if warning else "")
                        self.assertEqual(int(row["alerts"]), len(steps))
