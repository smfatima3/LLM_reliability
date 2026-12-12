"""Regression checks for the July 2025 ablation simulator release."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from main_scripts import cpu_rerun as cpu


class CpuRerunTests(unittest.TestCase):
    def test_downloads_and_outcomes(self):
        cpu.verify()
        with cpu.MERGED.open(encoding="utf8") as stream:
            records = [json.loads(line) for line in stream]
        self.assertEqual(len({row["run_id"] for row in records}), 720)
        self.assertEqual(sum(len(r["events"]) - 2 for r in records), 28800)
        totals = Counter((r["events"][0]["config"]["METRIC_MODE"], r["events"][-1]["event"])
                         for r in records)
        for mode in cpu.MODES:
            self.assertEqual(totals[mode, "EXPERIMENT_FAILURE"], 72)
            self.assertEqual(totals[mode, "EXPERIMENT_SUCCESS"], 108)

    def test_reject_missing_or_duplicate_run(self):
        names = [case[0] for case in cpu.matrix()]
        for paths in (names[:-1], names[:-1] + [names[0]]):
            with self.assertRaisesRegex(ValueError, "log files"):
                cpu.exports(paths, lambda _: b"")

    def test_reject_damaged_events(self):
        path, run, mode, model, scenario, _ = next(cpu.matrix())
        with zipfile.ZipFile(cpu.PACK) as z:
            raw = z.read(path)
        for index, key, value in [(1, "step", 200), (2, "r_metric", float("nan")),
                                  (-1, "event", "EXPERIMENT_FAILURE")]:
            events = [json.loads(line) for line in raw.splitlines()]
            events[index][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                cpu.check_events(events, run, mode, model, scenario)

    def test_never_overwrite_a_rerun(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileExistsError):
            cpu.rerun(Path(tmp))
