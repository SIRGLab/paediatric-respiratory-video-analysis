"""Data-free checks for the study's analysis code."""
import ast
import contextlib
import csv
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_and_report as reporting
import analyze_imci_rr as imci
import extract_optical_flow_features as optical
import make_splits
import run_pipeline


class CoreTests(unittest.TestCase):
    def test_sources_parse(self):
        for path in (ROOT / "scripts").glob("*.py"):
            with self.subTest(script=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 8))

    def test_runner_targets_exist(self):
        for stage, scripts in run_pipeline.STAGES.items():
            for name in scripts:
                self.assertTrue((ROOT / "scripts" / name).is_file(), (stage, name))

    def test_imci_boundaries(self):
        for age, cutoff in [(0, 60), (1.99, 60), (2, 50), (11.99, 50), (12, 40), (59, 40)]:
            self.assertEqual(imci.threshold(age), cutoff)

    def test_classification_counts(self):
        frame = pd.DataFrame({
            "reference_fast_breathing": [True, True, False, False],
            "predicted_fast_breathing": [True, False, True, False],
        })
        result = imci.metrics(frame)
        self.assertEqual(imci.classification_counts(frame), (1, 1, 1, 1))
        self.assertEqual(result["sensitivity"], 0.5)
        self.assertEqual(result["specificity"], 0.5)
        self.assertEqual(result["misclassification_rate"], 0.5)

    def test_empty_class_is_not_reported_as_perfect(self):
        frame = pd.DataFrame({"reference_fast_breathing": [False], "predicted_fast_breathing": [False]})
        self.assertTrue(np.isnan(imci.metrics(frame)["sensitivity"]))

    def test_known_periodic_signal(self):
        times = np.arange(750) / 12.5
        values = np.sin(2 * np.pi * 0.8 * times)
        result = optical.respiratory_spectrum(values, 12.5, "synthetic")
        self.assertAlmostEqual(result["synthetic_peak_bpm"], 48, delta=2)

    def test_short_signal_is_not_given_a_rate(self):
        result = optical.respiratory_spectrum([1, 2, 3], 12.5, "synthetic")
        self.assertTrue(np.isnan(result["synthetic_peak_bpm"]))

    def test_primary_estimator_averages_repeat_metrics(self):
        labels = np.array([0, 0, 1, 1])
        probabilities = [[0.1, 0.2, 0.7, 0.9], [0.8, 0.7, 0.3, 0.1]]
        frames, expected = [], []
        for repeat, values in enumerate(probabilities):
            p = np.asarray(values)
            frames.append(pd.DataFrame({
                "child_id": ["synthetic-a", "synthetic-b", "synthetic-c", "synthetic-d"],
                "repeat": repeat, "actual_wob": labels,
                "probability_wob": p, "predicted_wob": (p >= 0.5).astype(int),
            }))
            expected.append(reporting.classification_metrics(labels, p, p >= 0.5))
        result = reporting.bootstrap_repeated_classification(pd.concat(frames), n=10)
        for metric in expected[0]:
            self.assertAlmostEqual(result[metric]["estimate"], np.mean([x[metric] for x in expected]))

    def test_split_separation_and_repeatability(self):
        with tempfile.TemporaryDirectory(prefix="breathing-test-") as directory:
            folder = Path(directory)
            manifest = folder / "synthetic_manifest.csv"
            rows = [{
                "child_id": "synthetic-{:04d}".format(i),
                "wob_binary": int(i < 67), "facility_code": (i % 3) + 1,
            } for i in range(332)]
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            first = folder / "first"
            second = folder / "second"
            for output in (first, second):
                with patch.object(make_splits, "MANIFEST", manifest), patch.object(make_splits, "OUT", output):
                    with contextlib.redirect_stdout(io.StringIO()):
                        make_splits.main()
            for path in first.glob("*"):
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
            outer = pd.read_csv(first / "wob_outer.csv")
            inner = pd.read_csv(first / "wob_inner.csv")
            for (repeat, fold), group in outer.groupby(["repeat", "outer_fold"]):
                test = set(group.loc[group.partition == "test", "child_id"])
                train = set(group.loc[group.partition == "train", "child_id"])
                self.assertFalse(test & train)
                self.assertEqual(len(test | train), 332)
                nested = inner[(inner.repeat == repeat) & (inner.outer_fold == fold)]
                for _, split in nested.groupby("inner_fold"):
                    fit = set(split.loc[split.partition == "fit", "child_id"])
                    validation = set(split.loc[split.partition == "validation", "child_id"])
                    self.assertFalse(fit & validation)
                    self.assertFalse(test & (fit | validation))
                    self.assertEqual(fit | validation, train)
            rr = pd.read_csv(first / "rr_leave_one_facility_out.csv")
            self.assertEqual(len(rr[rr.partition == "test"]), 332)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_temporal_model_shapes(self):
        import torch
        from train_temporal_adapter import PHYSIOLOGY_FEATURES, TemporalAdapter
        self.assertEqual(len(PHYSIOLOGY_FEATURES), 34)
        model = TemporalAdapter(34).eval()
        with torch.inference_mode():
            logits, rate = model(torch.zeros(2, 12, 512), torch.zeros(2, 34))
        self.assertEqual(tuple(logits.shape), (2,))
        self.assertEqual(tuple(rate.shape), (2,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(rate).all())


if __name__ == "__main__":
    unittest.main()
