"""Check the revised tracker, WOB estimand and prediction-only uncertainty."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revised"))
from fit import wob_report
from track import features


class RevisedTests(unittest.TestCase):
    def test_tracker_recovers_known_regional_cadence(self):
        fs = 10.0
        t = np.arange(600) / fs
        vertical = np.sin(2 * np.pi * 45 / 60 * t)
        grid = np.zeros((len(t), 6, 8, 2))
        grid[..., 1] = vertical[:, None, None]
        regional = np.zeros((len(t), 6, 2))
        regional[..., 1] = vertical[:, None]
        summary = features(grid, regional, np.zeros((len(t), 2)), fs)
        estimates = [v for k, v in summary.items() if k.endswith("_track")]
        self.assertEqual(len(estimates), 12)
        np.testing.assert_allclose(estimates, 45, atol=1, rtol=0)

    def test_repeated_tied_scores_have_chance_auc_and_prevalence_precision(self):
        children = [str(i) for i in range(24)]
        outcomes = np.tile([0, 0, 0, 1], 6)
        cohort = pd.DataFrame(
            {
                "child_id": children,
                "wob_binary": outcomes,
                "facility_code": np.repeat([1, 2, 3], 8),
            }
        ).set_index("child_id")
        repeats = []
        for repeat in range(2):
            repeats.append(
                pd.DataFrame(
                    {
                        "protocol": "test",
                        "repeat": repeat,
                        "child_id": children,
                        "direct_video": 0.25,
                        "direct_calibrated": 0.25,
                        "predicted_wob": 1,
                        "paper_rr_guided": 0.25,
                        "history_only": 0,
                        "history_conditional": 0.25,
                    }
                )
            )
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            wob_report(pd.concat(repeats), cohort, out)
            auc = pd.read_csv(out / "wob_auc.csv")
            point = pd.read_csv(out / "wob_operating.csv").set_index("metric")
        np.testing.assert_allclose(auc[["auc", "low", "high"]], 0.5)
        np.testing.assert_allclose(auc.paired_difference, 0.0)
        np.testing.assert_allclose(
            point.loc["average_precision", ["estimate", "low", "high"]].astype(float),
            0.25,
        )
        self.assertEqual(point.loc["sensitivity", "estimate"], 1)
        self.assertEqual(point.loc["specificity", "estimate"], 0)
        self.assertTrue(np.isnan(point.loc["npv", "estimate"]))
