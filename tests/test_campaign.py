"""Regression checks for age eligibility and the fixed ten-endpoint comparison."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from report_replication_campaign import METRICS, RUNS, TEMPORAL, ranking
from run_age_sensitivity import eligible_cohort


class CampaignTests(unittest.TestCase):
    def test_age_boundaries(self):
        source = pd.DataFrame({"age": ["0", "1", "1.9", "2", "59"], "child_id": list("abcde")})
        self.assertEqual(eligible_cohort(source).child_id.tolist(), ["d", "e"])
        for value in [None, float("inf"), -1, 60, "missing"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                eligible_cohort(source.assign(age=value))
        for value in [None, "a"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                eligible_cohort(source.assign(child_id=value))

    def test_ranking_uses_every_printed_endpoint(self):
        rows = []
        for index, run in enumerate(RUNS[:4]):
            for model in TEMPORAL.values():
                for metric in METRICS:
                    rows.append(dict(run=run, model=model, metric=metric,
                                     difference=index * (-1 if metric == "roc_auc" else 1)))
            rows.append(dict(run=run, model="Temporal RR-guided", metric="brier", difference=100))
        frame = pd.DataFrame(rows)
        ranked = ranking(frame)
        np.testing.assert_allclose(ranked.mean_absolute_difference, range(4))
        self.assertEqual(ranked.endpoints.tolist(), [10]*4)
        for invalid in (frame.iloc[1:], pd.concat([frame, frame.iloc[:1]])):
            with self.assertRaises(ValueError):
                ranking(invalid)

    def test_paired_sensitivity_results_align(self):
        paired = pd.read_csv(ROOT / "results/age_sensitivity_paired.csv")
        outcomes = pd.read_csv(ROOT / "results/age_sensitivity.csv").set_index(["analysis", "model", "metric"])
        for row in paired.itertuples():
            points = [outcomes.loc[(analysis, row.model, row.metric)] for analysis in ("eligible_refit", "eligible_evaluation")]
            self.assertEqual([x.n for x in points], [row.n, row.n])
            self.assertAlmostEqual(points[0].estimate - points[1].estimate, row.difference)
