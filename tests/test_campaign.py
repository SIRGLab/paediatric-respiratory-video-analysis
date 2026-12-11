"""Regression checks for comparator age eligibility and paired age comparisons."""
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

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

    def test_paired_sensitivity_results_align(self):
        paired = pd.read_csv(ROOT / "results/age_sensitivity_paired.csv")
        outcomes = pd.read_csv(ROOT / "results/age_sensitivity.csv").set_index(["analysis", "model", "metric"])
        for row in paired.itertuples():
            points = [outcomes.loc[(analysis, row.model, row.metric)] for analysis in ("eligible_refit", "eligible_evaluation")]
            self.assertEqual([x.n for x in points], [row.n, row.n])
            self.assertAlmostEqual(points[0].estimate - points[1].estimate, row.difference)
