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
