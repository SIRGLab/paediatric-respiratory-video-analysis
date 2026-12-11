"""Check release input routes and the historical comparator training permutation."""

from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_splits
import run_pipeline


class PublicationTests(unittest.TestCase):
    def test_saved_order_is_a_permutation_for_each_training_partition(self):
        import json

        order = json.loads(make_splits.STUDY_ORDER.read_text())["order"]
        self.assertEqual(set(order), {f"{r}/{f}" for r in range(10) for f in range(5)})
        for positions in order.values():
            self.assertIn(len(positions), (265, 266))
            self.assertEqual(sorted(positions), list(range(len(positions))))

    def test_revised_routes(self):
        for name in ("primary", "revised", "age-sensitivity"):
            with self.subTest(name=name):
                self.assertEqual(run_pipeline.STAGES[name], ["revised/reproduce.py"])
        self.assertEqual(run_pipeline.STAGES["figures"], ["revised/build_figures.py"])

    def test_raw_commands_include_age_and_facility_comparators(self):
        result = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "scripts/run_pipeline.py"),
                "--stage",
                "primary",
                "--dry-run",
            ],
            text=True,
        )
        for script in (
            "run_age_sensitivity.py",
            "site_reference.py",
            "fit.py",
            "rr_intervals.py",
            "history_context.py",
        ):
            self.assertIn(script, result)

    def test_missing_aggregate_refit_fails(self):
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/check_results.py"), "--refit", work],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
