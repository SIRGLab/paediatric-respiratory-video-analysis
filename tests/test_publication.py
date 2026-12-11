from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import build_lancet_paper_assets as plots
import run_pipeline
import make_splits
from report_temporal import validate_predictions


class PublicationTests(unittest.TestCase):
    def test_saved_order_is_a_permutation_for_each_training_partition(self):
        import json
        order = json.loads(make_splits.STUDY_ORDER.read_text())["order"]
        self.assertEqual(set(order), {f"{r}/{f}" for r in range(10) for f in range(5)})
        for positions in order.values():
            self.assertIn(len(positions), (265,266))
            self.assertEqual(sorted(positions),list(range(len(positions))))

    def test_public_dataset_routes_skip_the_expert_workbook(self):
        for stage in ("prepare","rr","recorded-outcome"):
            output = StringIO()
            with patch.object(sys,"argv",["run_pipeline.py","--stage",stage,"--dry-run"]), redirect_stdout(output):
                run_pipeline.main()
            self.assertIn("build_manifests.py --cohort-only",output.getvalue())
            self.assertIn("validate_dataset.py --cohort-only",output.getvalue())

    def test_primary_only_passes_checkpoint_option_to_the_two_primary_fitters(self):
        output = StringIO()
        with patch.object(sys, "argv", ["run_pipeline.py", "--stage", "primary", "--dry-run",
                                       "--save-checkpoints"]), redirect_stdout(output):
            run_pipeline.main()
        self.assertEqual([line for line in output.getvalue().splitlines() if "--save-checkpoints" in line], [
            "Running python scripts/run_optical_flow_baselines.py --save-checkpoints",
            "Running python scripts/train_temporal_adapter.py --save-checkpoints",
        ])

    def test_word_figure_route_uses_the_embedded_workflow(self):
        output = StringIO()
        with patch.object(sys, "argv", ["run_pipeline.py", "--stage", "figures",
                                      "--paper-docx", "paper.docx", "--dry-run"]), redirect_stdout(output):
            run_pipeline.main()
        self.assertNotIn("build_figure1_clinical_frames", output.getvalue())
        self.assertIn("build_lancet_paper_assets.py --paper-docx", output.getvalue())

    def test_odt_uses_image_at_figure_one_caption(self):
        from zipfile import ZipFile
        from manuscript_workflow import workflow_image
        xml = """<office:document-content
          xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
          xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
          xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
          xmlns:xlink="http://www.w3.org/1999/xlink">
          <office:body><office:text><text:p><draw:image xlink:href="media/workflow.png"/></text:p>
          <text:p>Figure 1: Workflow</text:p></office:text></office:body></office:document-content>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.odt"
            with ZipFile(path, "w") as archive:
                archive.writestr("content.xml", xml)
                archive.writestr("media/workflow.png", b"synthetic image")
            self.assertEqual(workflow_image(path), b"synthetic image")

    def test_public_comparators_do_not_require_annotations(self):
        stage = run_pipeline.STAGES["extended-public"]
        self.assertIn("analyze_extended_video_models.py", stage)
        self.assertIn("analyze_dense_whole_video.py", stage)
        self.assertNotIn("build_manifests.py", stage)
        self.assertNotIn("train_sign_guided_mil.py", stage)

    def test_cases_accept_recovered_local_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "private").mkdir()
            (root / "private/figure_cases.json").write_text("{}")
            (root / "scripts").mkdir()
            (root / "scripts/build_case_interpretability_figures.py").touch()
            output = StringIO()
            with patch.object(run_pipeline, "ROOT", root), patch.object(
                sys, "argv", ["run_pipeline.py", "--stage", "cases", "--dry-run"]
            ), redirect_stdout(output):
                run_pipeline.main()
            self.assertNotIn("match_case_panels.py", output.getvalue())
            self.assertIn("build_case_interpretability_figures.py", output.getvalue())

    def test_refit_check_fails_for_missing_outputs(self):
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            checked = subprocess.run(
                [sys.executable, str(ROOT / "tools/verify_refit.py"), "--outputs", directory],
                capture_output=True, text=True)
        self.assertEqual(checked.returncode, 1)
        self.assertIn("rr incomplete", checked.stderr)
        self.assertIn("extended incomplete", checked.stderr)

    def test_public_figure_marks_the_table_s1_input(self):
        output = StringIO()
        with patch.object(sys, "argv", ["run_pipeline.py", "--stage", "figures-public",
                                       "--manuscript", "paper.odt", "--dry-run"]), redirect_stdout(output):
            run_pipeline.main()
        self.assertNotIn("build_figure1_clinical_frames", output.getvalue())
        self.assertIn("--use-published-sign-auc", output.getvalue())

    def test_attachment_selects_the_compiled_workbook(self):
        from zipfile import ZipFile
        from build_manifests import annotation_workbook
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "study.zip"
            with ZipFile(path, "w") as z:
                z.writestr("other workbook.xlsx", b"earlier")
                z.writestr("subdir/Compiled compared video labels prior JD and Kian.xlsx", b"compiled")
            self.assertEqual(annotation_workbook(path).read(), b"compiled")

    def test_agreement_metrics_use_recorded_wob_as_reference(self):
        from recession_agreement import estimates
        actual = np.array([1, 1, 1, 0, 0], dtype=bool)
        concern = np.array([1, 0, 0, 1, 0], dtype=bool)
        result = estimates(actual, concern)
        self.assertAlmostEqual(result["sensitivity"], 1/3)
        self.assertAlmostEqual(result["specificity"], 1/2)
        self.assertAlmostEqual(result["mcc"], -1/6)

    def test_workflow_figure_renders_with_local_panels(self):
        with tempfile.TemporaryDirectory() as d, patch.object(plots,"FIGURES",Path(d)):
            for suffix in ("1","2","reference","mask","zones"):
                cv2.imwrite(str(Path(d)/f"figure1_study_frame_{suffix}.png"),np.ones((48,48,3),np.uint8)*160)
            plots.set_style()
            plots.make_pipeline_figure()
            for suffix in ("pdf","png","svg"):
                self.assertGreater((Path(d)/f"figure1_pipeline.{suffix}").stat().st_size,1000)

    def test_case_comparison_report_keeps_refit_values_local(self):
        import csv
        import json
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "manuscript").mkdir()
            labels = ["True positive", "False negative", "False positive", "True negative"]
            cases = [{"case": letter, "refit": label, "mean_calibrated_probability": .7,
                      "positive_votes": 2} for letter, label in zip("ABCD", labels)]
            (output / "manuscript/case_decision_check.json").write_text(json.dumps(cases))
            report = output / "comparison.csv"
            command = [sys.executable, str(ROOT / "tools/verify_refit.py"), "--section", "cases",
                       "--outputs", str(output), "--report", str(report)]
            caption = output / "caption.txt"
            caption.write_text("For C, the mean calibrated probability was 0.650. For D, the probability was 0.410.")
            command.extend(["--case-caption", str(caption)])
            result = subprocess.run(command, capture_output=True)
            self.assertEqual(result.returncode, 1)
            with report.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual(sum(row["status"] == "match" for row in rows), 4)
            self.assertTrue(all(row["run"] == row["paper"] == "" for row in rows))
            (output / "manuscript/case_decision_check.json").unlink()
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 1)
            with report.open() as stream:
                self.assertEqual(next(csv.DictReader(stream))["status"], "incomplete")

    def test_wrong_outer_fold_is_rejected(self):
        ids = [str(i) for i in range(332)]
        cohort = pd.DataFrame({"wob_binary":[i%2 for i in range(332)]}, index=ids)
        test = pd.DataFrame([(r,i%5,child) for r in range(10) for i,child in enumerate(ids)],
                            columns=["repeat","outer_fold","child_id"])
        predictions = test.assign(actual_wob=cohort.loc[test.child_id].wob_binary.to_numpy(),
                                  probability_wob=0.6,threshold=0.5,predicted_wob=1)
        validate_predictions(predictions,test,cohort)
        predictions.loc[0,"outer_fold"] = 4
        with self.assertRaisesRegex(ValueError,"outer test folds"):
            validate_predictions(predictions,test,cohort)
