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
        for stage in ("rr","recorded-outcome"):
            output = StringIO()
            with patch.object(sys,"argv",["run_pipeline.py","--stage",stage,"--dry-run"]), redirect_stdout(output):
                run_pipeline.main()
            self.assertIn("build_manifests.py --cohort-only",output.getvalue())
            self.assertIn("validate_dataset.py --cohort-only",output.getvalue())

    def test_workflow_figure_renders_with_local_panels(self):
        with tempfile.TemporaryDirectory() as d, patch.object(plots,"FIGURES",Path(d)):
            for suffix in ("1","2","reference","mask","zones"):
                cv2.imwrite(str(Path(d)/f"figure1_study_frame_{suffix}.png"),np.ones((48,48,3),np.uint8)*160)
            plots.set_style()
            plots.make_pipeline_figure()
            for suffix in ("pdf","png","svg"):
                self.assertGreater((Path(d)/f"figure1_pipeline.{suffix}").stat().st_size,1000)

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
