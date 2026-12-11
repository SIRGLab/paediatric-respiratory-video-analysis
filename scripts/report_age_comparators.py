"""Evaluate fixed full-cohort WOB comparators on children aged 2–59 months."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from analyze_and_report import bootstrap_repeated_classification
from report_age_sensitivity import OUT, ROOT, age_groups, load
from report_temporal import validate_predictions

MODELS = {
    "Optical-flow random forest": ("optical_flow_baseline/wob_tuned_predictions.csv", None, None),
    "Frozen R3D-18 linear": ("frozen_r3d18_baseline/wob_predictions.csv", None, None),
    "Pooled fusion adapter": ("multitask_adapter/predictions.csv", "condition", "wob_only"),
    "Pooled RR-guided adapter": ("multitask_adapter/predictions.csv", "condition", "rr_guided"),
    "Frozen VideoMAE-base": ("frozen_videomae_baseline/wob_predictions.csv", None, None),
    "Sign-guided quality-aware MIL": ("sign_guided_mil/predictions.csv", None, None),
    "Foreground-normalised zones": ("torso_zone_ablations/predictions.csv", "feature_set", "torso_zones"),
    "Optical plus normalised zones": ("torso_zone_ablations/predictions.csv", "feature_set", "optical_plus_torso"),
    "Gap-free dense MIL": ("dense_whole_video_mil/predictions.csv", None, None),
}


def evaluate(model):
    cohort, eligible = age_groups()
    path, col, value = MODELS[model]
    frame = load(ROOT / "outputs" / path)
    if col:
        frame = frame[frame[col] == value]
    outer = load(ROOT / "data/derived/splits/wob_outer.csv")
    test = outer[outer.partition == "test"]
    validate_predictions(frame, test, cohort.set_index("child_id"))
    subset = frame[frame.child_id.isin(eligible.child_id)]
    results = bootstrap_repeated_classification(subset)
    return [dict(analysis="eligible_evaluation", model=model, n=len(eligible), metric=k, **v)
            for k, v in results.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for result in pool.map(evaluate, MODELS) for row in result]
    pd.DataFrame(rows).to_csv(OUT / "age_sensitivity_comparators.csv", index=False, float_format="%.10g")
