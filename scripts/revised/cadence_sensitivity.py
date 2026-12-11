"""Test the difficult-breathing classifier without explicit individual breathing cadence."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from motion import video_design, head
from paired import stats


def run(study, work, out):
    data = study / "data/derived"
    cohort = pd.read_csv(
        data / "cohort_manifest.csv",
        usecols=["child_id", "facility_code", "wob_binary"],
        dtype={"child_id": str},
    ).set_index("child_id", verify_integrity=True)
    target = cohort.wob_binary.to_numpy()
    features = video_design(study, work, cohort.index, cadence=None)
    if features.shape != (332, 166) or not np.isfinite(features).all():
        raise ValueError(
            "Expected 128 clip and 38 fixed-band motion features for each child"
        )

    folds = pd.read_csv(data / "splits/wob_outer.csv", dtype={"child_id": str})
    primary = pd.read_csv(work / "wob_predictions.csv", dtype={"child_id": str})
    primary = primary.loc[primary.protocol == "child"].set_index(
        ["repeat", "outer_fold", "child_id"], verify_integrity=True
    )
    primary_scores, fixed_scores = [], []
    for repeat, outer in folds.groupby("repeat"):
        if outer.outer_fold.nunique() != 5:
            raise ValueError("Expected five outer folds per repeat")
        full = np.full(len(cohort), np.nan)
        fixed = np.full(len(cohort), np.nan)
        for fold, group in outer.groupby("outer_fold"):
            if not group.child_id.is_unique or set(group.child_id) != set(cohort.index):
                raise ValueError("Each split must cover the cohort exactly once")
            train = cohort.index.get_indexer(
                group.loc[group.partition == "train", "child_id"]
            )
            test = cohort.index.get_indexer(
                group.loc[group.partition == "test", "child_id"]
            )
            if len(train) + len(test) != len(cohort) or np.isfinite(full[test]).any():
                raise ValueError("Unexpected partition or repeated test child")
            control = primary.loc[(repeat, fold)].loc[cohort.index[test]]
            if not np.array_equal(control.actual_wob, target[test]):
                raise ValueError(
                    "Outcome differs from the full model on paired children"
                )
            full[test] = control.direct_video
            fixed[test] = head(features, target, train).predict_proba(features[test])[
                :, 1
            ]
        primary_scores.append(full)
        fixed_scores.append(fixed)

    models = {
        "fixed_band": np.array(fixed_scores),
        "individual_cadence": np.array(primary_scores),
    }
    if any(
        m.shape != (10, len(cohort)) or not np.isfinite(m).all()
        for m in models.values()
    ):
        raise ValueError("Expected ten complete sets of paired test predictions")
    rows = stats(cohort, models, "child", 4000, reference="fixed_band")
    result = pd.DataFrame(r for r in rows if r["comparison"] == "pooled")
    result.insert(2, "reference", "fixed_band")
    result.insert(3, "children", len(cohort))
    result.insert(4, "repeats", len(primary_scores))
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "wob_cadence_sensitivity.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "work", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.study, args.work, args.out)
