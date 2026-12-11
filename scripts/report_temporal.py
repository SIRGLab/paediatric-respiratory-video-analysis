"""Verify outer-test membership and bootstrap temporal-model metrics over children."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_and_report import bootstrap_repeated_classification


def validate_predictions(frame, test, cohort):
    keys = ["repeat","outer_fold","child_id"]
    if not pd.MultiIndex.from_frame(frame[keys]).sort_values().equals(pd.MultiIndex.from_frame(test[keys]).sort_values()):
        raise ValueError("Predictions do not match the saved outer test folds")
    expected = set(cohort.index)
    if (not cohort.index.is_unique or set(frame.repeat.unique()) != set(range(10))
            or frame.duplicated(["repeat","child_id"]).any()
            or any(set(group.child_id) != expected for _, group in frame.groupby("repeat"))):
        raise ValueError("Expected ten held-out predictions per child")
    if not np.array_equal(frame.actual_wob,cohort.loc[frame.child_id,"wob_binary"]):
        raise ValueError("Target differs from cohort manifest")
    if not frame.probability_wob.between(0,1).all() or not np.array_equal(frame.probability_wob >= frame.threshold,frame.predicted_wob):
        raise ValueError("Invalid held-out probability or threshold decision")


def main():
    root = Path(__file__).resolve().parents[1]
    derived = root/"data/derived"
    out = root/"outputs/temporal_adapter"
    cohort = pd.read_csv(derived/"cohort_manifest.csv",dtype={"child_id":str}).set_index("child_id")
    outer = pd.read_csv(derived/"splits/wob_outer.csv",dtype={"child_id":str})
    test = outer[outer.partition == "test"]
    frame = pd.read_csv(out/"predictions.csv",dtype={"child_id":str},float_precision="round_trip")
    summary = {}
    for condition in ["temporal_wob_only","temporal_rr_guided"]:
        f = frame[frame.condition == condition]
        validate_predictions(f,test,cohort)
        summary[condition] = bootstrap_repeated_classification(f)
    (out/"bootstrap_intervals.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["temporal_rr_guided"]["roc_auc"],indent=2))


if __name__ == "__main__":
    main()
