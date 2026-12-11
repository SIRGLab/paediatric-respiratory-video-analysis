#!/usr/bin/env python3
"""Evaluate held-out RR predictions against age-specific WHO/IMCI thresholds.

The analysis uses only leave-one-facility-out predictions. Thresholds are
60 breaths/min for children aged 0--1 months, 50 for 2--11 months, and 40
for 12--59 months. Outputs contain aggregate counts and non-identifying
summary statistics only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "data" / "derived" / "cohort_manifest.csv"
PREDICTIONS = ROOT / "outputs" / "optical_flow_baseline" / "rr_predictions.csv"
OUT = ROOT / "outputs" / "imci_rr"
SEED = 20260829
BOOTSTRAPS = 2000


def age_band(age):
    if age < 2:
        return "0-1 months"
    if age < 12:
        return "2-11 months"
    return "12-59 months"


def threshold(age):
    if age < 2:
        return 60.0
    if age < 12:
        return 50.0
    return 40.0


def classification_counts(frame):
    actual = frame["reference_fast_breathing"].to_numpy(bool)
    predicted = frame["predicted_fast_breathing"].to_numpy(bool)
    tp = int(np.sum(actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))
    fp = int(np.sum(~actual & predicted))
    return tp, fn, tn, fp


def metrics(frame):
    tp, fn, tn, fp = classification_counts(frame)
    n = len(frame)
    return {
        "n": n,
        "reference_fast_n": tp + fn,
        "reference_not_fast_n": tn + fp,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "reference_fast_prevalence": (tp + fn) / n if n else np.nan,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "false_negative_rate": fn / (tp + fn) if tp + fn else np.nan,
        "false_positive_rate": fp / (tn + fp) if tn + fp else np.nan,
        "misclassification_rate": (fn + fp) / n if n else np.nan,
        "accuracy": (tp + tn) / n if n else np.nan,
    }


def bootstrap_intervals(frame):
    rng = np.random.default_rng(SEED)
    names = [
        "reference_fast_prevalence", "sensitivity", "specificity",
        "false_negative_rate", "false_positive_rate",
        "misclassification_rate", "accuracy",
    ]
    samples = {name: [] for name in names}
    if not len(frame):
        return {f"{name}_{bound}": np.nan for name in names for bound in ("ci_low", "ci_high")}
    for _ in range(BOOTSTRAPS):
        # Resample children rather than fixing the number in each class. This
        # gives a valid prevalence interval as well as class-conditional metric
        # intervals; undefined replicate metrics are ignored below.
        index = rng.choice(len(frame), len(frame), replace=True)
        result = metrics(frame.iloc[index])
        for name in names:
            samples[name].append(result[name])
    intervals = {}
    for name in names:
        intervals[f"{name}_ci_low"] = float(np.nanpercentile(samples[name], 2.5))
        intervals[f"{name}_ci_high"] = float(np.nanpercentile(samples[name], 97.5))
    return intervals


def grouped_classification(frame, variables):
    rows = []
    for variable in variables:
        for level, group in frame.groupby(variable, observed=True):
            rows.append({
                "variable": variable,
                "level": str(level),
                **metrics(group),
                **bootstrap_intervals(group),
            })
    return pd.DataFrame(rows)


def cohort_summary(frame):
    rows = []
    groupings = [
        ("overall", [("All", frame)]),
        ("age_band", frame.groupby("age_band", observed=True)),
        ("facility", frame.groupby("facility_label", observed=True)),
        ("age_band_by_facility", frame.groupby(["age_band", "facility_label"], observed=True)),
    ]
    for variable, groups in groupings:
        for level, group in groups:
            rr = group["actual_rr"]
            rows.append({
                "variable": variable,
                "level": " | ".join(level) if isinstance(level, tuple) else str(level),
                "n": len(group),
                "reference_rr_median": float(rr.median()),
                "reference_rr_q1": float(rr.quantile(0.25)),
                "reference_rr_q3": float(rr.quantile(0.75)),
                "reference_rr_min": float(rr.min()),
                "reference_rr_max": float(rr.max()),
                "reference_fast_n": int(group["reference_fast_breathing"].sum()),
                "reference_fast_prevalence": float(group["reference_fast_breathing"].mean()),
            })
    return pd.DataFrame(rows)


def main():
    cohort = pd.read_csv(COHORT, dtype={"child_id": str})
    predictions = pd.read_csv(PREDICTIONS, dtype={"child_id": str})
    if len(predictions) != 332 or predictions["child_id"].duplicated().any():
        raise ValueError("Expected one held-out RR prediction for each of 332 children")
    frame = predictions.merge(
        cohort[["child_id", "age", "facility_code"]],
        on="child_id", validate="one_to_one",
    )
    frame["age_band"] = frame["age"].map(age_band)
    frame["imci_threshold"] = frame["age"].map(threshold)
    frame["facility_label"] = frame["facility_code"].map({
        1: "ICMH", 2: "Upazila", 3: "Community",
    })
    frame["reference_fast_breathing"] = frame["actual_rr"] >= frame["imci_threshold"]
    frame["predicted_fast_breathing"] = frame["predicted_rr"] >= frame["imci_threshold"]
    frame["rr_error"] = frame["predicted_rr"] - frame["actual_rr"]
    frame["false_reassurance"] = frame["reference_fast_breathing"] & ~frame["predicted_fast_breathing"]

    OUT.mkdir(parents=True, exist_ok=True)
    overall = {**metrics(frame), **bootstrap_intervals(frame)}
    grouped = grouped_classification(frame, ["age_band", "facility_label"])
    summary = cohort_summary(frame)
    grouped.to_csv(OUT / "imci_classification_by_subgroup.csv", index=False)
    summary.to_csv(OUT / "reference_rr_case_mix.csv", index=False)
    frame[[
        "child_id", "age", "age_band", "facility_code", "facility_label",
        "actual_rr", "predicted_rr", "rr_error", "imci_threshold",
        "reference_fast_breathing", "predicted_fast_breathing", "false_reassurance",
    ]].to_csv(OUT / "heldout_imci_predictions.csv", index=False)
    with (OUT / "imci_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"threshold_definition": {
            "0-1 months": 60, "2-11 months": 50, "12-59 months": 40,
        }, "bootstrap_replicates": BOOTSTRAPS, "overall": overall}, handle, indent=2)
        handle.write("\n")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
