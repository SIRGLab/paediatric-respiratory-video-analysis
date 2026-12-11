"""Recompute the manuscript RR threshold and subgroup tables from held-out predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def summarize(frame, group, label):
    reference = frame.respiratory_rate.to_numpy()
    predicted = frame.ridge_corrected.to_numpy()
    error = predicted - reference
    threshold = np.select([frame.age < 2, frame.age < 12], [60, 50], default=40)
    actual = reference >= threshold
    assigned = predicted >= threshold
    tp = int((actual & assigned).sum())
    tn = int((~actual & ~assigned).sum())
    fn = int((actual & ~assigned).sum())
    fp = int((~actual & assigned).sum())
    bias = error.mean()
    sd = error.std(ddof=1)
    return {
        "stratifier": group,
        "group": label,
        "n": len(frame),
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt((error**2).mean()),
        "bias": bias,
        "pearson_r": np.corrcoef(reference, predicted)[0, 1],
        "spearman_rho": spearmanr(reference, predicted).statistic,
        "loa_lower": bias - 1.96 * sd,
        "loa_upper": bias + 1.96 * sd,
        "reference_fast": tp + fn,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "misclassified": fp + fn,
        "within_2": int((abs(error) <= 2).sum()),
    }


def manuscript_tables(manifest, predictions):
    cohort = pd.read_csv(manifest, dtype={"child_id": str})
    scores = pd.read_csv(predictions, dtype={"child_id": str})
    scores = scores.loc[scores.cohort == "all"]
    if set(cohort.child_id) != set(scores.child_id):
        raise ValueError("Predictions and manifest must cover the same children")
    data = cohort.merge(
        scores[["child_id", "ridge_corrected"]], on="child_id", validate="one_to_one"
    )
    if (
        len(data) != 332
        or not np.isfinite(data[["ridge_corrected", "respiratory_rate"]]).all().all()
    ):
        raise ValueError("Expected a complete held-out prediction for each study child")
    if not (
        data.age.between(0, 59).all()
        and data.sex.isin([1, 2]).all()
        and data.facility_code.isin([1, 2, 3]).all()
    ):
        raise ValueError("Unexpected demographic or facility coding")
    rows = [summarize(data, "all", "all")]
    for code, label in [(1, "referral"), (2, "subdistrict"), (3, "community")]:
        rows.append(summarize(data[data.facility_code == code], "facility", label))
    for active, label in [
        (data.respiratory_rate < 40, "below_40"),
        (data.respiratory_rate.between(40, 60, inclusive="left"), "40_to_below_60"),
        (data.respiratory_rate >= 60, "60_or_more"),
    ]:
        rows.append(summarize(data[active], "reference_rr", label))
    for minimum, maximum in [(0, 1), (2, 11), (12, 59)]:
        rows.append(
            summarize(
                data[data.age.between(minimum, maximum)],
                "age_months",
                f"{minimum}_to_{maximum}",
            )
        )
    for code, label in [(2, "female"), (1, "male")]:
        rows.append(summarize(data[data.sex == code], "sex", label))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    manuscript_tables(args.manifest, args.predictions).to_csv(
        args.output_csv, index=False, float_format="%.8g"
    )
