"""Compare held-out predictions on all children and after excluding ages 0–1 months."""
import numpy as np
import pandas as pd

import analyze_and_report as stats
import analyze_imci_rr as imci
import report_temporal
import run_optical_flow_baselines as optical
from run_age_sensitivity import OUT, ROOT, eligible_cohort


def load(path):
    return pd.read_csv(path, dtype={"child_id": str}, float_precision="round_trip")


def age_groups():
    cohort = load(ROOT / "data/derived/cohort_manifest.csv")
    eligible = eligible_cohort(cohort)
    refit = load(OUT / "derived/cohort_manifest.csv")
    cols = ["child_id", "wob_binary", "respiratory_rate", "facility_code", "age"]
    if not eligible[cols].reset_index(drop=True).equals(refit[cols].reset_index(drop=True)):
        raise ValueError("Restricted refit cohort differs from eligible participants")
    return cohort, eligible


def rr_rows(mode, frame, cohort):
    if frame.child_id.duplicated().any() or set(frame.child_id) != set(cohort.child_id):
        raise ValueError("RR estimates must cover every evaluation child exactly once")
    frame = frame.merge(cohort, on="child_id", validate="one_to_one")
    if (not np.array_equal(frame.held_out_facility, frame.facility_code)
            or not np.array_equal(frame.actual_rr, frame.respiratory_rate)):
        raise ValueError("Invalid facility-held-out RR predictions")
    cutoff = frame.age.map(imci.threshold)
    frame["reference_fast_breathing"] = frame.actual_rr >= cutoff
    frame["predicted_fast_breathing"] = frame.predicted_rr >= cutoff
    summary = stats.bootstrap_rr(frame)
    for metric in ("pearson_r", "spearman_r"):
        summary[metric] = {"estimate": optical.rr_metrics(frame.actual_rr, frame.predicted_rr)[metric]}
    rows = [dict(analysis=mode, model="RR forest", n=len(cohort), metric=k, **v) for k, v in summary.items()]
    bounds = imci.bootstrap_intervals(frame)
    for k, v in imci.metrics(frame).items():
        if k == "n":
            continue
        rows.append(dict(analysis=mode, model="IMCI", n=len(cohort), metric=k, estimate=v,
                         ci_low=bounds.get(k + "_ci_low"), ci_high=bounds.get(k + "_ci_high")))
    return rows


def report():
    from train_temporal_adapter import CONDITIONS

    cohort, eligible = age_groups()
    full = ROOT / "outputs"
    studies = [
        ("full", cohort, full / "optical_flow_baseline", full, ROOT / "data/derived"),
        ("eligible_evaluation", eligible, full / "optical_flow_baseline", full, ROOT / "data/derived"),
        ("eligible_refit", eligible, OUT, OUT, OUT / "derived"),
    ]
    rows = []
    for mode, evaluation, rr_dir, models, derived in studies:
        rr = load(rr_dir / "rr_predictions.csv")
        frame = load(models / "temporal_adapter/predictions.csv")
        splits = load(derived / "splits/wob_outer.csv")
        inner = load(derived / "splits/wob_inner.csv")
        expected_training = evaluation if mode == "eligible_refit" else cohort
        if set(inner.child_id) != set(expected_training.child_id) or set(splits.child_id) != set(expected_training.child_id):
            raise ValueError("Fold population differs from the designated training cohort")
        if mode == "eligible_evaluation":
            rr = rr[rr.child_id.isin(eligible.child_id)]
            frame = frame[frame.child_id.isin(eligible.child_id)]
        rows.extend(rr_rows(mode, rr, evaluation))
        test = splits[(splits.partition == "test") & splits.child_id.isin(evaluation.child_id)]
        for condition in CONDITIONS:
            pred = frame[frame.condition == condition]
            report_temporal.validate_predictions(pred, test, evaluation.set_index("child_id"))
            ci = stats.bootstrap_repeated_classification(pred)
            for metric, result in ci.items():
                rows.append(dict(analysis=mode, model=condition, n=len(evaluation), metric=metric, **result))
    pd.DataFrame(rows).to_csv(OUT / "age_sensitivity.csv", index=False, float_format="%.10g")
    counts = []
    for label, sub in [("all", cohort), ("0-1 months", cohort[~cohort.child_id.isin(eligible.child_id)]),
                       ("2-59 months", eligible)]:
        for site, group in [("all", sub), *((site, sub[sub.facility_code == site])
                                              for site in sorted(cohort.facility_code.unique()))]:
            counts.append(dict(age_group=label, facility=site, n=len(group), recorded_wob=int(group.wob_binary.sum()),
                               reference_fast=int((group.respiratory_rate >= group.age.map(imci.threshold)).sum())))
    pd.DataFrame(counts).to_csv(OUT / "age_sensitivity_counts.csv", index=False)


if __name__ == "__main__":
    report()
