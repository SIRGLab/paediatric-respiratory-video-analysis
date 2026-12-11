"""Refit the two primary endpoints after excluding children under two months."""
import argparse
import csv
from pathlib import Path

import pandas as pd

import make_splits
import run_optical_flow_baselines as optical

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/age_sensitivity"


def eligible_cohort(cohort):
    age = pd.to_numeric(cohort.age, errors="raise")
    if (not age.between(0, 59).all() or cohort.child_id.isna().any()
            or cohort.child_id.duplicated().any()):
        raise ValueError("Expected one cohort row per child and ages in [0, 59] months")
    return cohort.loc[age >= 2].copy()


def fit():
    import train_temporal_adapter as temporal

    cohort = pd.read_csv(make_splits.MANIFEST, dtype=str)
    eligible = eligible_cohort(cohort)
    derived = OUT / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    eligible.to_csv(derived / "cohort_manifest.csv", index=False)
    data, columns = optical.load()
    retained = data.loc[data.child_id.isin(eligible.child_id)]
    if len(retained) != len(eligible) or set(retained.child_id) != set(eligible.child_id):
        raise ValueError("Eligible children and optical features differ")
    # Preserve full numerical precision and column order by copying original CSV records.
    with (temporal.DERIVED / "optical_flow_features.csv").open() as source, (
        derived / "optical_flow_features.csv"
    ).open("w", newline="") as dest:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(dest, reader.fieldnames)
        writer.writeheader()
        ids = set(eligible.child_id)
        writer.writerows(row for row in reader if row["child_id"] in ids)
    make_splits.generate(eligible.to_dict("records"), derived / "splits")
    optical.run_rr(retained, columns, out=OUT)
    temporal.run(derived, temporal.CACHE, OUT / "temporal_adapter", len(eligible), temporal.CONDITIONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.fit_only and args.report_only:
        parser.error("Choose one phase or run both by default")
    if not args.report_only:
        fit()
    if not args.fit_only:
        from report_age_sensitivity import report
        report()
