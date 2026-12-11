"""Generate the manuscript facility case-mix table from the cohort alone."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def facility_table(data):
    rows = []
    bands = [(0, 1), (2, 11), (12, 59)]

    def count(mask, denominator):
        return (
            f"{mask.sum()} ({100 * mask.sum() / denominator:.1f})"
            if mask.any()
            else "0"
        )

    for name, subset in [("overall", data)] + [
        (label, data[data.facility_code == n])
        for n, label in enumerate(
            ["ICMH_referral_hospital", "subdistrict_hospital", "community_clinics"], 1
        )
    ]:
        rr = subset.respiratory_rate
        fast = rr >= np.where(subset.age < 2, 60, np.where(subset.age < 12, 50, 40))
        values = {"Children": str(len(subset))}
        for low, high in bands:
            values[f"Age {low}-{high} month{'s' if low else ''} n (%)"] = count(
                subset.age.between(low, high), len(subset)
            )
        values["Male sex n (%)"] = count(subset.sex == 1, len(subset))
        values["Reference RR median (IQR)"] = (
            f"{rr.median():.1f} ({rr.quantile(0.25):.1f}-{rr.quantile(0.75):.1f})"
        )
        values["Age-specific fast breathing n (%)"] = count(fast, len(subset))
        for field, label in [
            ("cough_history", "Cough history"),
            ("cough_observed", "Cough observed"),
            ("diff_breath_history", "Difficult-breathing history"),
            ("diff_breath_observed", "Recorded WOB"),
        ]:
            values[label + " n (%)"] = count(subset[field] == 1, len(subset))
        for low, high in bands:
            group = fast[subset.age.between(low, high)]
            values[
                f"Fast breathing age {low}-{high} month{'s' if low else ''} n/N (%)"
            ] = (
                f"{group.sum()}/{len(group)} ({100 * group.mean():.1f})"
                if len(group)
                else np.nan
            )
        rows.append(pd.Series(values, name=name))
    return pd.concat(rows, axis=1).rename_axis("characteristic").reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    facility_table(pd.read_csv(args.manifest)).to_csv(
        args.output, index=False, na_rep="NA"
    )
