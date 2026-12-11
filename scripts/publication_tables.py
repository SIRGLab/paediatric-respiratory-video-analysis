"""Build the facility case-mix and age-specific threshold tables from local study outputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import analyze_imci_rr as imci


def facility_table(data):
    rows = []
    bands = [(0, 1), (2, 11), (12, 59)]
    def count(mask, denominator):
        return f"{mask.sum()} ({100 * mask.sum() / denominator:.1f})" if mask.any() else "0"
    for name, subset in [("overall", data)] + [
        (label, data[data.facility_code == n]) for n, label in
        enumerate(["ICMH_referral_hospital", "subdistrict_hospital", "community_clinics"], 1)
    ]:
        rr = subset.respiratory_rate
        fast = rr >= subset.age.map(imci.threshold)
        values = {"Children": str(len(subset))}
        for low, high in bands:
            values[f"Age {low}-{high} month{'s' if low else ''} n (%)"] = count(subset.age.between(low, high), len(subset))
        values["Male sex n (%)"] = count(subset.sex == 1, len(subset))
        values["Reference RR median (IQR)"] = f"{rr.median():.1f} ({rr.quantile(.25):.1f}-{rr.quantile(.75):.1f})"
        values["Age-specific fast breathing n (%)"] = count(fast, len(subset))
        for field, label in [("cough_history", "Cough history"), ("cough_observed", "Cough observed"),
                             ("diff_breath_history", "Difficult-breathing history"),
                             ("diff_breath_observed", "Recorded WOB")]:
            values[label + " n (%)"] = count(subset[field] == 1, len(subset))
        for low, high in bands:
            group = fast[subset.age.between(low, high)]
            values[f"Fast breathing age {low}-{high} month{'s' if low else ''} n/N (%)"] = (
                f"{group.sum()}/{len(group)} ({100 * group.mean():.1f})" if len(group) else np.nan
            )
        rows.append(pd.Series(values, name=name))
    return pd.concat(rows, axis=1).rename_axis("characteristic").reset_index()
def main():
    root = Path(__file__).resolve().parents[1]
    target = root / "outputs/manuscript/tables"
    target.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(root / "data/derived/cohort_manifest.csv")
    description = {
        "median_age_months": cohort.age.median(),
        "age_months_q1": cohort.age.quantile(.25),
        "age_months_q3": cohort.age.quantile(.75),
        "min_reference_rr": float(cohort.respiratory_rate.min()),
        "max_reference_rr": float(cohort.respiratory_rate.max()),
    }
    (target / "cohort_description.json").write_text(json.dumps(description, indent=2) + "\n")
    facility_table(cohort).to_csv(target / "cohort_case_mix_by_facility.csv", index=False, na_rep="NA")
    overall = json.loads((imci.OUT / "imci_summary.json").read_text())["overall"]
    groups = pd.read_csv(imci.OUT / "imci_classification_by_subgroup.csv")
    ages = groups.loc[groups.variable == "age_band"].set_index("level")
    rows = []
    for band, cutoff in [("0-1 months","60"),("2-11 months","50"),("12-59 months","40"),("All age bands","age-specific")]:
        g = overall if band == "All age bands" else ages.loc[band]
        rows.append(dict(age_band=band, threshold_breaths_per_min=cutoff,
                         n=g["n"],reference_fast=g["reference_fast_n"],tp=g["tp"],fn=g["fn"],tn=g["tn"],fp=g["fp"],
                         sensitivity_percent=round(100*g["sensitivity"],1),
                         specificity_percent=round(100*g["specificity"],1),
                         misclassified_percent=round(100*g["misclassification_rate"],1)))
    pd.DataFrame(rows).to_csv(target / "imci_rr_classification.csv", index=False)


if __name__ == "__main__":
    main()
