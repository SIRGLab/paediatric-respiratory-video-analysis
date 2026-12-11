"""Write the seven manuscript tables as CSVs from the aggregate results."""

import argparse
import csv
from pathlib import Path


def load(source, name):
    with (source / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(rows, *fields):
    return {tuple(row[field] for field in fields): row for row in rows}


def interval(row, field="estimate"):
    return f"{float(row[field]):.3f} ({float(row['low']):.3f}–{float(row['high']):.3f})"


def signed(value):
    return f"{float(value):+.3f}".replace("-", "−")


def cohort_table(source):
    rows = load(source, "cohort_case_mix_by_facility")
    labels = [
        "Children",
        "Age 0–1 month",
        "Age 2–11 months",
        "Age 12–59 months",
        "Male sex",
        "Reference RR, breaths/min",
        "Age-specific tachypnoea",
        "Cough history",
        "Cough observed",
        "Difficult-breathing history",
        "'Recorded WOB'",
        "0–1 month (≥60 breaths/min)",
        "2–11 months (≥50 breaths/min)",
        "12–59 months (≥40 breaths/min)",
    ]
    if len(rows) != len(labels):
        raise ValueError("Unexpected number of cohort characteristics")
    table = [["Characteristic", "All", "ICMH", "Subdistrict", "Community"]]
    for label, row in zip(labels, rows):
        if label == labels[-3]:
            table.append(["Fast breathing within age band, n/N (%)", "", "", "", ""])
        values = []
        for column in (
            "overall",
            "ICMH_referral_hospital",
            "subdistrict_hospital",
            "community_clinics",
        ):
            value = row[column]
            if value == "NA":
                value = "—"
            elif row["characteristic"].startswith("Reference RR"):
                value = value.replace("-", "–")
            elif value.endswith(")") and "%" not in value:
                value = value[:-1] + "%)"
            values.append(value)
        table.append([label, *values])
    return table


def write_tables(source, output):
    output.mkdir(parents=True, exist_ok=True)
    rr = load(source, "rr_manuscript_tables")
    groups = keyed(rr, "stratifier", "group")
    rates = keyed(load(source, "rr_intervals"), "cohort", "method", "metric")
    auc = keyed(load(source, "wob_auc"), "protocol", "model", "comparison")
    operating = keyed(load(source, "wob_operating"), "protocol", "metric")
    calibration = keyed(load(source, "wob_calibration"), "protocol", "model")
    tables = {"1": cohort_table(source)}
    t = [
        [
            "Age band",
            "Threshold",
            "Reference fast",
            "TP/FN",
            "TN/FP",
            "Sensitivity",
            "Specificity",
            "Misclassified",
        ]
    ]
    for age, threshold, key in [
        ("0–1 month", "≥60", ("age_months", "0_to_1")),
        ("2–11 months", "≥50", ("age_months", "2_to_11")),
        ("12–59 months", "≥40", ("age_months", "12_to_59")),
        ("All children", "Age-specific", ("all", "all")),
    ]:
        r = groups[key]
        t.append(
            [
                age,
                threshold,
                f"{r['reference_fast']}/{r['n']}",
                f"{r['tp']}/{r['fn']}",
                f"{r['tn']}/{r['fp']}",
                f"{float(r['sensitivity']):.1%}",
                f"{float(r['specificity']):.1%}",
                f"{r['misclassified']}/{r['n']} ({int(r['misclassified']) / int(r['n']):.1%})",
            ]
        )
    tables["2"] = t
    t = [
        [
            "Evaluation",
            "Sensitivity",
            "Specificity",
            "Balanced accuracy",
            "ROC AUC",
            "Average precision",
        ]
    ]
    for protocol, name in [
        ("child", "Child-disjoint"),
        ("held_site", "Facility holdout"),
        ("age_2_59", "Ages 2–59 months, child-disjoint"),
    ]:
        t.append(
            [
                name,
                *[
                    interval(operating[protocol, k])
                    for k in ("sensitivity", "specificity", "balanced_accuracy")
                ],
                interval(auc[protocol, "direct_video", "pooled"], "auc"),
                interval(operating[protocol, "average_precision"]),
            ]
        )
    tables["3"] = t
    t = [
        [
            "Age group / method",
            "Children",
            "RR MAE",
            "Fast breathing sensitivity",
            "Fast breathing specificity",
            "WOB ROC AUC",
        ]
    ]
    for cohort, protocol, label in [
        ("all", "child", "0–59"),
        ("age_2to59", "age_2_59", "2–59"),
    ]:
        for model, name, wob in [
            ("ridge_corrected", "study models", "direct_video"),
            ("paper_forest", "reference models", "paper_rr_guided"),
        ]:
            m = rates[cohort, model, "mae"]
            t.append(
                [
                    label + " mo, " + name,
                    m["n"],
                    f"{float(m['estimate']):.2f}",
                    *[
                        f"{float(rates[cohort, model, k]['estimate']):.1%}"
                        for k in ("sensitivity", "specificity")
                    ],
                    f"{float(auc[protocol, wob, 'pooled']['auc']):.3f}",
                ]
            )
    tables["S1"] = t
    t = [
        ["Comparison with temporal reference", "AUC difference", "95% paired interval"]
    ]
    for prot, comparison, label in [
        ("child", "pooled", "Child-disjoint"),
        ("held_site", "pooled", "Held-out facilities, pooled"),
        (
            "held_site",
            "within_facility_pairs",
            "Within the same held-out facility group",
        ),
        ("age_2_59", "pooled", "Ages 2–59 months, child-disjoint"),
    ]:
        r = auc[prot, "direct_video", comparison]
        t.append(
            [
                label,
                signed(r["paired_difference"]),
                signed(r["diff_low"]) + " to " + signed(r["diff_high"]),
            ]
        )
    tables["S2"] = t
    t = [["Stratifier", "Group", "n", "MAE", "RMSE", "Bias"]]
    labels = {
        "referral": "ICMH referral hospital",
        "subdistrict": "Upazila/subdistrict hospital",
        "community": "Community clinics",
        "below_40": "<40 breaths/min",
        "40_to_below_60": "40–59 breaths/min",
        "60_or_more": "≥60 breaths/min",
        "0_to_1": "0–1 months",
        "2_to_11": "2–11 months",
        "12_to_59": "12–59 months",
        "female": "Female",
        "male": "Male",
    }
    factors = {
        "facility": "Facility",
        "reference_rr": "Reference RR",
        "age_months": "Age",
        "sex": "Sex",
    }
    previous = None
    for r in rr:
        group = r["stratifier"]
        if group == "all":
            continue
        t.append(
            [
                factors[group] if group != previous else "",
                labels[r["group"]],
                r["n"],
                *[
                    f"{float(r[k]):.2f}".replace("-", "−")
                    for k in ("mae", "rmse", "bias")
                ],
            ]
        )
        previous = group
    tables["S3"] = t
    t = [["Probability", "Brier score", "Ten-group ECE", "ROC AUC"]]
    for model, name in (
        ("direct_video", "Raw logistic"),
        ("direct_calibrated", "Platt recalibrated"),
    ):
        r = calibration["child", model]
        t.append(
            [
                name,
                f"{float(r['brier']):.4f}",
                f"{float(r['ece_10_equal_count']):.4f}",
                f"{float(auc['child', model, 'pooled']['auc']):.3f}",
            ]
        )
    tables["S4"] = t
    for suffix, rows in tables.items():
        with (output / ("table_" + suffix + ".csv")).open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            csv.writer(stream).writerows(rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregates", type=Path, default=root / "results/revised")
    parser.add_argument(
        "--output", type=Path, default=root / "outputs/revised/manuscript_tables"
    )
    args = parser.parse_args()
    write_tables(args.aggregates, args.output)
