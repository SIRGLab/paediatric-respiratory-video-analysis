"""Check aggregate values and, optionally, compare a full revised refit with the release."""

import argparse
import csv
from math import isclose
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results/revised"
KEYS = {
    "cohort_case_mix_by_facility": ("characteristic",),
    "history_context": ("protocol","population"),
    "rr_intervals": ("cohort", "method", "metric"),
    "rr_manuscript_tables": ("stratifier", "group"),
    "wob_auc": ("protocol", "model", "comparison"),
    "wob_cadence_sensitivity": ("protocol", "model", "comparison"),
    "wob_operating": ("protocol", "metric"),
    "wob_calibration": ("protocol", "model"),
}


def table(directory, name):
    with (directory / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(r[k] for k in KEYS[name]): r for r in rows}
    if not rows or len(rows) != len(keyed):
        raise ValueError(f"Duplicate or missing rows in {name}")
    return keyed


def compare_cell(left, right):
    try:
        return isclose(float(left), float(right), rel_tol=0, abs_tol=1e-6)
    except ValueError:
        return left == right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit", type=Path, help="Directory of fresh aggregate tables"
    )
    args = parser.parse_args()
    rr = table(RESULTS, "rr_intervals")
    wob = table(RESULTS, "wob_auc")
    sub = table(RESULTS, "rr_manuscript_tables")
    total = sub["all", "all"]
    if sum(int(total[k]) for k in ["tp", "tn", "fp", "fn"]) != 332:
        raise ValueError("Fast breathing classification counts do not match the cohort")
    for field in ("mae", "rmse", "bias", "sensitivity", "specificity"):
        if not compare_cell(
            total[field], rr["all", "ridge_corrected", field]["estimate"]
        ):
            raise ValueError("RR tables disagree for " + field)
    for protocol in ("child", "held_site", "age_2_59"):
        baseline = float(wob[protocol, "paper_rr_guided", "pooled"]["auc"])
        direct = wob[protocol, "direct_video", "pooled"]
        if (
            abs(float(direct["auc"]) - baseline - float(direct["paired_difference"]))
            > 2e-7
        ):
            raise ValueError(f"Paired AUC disagreement in {protocol}")
    cadence = table(RESULTS, "wob_cadence_sensitivity")
    full = cadence["child", "individual_cadence", "pooled"]
    fixed = cadence["child", "fixed_band", "pooled"]
    primary = wob["child", "direct_video", "pooled"]
    if any(
        not compare_cell(full[k], primary[k]) for k in ("auc", "low", "high", "pairs")
    ):
        raise ValueError("Cadence sensitivity uses a different primary WOB result")
    difference = float(full["auc"]) - float(fixed["auc"])
    if abs(difference - float(full["paired_difference"])) > 2e-7:
        raise ValueError("Paired AUC disagreement in cadence sensitivity")
    count = 0
    for name in KEYS:
        released = table(RESULTS, name)
        if args.refit:
            fresh = table(args.refit, name)
            if fresh.keys() != released.keys():
                raise ValueError(f"Unexpected keys in {name}")
            for key, record in released.items():
                observed = fresh[key]
                if record.keys() != observed.keys():
                    raise ValueError(f"Different columns in {name}")
                for field, value in record.items():
                    if not compare_cell(value, observed[field]):
                        raise ValueError(
                            f"{name}, {key}, {field}: expected {value}, found {observed[field]}"
                        )
        count += len(released)
    print(
        f"Checked {count} aggregate rows. RR MAE {float(total['mae']):.2f}, video-only WOB AUC {float(wob['child', 'direct_video', 'pooled']['auc']):.3f}."
    )


if __name__ == "__main__":
    main()
