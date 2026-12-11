"""Check the aggregate tables supplied with the manuscript release."""
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def table(name):
    with (RESULTS/name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def same(actual, expected, precision):
    if round(actual, precision) != round(expected, precision):
        raise ValueError(f"Expected {expected}, obtained {actual}")


def main():
    published = json.loads((RESULTS/"manuscript_summary.json").read_text())
    rr = json.loads((RESULTS/"rr_reproduction.json").read_text())
    counts = table("imci_rr_classification.csv")
    for col in ["n","tp","tn","fp","fn"]:
        if sum(int(r[col]) for r in counts[:-1]) != int(counts[-1][col]):
            raise ValueError(f"Age bands do not sum to the overall {col}")
    total = counts[-1]
    tp, fn, tn, fp = [int(total[k]) for k in ("tp","fn","tn","fp")]
    sensitivity, specificity = tp/(tp+fn), tn/(tn+fp)
    same(sensitivity, published["imci"]["sensitivity"], 3)
    same(specificity, published["imci"]["specificity"], 3)
    same(rr["metrics"]["mae"], published["rr"]["mae"], 2)
    same(rr["metrics"]["bland_altman_bias"], published["rr"]["bias"], 2)
    facilities = [r for r in table("rr_subgroups.csv") if r["variable"] == "facility_label"]
    n = sum(int(r["n"]) for r in facilities)
    if n != tp+fn+tn+fp or n != published["cohort"]["children"]:
        raise ValueError("Facility and classification denominators differ")
    same(sum(int(r["n"])*float(r["mae"]) for r in facilities)/n, rr["metrics"]["mae"], 10)
    recorded = next(r for r in table("model_performance.csv") if r["model"] == "Temporal RR-guided" and r["metric"] == "roc_auc")
    same(float(recorded["estimate"]), published["recorded_outcome"]["auc"], 3)
    selected_auc = float(recorded["estimate"])
    extra_models = table("extended_video_models.csv")
    selected_row = next(r for r in extra_models if r["Model"] == "Selected temporal RR-guided")
    same(float(selected_row["ROC AUC"].split()[0]), selected_auc, 3)
    differences = {r["Comparator"]:float(r["Comparator minus selected model"].replace("−", "-"))
                   for r in table("paired_auc_differences.csv")}
    for row in extra_models:
        if row is not selected_row:
            actual = float(row["ROC AUC"].split()[0]) - selected_auc
            if abs(actual - differences[row["Model"]]) > 0.0011:
                raise ValueError(f"Paired difference disagrees with the rounded AUC for {row['Model']}")
    calibration = {r["Probability"]:r for r in table("calibration.csv")}
    same(float(calibration["Inner-fold Platt calibrated"]["ROC AUC"]), selected_auc, 3)
    print(f"{n} children | RR MAE {rr['metrics']['mae']:.2f} breaths/min | fast-breathing sensitivity "
          f"{sensitivity:.1%}, specificity {specificity:.1%} | recorded WOB AUC {float(recorded['estimate']):.3f}")


if __name__ == "__main__":
    main()
