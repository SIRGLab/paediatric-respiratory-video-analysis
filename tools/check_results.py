"""Check the aggregate tables supplied with the manuscript release."""
import csv
import json
import math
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
    recession = next(r for r in table("expert_vs_original_wob.csv") if r["endpoint"] == "Derived expert recession concern")
    a,b,c,d = [int(recession[k]) for k in ("tp","fp","fn","tn")]
    phi = (a*d-b*c)/math.sqrt((a+b)*(a+c)*(d+b)*(d+c))
    same(phi, float(recession["mcc_phi"]), 10)
    recorded = next(r for r in table("model_performance.csv") if r["model"] == "Temporal RR-guided" and r["metric"] == "roc_auc")
    same(float(recorded["estimate"]), published["recorded_outcome"]["auc"], 3)
    print(f"{n} children | RR MAE {rr['metrics']['mae']:.2f} breaths/min | fast-breathing sensitivity "
          f"{sensitivity:.1%}, specificity {specificity:.1%} | expert endpoint MCC {phi:.3f}")


if __name__ == "__main__":
    main()
