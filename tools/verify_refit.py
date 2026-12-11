"""Compare generated analysis outputs with the printed manuscript at its reporting precision."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results"

# Manuscript row labels mapped to the names used by the training scripts.
MODEL = {
    "Optical-flow random forest": "Optical flow RF",
    "Frozen R3D-18 linear": "Frozen R3D linear",
    "Temporal classifier-only": "Temporal fusion",
    "Pooled RR-guided adapter": "Pooled RR-guided",
    "Selected temporal RR-guided": "Locked temporal RR-guided",
    "Foreground-normalised zones": "Anatomy-normalized zones",
    "Optical plus normalised zones": "Optical plus anatomy-normalized zones",
}
METRICS = {"Sensitivity": "sensitivity", "Specificity": "specificity",
           "Balanced accuracy": "balanced_accuracy", "ROC AUC": "roc_auc", "PR AUC": "pr_auc"}


def keyed(path, *columns):
    with path.open(encoding="utf-8", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            key = tuple(row[col] for col in columns)
            if key in result:
                raise ValueError(f"Duplicate {key} in {path.name}")
            result[key] = row
    return result


class Comparison:
    def __init__(self, outputs):
        self.outputs = outputs
        self.tables = outputs / "paper/tables"
        self.manuscript = outputs / "manuscript/tables"
        self.errors = []
        self.checked = 0

    def value(self, label, actual, expected, digits):
        self.checked += 1
        if round(float(actual), digits) != round(float(expected), digits):
            self.errors.append(f"{label}: paper {expected}, run {float(actual):.{digits}f}")

    def rr(self):
        for file, key in [("cohort_case_mix_by_facility.csv", "characteristic"),
                          ("imci_rr_classification.csv", "age_band")]:
            expected = keyed(REFERENCE / file, key)
            actual = keyed(self.manuscript / file, key)
            if expected.keys() != actual.keys():
                raise ValueError(f"Rows differ in {file}")
            for k, row in expected.items():
                for col, value in row.items():
                    self.checked += 1
                    if actual[k][col] != value:
                        self.errors.append(f"{file} {k} {col}: paper {value}, run {actual[k][col]}")

        file = "rr_subgroups.csv"
        actual = keyed(self.tables / file, "variable", "level")
        for key, row in keyed(REFERENCE / file, "variable", "level").items():
            for metric in ("n", "mae", "rmse", "bias"):
                self.value(f"S3 {key} {metric}", actual[key][metric], row[metric], 0 if metric == "n" else 2)
        metrics = self.outputs / "optical_flow_baseline"
        if (metrics / "rr_metrics.json").is_file():
            rr = json.loads((metrics / "rr_metrics.json").read_text())
            fitted = rr["metrics"]["lofo_random_forest"]["overall"]
            intervals = rr["intervals"]
        else:
            fitted = json.loads((metrics / "metrics.json").read_text())["rr"]["lofo_random_forest"]["overall"]
            intervals = json.loads((self.outputs / "paper/statistical_summary.json").read_text())["rr"]
        ref = json.loads((REFERENCE / "rr_reproduction.json").read_text())
        for metric, value in ref["metrics"].items():
            digits = 3 if metric in ("pearson_r", "spearman_r") else 2
            self.value(metric, fitted[metric], value, digits)
        for metric in ("mae", "bias"):
            for bound in ("ci_low", "ci_high"):
                self.value(f"{metric} {bound}", intervals[metric][bound],
                           ref["intervals"][metric][bound], 2)
        imci = json.loads((self.outputs / "imci_rr/imci_summary.json").read_text())["overall"]
        for metric, low, high in [("sensitivity", 61.4, 80.8), ("specificity", 90.3, 96.4),
                                  ("misclassification_rate", 8.7, 15.7)]:
            for bound, target in [("ci_low", low), ("ci_high", high)]:
                self.value(f"IMCI {metric} {bound}", 100 * imci[f"{metric}_{bound}"], target, 1)

    def auxiliary_rr(self):
        metrics = json.loads((self.outputs / "temporal_adapter/metrics.json").read_text())
        for condition, expected in [("temporal_wob_only", 11.25), ("temporal_rr_guided", 9.72)]:
            self.value(f"{condition} auxiliary RR MAE", metrics[condition]["auxiliary_rr_mae"]["mean"], expected, 2)

    def recorded_outcome(self):
        run = json.loads((self.outputs / "temporal_adapter/bootstrap_intervals.json").read_text())
        labels = {"Temporal classifier-only": "temporal_wob_only", "Temporal RR-guided": "temporal_rr_guided"}
        for (name, metric), row in keyed(REFERENCE / "model_performance.csv", "model", "metric").items():
            if name in labels:
                for bound in ("estimate", "ci_low", "ci_high"):
                    self.value(f"Table 3 {name} {metric} {bound}", run[labels[name]][metric][bound], row[bound], 3)

        for bound, target in [("estimate", .155), ("ci_low", .151), ("ci_high", .159)]:
            self.value(f"Selected Brier {bound}", run["temporal_rr_guided"]["brier"][bound], target, 3)
        self.auxiliary_rr()

    def primary(self):
        actual = keyed(self.tables / "model_comparison.csv", "model")
        for (name, metric), row in keyed(REFERENCE / "model_performance.csv", "model", "metric").items():
            model = actual[MODEL.get(name, name),]
            low, high = model[metric + "_ci"].split("–")
            for key, val in [("estimate", model[metric]), ("ci_low", low), ("ci_high", high)]:
                self.value(f"Table 3 {name} {metric} {key}", val, row[key], 3)
        selected = actual["Temporal RR-guided",]
        low, high = selected["brier_ci"].split("–")
        for name, value, target in [("estimate", selected["brier"], .155), ("low", low, .151), ("high", high, .159)]:
            self.value(f"Selected Brier {name}", value, target, 3)
        self.auxiliary_rr()
        fitted = keyed(self.tables / "calibration_ablation.csv", "calibration")
        for (label,), row in keyed(REFERENCE / "calibration.csv", "Probability").items():
            run = fitted[label.replace(" calibrated", ""),]
            for field, column in [("Brier score", "brier_mean"), ("Ten-quantile ECE", "ece_mean"),
                                  ("ROC AUC", "roc_auc_mean")]:
                self.value(f"S4 {label} {field}", run[column], row[field], 3)
        risks = keyed(self.tables / "risk_coverage.csv", "method", "coverage")
        for method, coverage, col, target, digits in [
            ("model_confidence", "1.0", "balanced_error", .335, 3),
            ("model_confidence", "0.3", "balanced_error", .274, 3),
            ("model_confidence", "0.3", "positive_retained", 21, 0),
            ("model_confidence", "0.3", "negative_retained", 79, 0),
            ("quality_proxy", "0.3", "balanced_error", .272, 3),
        ]:
            self.value(f"{method} {coverage} {col}", risks[method, coverage][col], target, digits)

    def extended(self, public_only=False):
        extended = keyed(self.tables / "extended_video_results.csv", "model")
        dense = json.loads((self.outputs / "dense_whole_video_mil/metrics.json").read_text())["full_cohort"]
        for (name,), row in keyed(REFERENCE / "extended_video_models.csv", "Model").items():
            if public_only and name == "Sign-guided quality-aware MIL":
                continue
            for label, metric in METRICS.items():
                values = re.findall(r"\d+\.\d+", row[label])
                if name == "Gap-free dense MIL":
                    self.value(f"S1 {name} {metric}", dense[metric]["mean"], values[0], 3)
                else:
                    model = extended[MODEL.get(name, name),]
                    for suffix, expected in zip(("estimate", "ci_low", "ci_high"), values):
                        self.value(f"S1 {name} {metric} {suffix}", model[f"{metric}_{suffix}"], expected, 3)
        primary = keyed(self.tables / "paired_auc_differences.csv", "comparator")
        additional = keyed(self.tables / "extended_video_paired_auc.csv", "model")
        comparison = json.loads((self.outputs / "dense_whole_video_mil/comparison.json").read_text())
        for (name,), row in keyed(REFERENCE / "paired_auc_differences.csv", "Comparator").items():
            if public_only and name == "Sign-guided quality-aware MIL":
                continue
            key = (MODEL.get(name, name),)
            if key in primary:
                run = primary[key]
                values = [-float(run[x]) for x in ("auc_difference", "ci_high", "ci_low")]
            elif name == "Gap-free dense MIL":
                run = comparison["paired_2000_child_bootstrap"]["versus_locked_temporal_rr_guided"]["roc_auc"]
                values = [run[x] for x in ("difference", "ci_low", "ci_high")]
            else:
                run = additional[key]
                values = [run[x] for x in ("auc_difference", "ci_low", "ci_high")]
            expected = [row["Comparator minus selected model"], *row["95% CI"].split(" to ")]
            for label, target, value in zip(("estimate", "ci_low", "ci_high"), expected, values):
                self.value(f"S2 {name} {label}", value, target.replace("−", "-"), len(target.split(".")[1]))
        for key, expected in [("dense_rescued_locked_errors", 38), ("dense_lost_locked_correct_cases", 50)]:
            self.value(key, comparison["majority_vote_diagnostic"][key], expected, 0)
        dense_predictions = self.outputs / "dense_whole_video_mil/predictions.csv"
        repeats = keyed(dense_predictions, "repeat", "child_id")
        windows = [int(row["dense_windows"]) for (repeat, child), row in repeats.items() if repeat == "0"]
        if len(windows) != 332 or len(repeats) != 3320:
            raise ValueError("Expected full dense predictions for ten repeats")
        for key, value, expected in [("window count", sum(windows), 41816),
                                     ("minimum windows", min(windows), 125),
                                     ("maximum windows", max(windows), 127)]:
            self.value(key, value, expected, 0)
        mae = keyed(self.tables / "extended_rr_results.csv", "model")["Frozen VideoMAE-base",]["mae"]
        self.value("VideoMAE RR MAE", mae, 10.66, 2)
        history = keyed(self.tables / "context_fusion_results.csv", "condition")["history_rule",]
        self.value("History sensitivity", history["sensitivity"], 1., 3)
        self.value("History balanced accuracy", history["balanced_accuracy"], .830, 3)
        delta = keyed(self.tables / "context_fusion_paired_differences.csv", "comparison")
        run = delta["video_clinical_context minus clinical_context",]
        for key, target in [("delta_roc_auc", .004), ("delta_roc_auc_ci_low", -.030), ("delta_roc_auc_ci_high", .036)]:
            self.value(key, run[key], target, 3)

    def extended_public(self):
        self.extended(public_only=True)

    def cases(self):
        rows = json.loads((self.outputs / "manuscript/case_decision_check.json").read_text())
        cases = {r["case"]: r for r in rows}
        if len(rows) != 4 or set(cases) != set("ABCD"):
            raise ValueError("Expected four matched case panels A–D")
        for key, expected in [("A", "True positive"), ("B", "False negative"),
                              ("C", "False positive"), ("D", "True negative")]:
            if cases[key]["refit"] != expected:
                self.errors.append(f"Case {key}: paper {expected}, run {cases[key]['refit']}")
        for key, prob, votes in [("C", .187, 5), ("D", .138, 1)]:
            self.value(f"Case {key} probability", cases[key]["mean_calibrated_probability"], prob, 3)
            self.value(f"Case {key} votes", cases[key]["positive_votes"], votes, 0)

    def subgroups(self):
        file = "wob_subgroup_auc_intervals.csv"
        actual = keyed(self.manuscript / file, "variable", "level")
        for key, row in keyed(REFERENCE / file, "variable", "level").items():
            for col in ("n", "positives", "auc", "ci_low", "ci_high"):
                self.value(f"WOB {key} {col}", actual[key][col], row[col], 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--section", choices=["all", "rr", "recorded-outcome", "primary", "extended", "extended-public", "subgroups", "cases"], default="all")
    args = parser.parse_args()
    comparison = Comparison(args.outputs)
    sections = ("rr", "primary", "extended", "subgroups", "cases") if args.section == "all" else (args.section,)
    for section in sections:
        before = len(comparison.errors)
        try:
            getattr(comparison, section.replace("-", "_"))()
        except (OSError, ValueError, KeyError, IndexError) as error:
            comparison.errors.append(f"{section} incomplete: {error}")
        print(f"{section}: {'PASS' if len(comparison.errors) == before else 'FAIL'}")
    for error in comparison.errors:
        print(error, file=sys.stderr)
    print(f"{comparison.checked} comparisons, {len(comparison.errors)} discrepancies or incomplete sections")
    return int(bool(comparison.errors))


if __name__ == "__main__":
    sys.exit(main())
