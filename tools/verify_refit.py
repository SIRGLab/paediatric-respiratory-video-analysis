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
    def __init__(self, outputs, case_caption=None):
        self.case_caption = case_caption
        self.summary = json.loads((REFERENCE / "manuscript_summary.json").read_text())
        self.outputs = outputs
        self.tables = outputs / "paper/tables"
        self.manuscript = outputs / "manuscript/tables"
        self.errors = []
        self.rows = []
        self.section = None

    @property
    def checked(self):
        return len(self.rows)

    def record(self, label, actual, expected, matches):
        self.rows.append({"section": self.section, "comparison": label, "paper": "" if self.section == "cases" else expected,
                          "run": "" if self.section == "cases" else actual,
                          "status": "match" if matches else "different"})
        if not matches:
            detail = "" if self.section == "cases" else f": paper {expected}, run {actual}"
            self.errors.append(label + detail)

    def value(self, label, actual, expected, digits):
        self.record(label, f"{float(actual):.{digits}f}", f"{float(expected):.{digits}f}",
                    round(float(actual), digits) == round(float(expected), digits))

    def rr(self):
        cohort = json.loads((self.manuscript / "cohort_description.json").read_text())
        for key, target, digits in [("median_age_months", 10, 0), ("age_months_q1", 3, 0),
                                    ("age_months_q3", 30.25, 2), ("min_reference_rr", 16, 0),
                                    ("max_reference_rr", 96.5, 1)]:
            self.value(f"Cohort {key}", cohort[key], target, digits)
        for file, key in [("cohort_case_mix_by_facility.csv", "characteristic"),
                          ("imci_rr_classification.csv", "age_band")]:
            expected = keyed(REFERENCE / file, key)
            actual = keyed(self.manuscript / file, key)
            if expected.keys() != actual.keys():
                raise ValueError(f"Rows differ in {file}")
            for k, row in expected.items():
                for col, value in row.items():
                    self.record(f"{file} {k[0]} {col}", actual[k][col], value, actual[k][col] == value)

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
        for condition, expected in self.summary["auxiliary_rr_mae"].items():
            self.value(f"{condition} auxiliary RR MAE", metrics[condition]["auxiliary_rr_mae"]["mean"], expected, 2)

    def recorded_outcome(self):
        run = json.loads((self.outputs / "temporal_adapter/bootstrap_intervals.json").read_text())
        labels = {"Temporal classifier-only": "temporal_wob_only", "Temporal RR-guided": "temporal_rr_guided"}
        for (name, metric), row in keyed(REFERENCE / "model_performance.csv", "model", "metric").items():
            if name in labels:
                for bound in ("estimate", "ci_low", "ci_high"):
                    self.value(f"Table 3 {name} {metric} {bound}", run[labels[name]][metric][bound], row[bound], 3)

        for bound, target in zip(("estimate", "ci_low", "ci_high"), self.brier_targets()):
            self.value(f"Selected Brier {bound}", run["temporal_rr_guided"]["brier"][bound], target, 3)
        self.auxiliary_rr()

    def brier_targets(self):
        reference = self.summary["recorded_outcome"]
        return [reference["brier"], *reference["brier_ci95"]]

    def primary(self):
        actual = keyed(self.tables / "model_comparison.csv", "model")
        for (name, metric), row in keyed(REFERENCE / "model_performance.csv", "model", "metric").items():
            model = actual[MODEL.get(name, name),]
            low, high = model[metric + "_ci"].split("–")
            for key, val in [("estimate", model[metric]), ("ci_low", low), ("ci_high", high)]:
                self.value(f"Table 3 {name} {metric} {key}", val, row[key], 3)
        selected = actual["Temporal RR-guided",]
        low, high = selected["brier_ci"].split("–")
        for name, value, target in zip(("estimate", "low", "high"), (selected["brier"], low, high), self.brier_targets()):
            self.value(f"Selected Brier {name}", value, target, 3)
        self.auxiliary_rr()
        fitted = keyed(self.tables / "calibration_ablation.csv", "calibration")
        for (label,), row in keyed(REFERENCE / "calibration.csv", "Probability").items():
            run = fitted[label.replace(" calibrated", ""),]
            for field, column in [("Brier score", "brier_mean"), ("Ten-quantile ECE", "ece_mean"),
                                  ("ROC AUC", "roc_auc_mean")]:
                self.value(f"S4 {label} {field}", run[column], row[field], 3)
        selection = self.summary["selection"]
        risks = keyed(self.tables / "risk_coverage.csv", "method", "coverage")
        for method, coverage, col, target, digits in [
            ("model_confidence", "1.0", "balanced_error", selection["all_balanced_error"], 3),
            ("model_confidence", "0.3", "balanced_error", selection["confidence_30_balanced_error"], 3),
            ("model_confidence", "0.3", "positive_retained", selection["confidence_30_positive_retained"], 0),
            ("model_confidence", "0.3", "negative_retained", selection["confidence_30_negative_retained"], 0),
            ("quality_proxy", "0.3", "balanced_error", selection["quality_30_balanced_error"], 3),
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
        for key in ("dense_rescued_locked_errors", "dense_lost_locked_correct_cases"):
            self.value(key, comparison["majority_vote_diagnostic"][key], self.summary["other_models"][key], 0)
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
        self.value("VideoMAE RR MAE", mae, self.summary["other_models"]["videomae_rr_mae"], 2)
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
            self.record(f"Case {key} classification", cases[key]["refit"], expected, cases[key]["refit"] == expected)
        for key, votes in [("C", 5), ("D", 1)]:
            self.value(f"Case {key} votes", cases[key]["positive_votes"], votes, 0)
        if self.case_caption is not None:
            caption = " ".join(self.case_caption.read_text(encoding="utf-8").split())
            for key in ("C", "D"):
                match = re.search(rf"For {key}, the (?:mean calibrated )?probability was (0[.]\d{{3}})\b", caption)
                if match is None:
                    raise ValueError(f"Missing three-decimal probability for case {key} in supplied caption")
                self.value(f"Case {key} probability", cases[key]["mean_calibrated_probability"], match[1], 3)

    def subgroups(self):
        file = "wob_subgroup_auc_intervals.csv"
        actual = keyed(self.manuscript / file, "variable", "level")
        for key, row in keyed(REFERENCE / file, "variable", "level").items():
            for col in ("n", "positives", "auc", "ci_low", "ci_high"):
                self.value(f"WOB {key} {col}", actual[key][col], row[col], 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--report", type=Path, help="Write aggregate comparisons and case match statuses as CSV")
    parser.add_argument("--section", choices=["all", "rr", "recorded-outcome", "primary", "extended", "extended-public", "subgroups", "cases"], default="all")
    parser.add_argument("--case-caption", type=Path, help="Locally check both individual probabilities against the Figure S1 caption text")
    args = parser.parse_args()
    comparison = Comparison(args.outputs, args.case_caption)
    sections = ("rr", "primary", "extended", "subgroups", "cases") if args.section == "all" else (args.section,)
    incomplete = {}
    for section in sections:
        comparison.section = section
        before = len(comparison.errors)
        try:
            getattr(comparison, section.replace("-", "_"))()
        except (OSError, ValueError, KeyError, IndexError) as error:
            incomplete[section] = f"{section} incomplete: {error}"
            print(f"{section}: INCOMPLETE")
            continue
        print(f"{section}: {'PASS' if len(comparison.errors) == before else 'FAIL'}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["section", "comparison", "paper", "run", "status"],
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(comparison.rows)
            for section in incomplete:
                writer.writerow({"section": section, "status": "incomplete"})
    for error in [*comparison.errors, *incomplete.values()]:
        print(error, file=sys.stderr)
    print(f"{comparison.checked} comparisons, {len(comparison.errors)} discrepancies, "
          f"{len(incomplete)} incomplete sections")
    return int(bool(comparison.errors or incomplete))


if __name__ == "__main__":
    sys.exit(main())
