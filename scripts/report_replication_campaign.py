"""Compare all fixed campaign runs with the published aggregate endpoints."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

import analyze_and_report as stats
from analyze_extended_video_models import paired_auc
from report_age_sensitivity import load
from report_temporal import validate_predictions
from run_replication_campaign import ORDERS, OUT, ROOT, compare_membership

RUNS = ("reference", *ORDERS, "videomae-default", "videomae-eager")
TEMPORAL = {"temporal_wob_only": "Temporal classifier-only", "temporal_rr_guided": "Temporal RR-guided"}
METRICS = ("sensitivity", "specificity", "balanced_accuracy", "roc_auc", "pr_auc")


def compare(run):
    derived = ROOT / "data/derived"
    baseline = ROOT / "outputs"
    cohort = load(derived / "cohort_manifest.csv").set_index("child_id")
    outer = load(derived / "splits/wob_outer.csv")
    test = outer[outer.partition == "test"]
    paper = pd.read_csv(ROOT / "results/model_performance.csv").set_index(["model", "metric"])
    audit = pd.read_csv(ROOT / "results/raw_video_refit_comparison.csv", dtype=str).set_index("comparison")
    rows = []

    def add(model, metric, target, estimate, ci_low=None, ci_high=None, paper_ci_low=None, paper_ci_high=None):
        rows.append(dict(run=run, model=model, metric=metric, paper=float(target), estimate=estimate,
                         difference=estimate-float(target), ci_low=ci_low, ci_high=ci_high,
                         paper_ci_low=paper_ci_low, paper_ci_high=paper_ci_high))

    def audited(model, metric, key, estimate, ci_low=None, ci_high=None):
        add(model, metric, audit.loc[key, "paper"], estimate, ci_low, ci_high)

    def auc_difference(model, frame, reference):
        # The original primary report used one RNG stream in comparator order:
        # optical, frozen R3D, pooled classifier, pooled guided, temporal classifier.
        # Extended models restarted from the modelling seed for each comparison.
        rng = None
        if model in ("Optical-flow random forest", "Temporal classifier-only"):
            rng = np.random.default_rng(stats.SEED + 1)
            if model == "Temporal classifier-only":
                y = reference[reference.repeat == 0].sort_values("child_id").actual_wob.to_numpy()
                for _ in range(4 * stats.BOOTSTRAPS):
                    stats.stratified_bootstrap_indices(y, rng)
        point, lo, hi = paired_auc(frame, reference, rng)
        key = "S2 " + model
        add(model, "auc_minus_guided", audit.loc[key+" estimate", "paper"], point, lo, hi,
            float(audit.loc[key+" ci_low", "paper"]), float(audit.loc[key+" ci_high", "paper"]))

    def classification(model, frame):
        validate_predictions(frame, test, cohort)
        ci = stats.bootstrap_repeated_classification(frame)
        for metric in METRICS:
            if model == "Frozen VideoMAE-base":
                prefix = "S1 " + model + " " + metric + " "
                p, lo, hi = [float(audit.loc[prefix+field, "paper"]) for field in ("estimate", "ci_low", "ci_high")]
            else:
                p, lo, hi = paper.loc[(model, metric), ["estimate", "ci_low", "ci_high"]]
            add(model, metric, p, **ci[metric], paper_ci_low=lo, paper_ci_high=hi)
        return ci

    if run.startswith("videomae-"):
        dest = baseline / "frozen_videomae_baseline" if run == "videomae-default" else OUT / run
        model = "Frozen VideoMAE-base"
        frame = load(dest / "wob_predictions.csv")
        classification(model, frame)
        ref = load(baseline / "temporal_adapter/predictions.csv")
        auc_difference(model, frame, ref[ref.condition == "temporal_rr_guided"])
        rr = load(dest / "rr_predictions.csv")
        if (rr.child_id.duplicated().any() or set(rr.child_id) != set(cohort.index)
                or not np.array_equal(rr.held_out_facility, cohort.loc[rr.child_id, "facility_code"])
                or not np.array_equal(rr.actual_rr, cohort.loc[rr.child_id, "respiratory_rate"])):
            raise ValueError("Invalid held-out VideoMAE RR data")
        audited(model, "rr_mae", "VideoMAE RR MAE", **stats.bootstrap_rr(rr)["mae"])
    else:
        dest = baseline if run == "reference" else OUT / run
        preds = load(dest / "temporal_adapter/predictions.csv")
        guided = preds[preds.condition == "temporal_rr_guided"].copy()
        for condition, model in TEMPORAL.items():
            frame = preds[preds.condition == condition]
            ci = classification(model, frame)
            audited(model, "auxiliary_rr_mae", condition+" auxiliary RR MAE",
                    (frame.actual_rr-frame.auxiliary_rr_prediction).abs().mean())
            if condition == "temporal_rr_guided":
                add(model, "brier", audit.loc["Selected Brier estimate", "paper"], **ci["brier"],
                    paper_ci_low=float(audit.loc["Selected Brier low", "paper"]),
                    paper_ci_high=float(audit.loc["Selected Brier high", "paper"]))
            else:
                auc_difference(model, frame, guided)
        model = TEMPORAL["temporal_rr_guided"]
        for column, label, phase in [("raw_probability_wob", "Raw", "raw"),
                                     ("probability_wob", "Inner-fold Platt calibrated", "calibrated")]:
            per_repeat = [(brier_score_loss(g.actual_wob, g[column]), stats.ece(g.actual_wob, g[column])[0],
                           roc_auc_score(g.actual_wob, g[column])) for _, g in guided.groupby("repeat")]
            for name, target, value in zip(("brier", "ece", "roc_auc"), ("Brier score", "Ten-quantile ECE", "ROC AUC"),
                                           np.mean(per_repeat, axis=0)):
                audited(model, phase+"_"+name, "S4 "+label+" "+target, value)
        avg = stats.average_children(guided)
        features = load(derived / "optical_flow_features.csv").set_index("child_id").loc[avg.child_id]
        risk = stats.risk_coverage(avg.actual_wob.to_numpy(), avg.probability_wob.to_numpy(),
                                   avg.predicted_wob.to_numpy(), avg.confidence_wob.to_numpy(), stats.quality_scores(features))
        for method, coverage, metric in [("model_confidence", 1.0, "balanced_error"), ("model_confidence", 0.3, "balanced_error"),
                                         ("model_confidence", 0.3, "positive_retained"), ("model_confidence", 0.3, "negative_retained"),
                                         ("quality_proxy", 0.3, "balanced_error")]:
            value = risk[(risk.coverage == coverage) & (risk.method == method)].iloc[0][metric]
            key = f"{method} {coverage} {metric}"
            audited(model, key, key, value)
        opt = load(dest / ("optical_flow_baseline" if run == "reference" else "optical") / "wob_tuned_predictions.csv")
        classification("Optical-flow random forest", opt)
        auc_difference("Optical-flow random forest", opt, guided)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / (run+"-comparison.csv"), index=False, float_format="%.12g")


def ranking(rows):
    subset = rows[rows.model.isin(TEMPORAL.values()) & rows.metric.isin(METRICS)]
    ranks = []
    for run in RUNS[:4]:
        group = subset[subset.run == run]
        keys = set(zip(group.model, group.metric))
        if len(group) != 10 or keys != {(m, k) for m in TEMPORAL.values() for k in METRICS}:
            raise ValueError("The rank requires all ten published temporal endpoints per run")
        ranks.append(dict(run=run, endpoints=len(group), mean_absolute_difference=group.difference.abs().mean()))
    return pd.DataFrame(ranks).sort_values("mean_absolute_difference").reset_index(drop=True)


def split_fingerprints():
    rows = []
    for run in ("reference", *ORDERS):
        derived = ROOT / "data/derived" if run == "reference" else OUT / run / "derived"
        if run != "reference":
            compare_membership(derived)
        row = {"run": run}
        for name in ("wob_outer", "wob_inner"):
            data = (derived / "splits" / (name+".csv")).read_bytes()
            row[name+"_sha256"] = hashlib.sha256(data).hexdigest()
        rows.append(row)
    return pd.DataFrame(rows)


def videomae_feature_difference():
    baseline = ROOT / "artifacts/features/videomae_base_v1"
    eager = OUT / "videomae-eager/features"
    names = {p.name for p in baseline.glob("*.npz")}
    expected = {str(child) + ".npz" for child in load(ROOT / "data/derived/cohort_manifest.csv").child_id}
    if names != expected or names != {p.name for p in eager.glob("*.npz")}:
        raise ValueError("Both attention implementations must cover all source videos")
    elements = changed = identical_videos = 0
    absolute_sum = squared_sum = largest = 0.0
    for name in sorted(names):
        with np.load(baseline / name) as left, np.load(eager / name) as right:
            a, b = left["sequence"], right["sequence"]
            if a.shape != (12, 768) or b.shape != a.shape:
                raise ValueError("Expected twelve 768-dimensional embeddings per source video")
            diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        if not np.isfinite(diff).all():
            raise ValueError("Nonfinite embedding difference")
        elements += diff.size
        changed += np.count_nonzero(diff)
        identical_videos += int(not np.any(diff))
        absolute_sum += diff.sum()
        squared_sum += np.square(diff).sum()
        largest = max(largest, diff.max())
    return pd.DataFrame([dict(comparison="default_vs_eager", videos=len(names), identical_videos=identical_videos,
                              elements=elements, changed_elements=changed, mean_absolute_difference=absolute_sum/elements,
                              root_mean_squared_difference=np.sqrt(squared_sum/elements), maximum_absolute_difference=largest)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=RUNS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--combine-only", action="store_true", help="Join completed per-run reports")
    args = parser.parse_args()
    if args.run:
        compare(args.run)
        return
    if not args.combine_only:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(compare, RUNS))
    rows = pd.concat([pd.read_csv(OUT / (r+"-comparison.csv")) for r in RUNS], ignore_index=True)
    rows.to_csv(OUT / "replication_campaign.csv", index=False, float_format="%.12g")
    videomae_feature_difference().to_csv(OUT / "replication_campaign_videomae_features.csv",
                                        index=False, float_format="%.12g")
    split_fingerprints().to_csv(OUT / "replication_campaign_splits.csv", index=False)
    ranking(rows).to_csv(OUT / "replication_campaign_ranking.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
