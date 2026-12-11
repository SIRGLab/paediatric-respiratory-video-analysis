#!/usr/bin/env python3
"""Tune WoB decision thresholds using inner-fold predictions only.

This operates on already untouched outer-fold probabilities. It refits the
selected RF configuration inside each outer training set to choose a threshold,
then applies that threshold exactly once to the corresponding outer test fold.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "outputs" / "optical_flow_baseline"
SEED = 20260829


def best_threshold(y, probability):
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    scores = np.array([balanced_accuracy_score(y, probability >= threshold) for threshold in candidates])
    maximum = scores.max()
    # Among ties, choose the lowest threshold to prioritize sensitivity.
    return float(candidates[np.flatnonzero(scores == maximum)[0]]), float(maximum)


def metrics(y, probability, threshold):
    y = np.asarray(y, int); probability = np.asarray(probability, float)
    prediction = probability >= threshold
    tp = np.sum((y == 1) & prediction); fn = np.sum((y == 1) & ~prediction)
    tn = np.sum((y == 0) & ~prediction); fp = np.sum((y == 0) & prediction)
    return {
        "n": int(len(y)), "positive": int(y.sum()), "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def model(depth, leaf, seed):
    depth = None if pd.isna(depth) else int(depth)
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample", n_jobs=-1,
            random_state=seed, max_features="sqrt", max_depth=depth,
            min_samples_leaf=int(leaf),
        ),
    )


def main(derived=DERIVED, out=OUT):
    cohort = pd.read_csv(derived / "cohort_manifest.csv", dtype={"child_id": str})
    features = pd.read_csv(derived / "optical_flow_features.csv", dtype={"child_id": str})
    data = cohort.merge(features, on="child_id", validate="one_to_one").set_index("child_id", drop=False)
    feature_columns = [column for column in features.columns if column not in {
        "child_id", "feature_version", "decoded_frames", "expected_frames",
        "sampled_frames", "source_fps", "effective_fps", "decode_fraction",
    }]
    inner = pd.read_csv(derived / "splits" / "wob_inner.csv", dtype={"child_id": str})
    outer_predictions = pd.read_csv(out / "wob_predictions.csv", dtype={"child_id": str})
    fold_settings = pd.read_csv(out / "wob_fold_metrics.csv")
    result_rows = []
    prediction_rows = []
    for setting in fold_settings.itertuples(index=False):
        repeat, outer_fold = int(setting.repeat), int(setting.outer_fold)
        assignments = inner[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
        validation_targets, validation_probabilities = [], []
        for inner_fold in sorted(assignments.inner_fold.unique()):
            fold = assignments[assignments.inner_fold == inner_fold]
            fit_ids = fold.loc[fold.partition == "fit", "child_id"].tolist()
            validation_ids = fold.loc[fold.partition == "validation", "child_id"].tolist()
            fitted = model(setting.best_max_depth, setting.best_min_samples_leaf, SEED + 50000 + repeat * 100 + outer_fold * 10 + inner_fold)
            fitted.fit(data.loc[fit_ids, feature_columns], data.loc[fit_ids, "wob_binary"])
            probability = fitted.predict_proba(data.loc[validation_ids, feature_columns])[:, 1]
            validation_targets.extend(data.loc[validation_ids, "wob_binary"].astype(int))
            validation_probabilities.extend(probability)
        threshold, inner_balanced_accuracy = best_threshold(np.asarray(validation_targets), np.asarray(validation_probabilities))
        test = outer_predictions[(outer_predictions.repeat == repeat) & (outer_predictions.outer_fold == outer_fold)]
        fold_metric = metrics(test.actual_wob, test.probability_wob, threshold)
        fold_metric.update({"repeat": repeat, "outer_fold": outer_fold, "inner_balanced_accuracy": inner_balanced_accuracy})
        result_rows.append(fold_metric)
        for row in test.itertuples(index=False):
            prediction_rows.append({
                "repeat": repeat, "outer_fold": outer_fold, "child_id": row.child_id,
                "actual_wob": int(row.actual_wob), "probability_wob": float(row.probability_wob),
                "threshold": threshold, "predicted_wob": int(row.probability_wob >= threshold),
            })
        print(f"repeat {repeat} fold {outer_fold}: threshold={threshold:.3f} sensitivity={fold_metric['sensitivity']:.3f} specificity={fold_metric['specificity']:.3f}", flush=True)

    for filename, rows in (("wob_tuned_fold_metrics.csv", result_rows), ("wob_tuned_predictions.csv", prediction_rows)):
        with (out / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    repeat_metrics = []
    prediction_frame = pd.DataFrame(prediction_rows)
    for repeat in sorted(prediction_frame.repeat.unique()):
        subset = prediction_frame[prediction_frame.repeat == repeat]
        # Fold-specific thresholds have already been fixed using inner data.
        y = subset.actual_wob.to_numpy(int); prediction = subset.predicted_wob.to_numpy(int)
        tp = np.sum((y == 1) & (prediction == 1)); fn = np.sum((y == 1) & (prediction == 0))
        tn = np.sum((y == 0) & (prediction == 0)); fp = np.sum((y == 0) & (prediction == 1))
        repeat_metrics.append({
            "repeat": int(repeat), "sensitivity": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)),
            "balanced_accuracy": float((tp / (tp + fn) + tn / (tn + fp)) / 2),
            "roc_auc": float(roc_auc_score(y, subset.probability_wob)),
            "pr_auc": float(average_precision_score(y, subset.probability_wob)),
            "brier": float(np.mean((subset.probability_wob - y) ** 2)),
        })
    names = ["sensitivity", "specificity", "balanced_accuracy", "roc_auc", "pr_auc", "brier"]
    summary = {name: {"mean": float(np.mean([r[name] for r in repeat_metrics])), "std": float(np.std([r[name] for r in repeat_metrics], ddof=1)) if len(repeat_metrics) > 1 else None} for name in names}
    with (out / "wob_tuned_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"pooled_by_repeat": repeat_metrics, "summary": summary}, handle, indent=2); handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
