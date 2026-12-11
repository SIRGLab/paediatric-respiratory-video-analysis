#!/usr/bin/env python3
"""Nested child-level ablations for anatomy-normalized regional motion.

The regions are orientation-agnostic image zones within an automatically tracked
torso-like mask. They are deliberately not named as anatomical organs until a
clinician validates localization on the underlying videos.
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
OUT = ROOT / "outputs" / "torso_zone_ablations"
SEED = 20260829
GRID = [
    {"max_depth": depth, "min_samples_leaf": leaf}
    for depth in (3, 6, None)
    for leaf in (3, 8)
]


def model(parameters, seed):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
            max_features="sqrt",
            **parameters,
        ),
    )


def choose_threshold(y, probability):
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    scores = np.asarray([balanced_accuracy_score(y, probability >= value) for value in candidates])
    return float(candidates[np.flatnonzero(scores == scores.max())[0]])


def metrics(y, probability, threshold):
    y = np.asarray(y, int)
    probability = np.asarray(probability, float)
    predicted = probability >= threshold
    tp = np.sum((y == 1) & predicted)
    fn = np.sum((y == 1) & ~predicted)
    tn = np.sum((y == 0) & ~predicted)
    fp = np.sum((y == 0) & predicted)
    return {
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    optical = pd.read_csv(DERIVED / "optical_flow_features.csv", dtype={"child_id": str})
    torso = pd.read_csv(DERIVED / "torso_zone_motion_features.csv", dtype={"child_id": str})
    data = cohort.merge(optical, on="child_id", validate="one_to_one").merge(
        torso, on="child_id", validate="one_to_one", suffixes=("_optical", "_torso")
    ).set_index("child_id", drop=False)

    optical_excluded = {
        "child_id", "feature_version", "decoded_frames", "expected_frames", "sampled_frames",
        "source_fps", "effective_fps", "decode_fraction",
    }
    torso_excluded = {
        "child_id", "feature_version", "sampled_frames", "effective_fps", "decode_fraction",
    }
    optical_columns = [
        column if column not in torso.columns else f"{column}_optical"
        for column in optical.columns
        if column not in optical_excluded
    ]
    torso_columns = [
        column if column not in optical.columns else f"{column}_torso"
        for column in torso.columns
        if column not in torso_excluded
    ]
    feature_sets = {"torso_zones": torso_columns, "optical_plus_torso": optical_columns + torso_columns}
    if len(data) != 332 or not all(feature_sets.values()):
        raise AssertionError("Unexpected merged feature table")

    outer = pd.read_csv(DERIVED / "splits" / "wob_outer.csv", dtype={"child_id": str})
    inner = pd.read_csv(DERIVED / "splits" / "wob_inner.csv", dtype={"child_id": str})
    predictions, fold_rows = [], []
    for feature_set, columns in feature_sets.items():
        for repeat in sorted(outer.repeat.unique()):
            for outer_fold in sorted(outer.loc[outer.repeat == repeat, "outer_fold"].unique()):
                assignment = outer[(outer.repeat == repeat) & (outer.outer_fold == outer_fold)]
                train_ids = assignment.loc[assignment.partition == "train", "child_id"].tolist()
                test_ids = assignment.loc[assignment.partition == "test", "child_id"].tolist()
                nested = inner[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
                candidate_auc, candidate_y, candidate_p = [], [], []
                for parameter_index, parameters in enumerate(GRID):
                    y_inner, p_inner = [], []
                    for inner_fold in sorted(nested.inner_fold.unique()):
                        fold = nested[nested.inner_fold == inner_fold]
                        fit_ids = fold.loc[fold.partition == "fit", "child_id"].tolist()
                        validation_ids = fold.loc[fold.partition == "validation", "child_id"].tolist()
                        fitted = model(
                            parameters,
                            SEED + repeat * 10000 + outer_fold * 1000 + inner_fold * 10 + parameter_index,
                        ).fit(data.loc[fit_ids, columns], data.loc[fit_ids, "wob_binary"])
                        y_inner.extend(data.loc[validation_ids, "wob_binary"].astype(int))
                        p_inner.extend(fitted.predict_proba(data.loc[validation_ids, columns])[:, 1])
                    candidate_y.append(np.asarray(y_inner))
                    candidate_p.append(np.asarray(p_inner))
                    candidate_auc.append(roc_auc_score(y_inner, p_inner))
                best_index = int(np.argmax(candidate_auc))
                threshold = choose_threshold(candidate_y[best_index], candidate_p[best_index])
                fitted = model(GRID[best_index], SEED + repeat * 100 + outer_fold).fit(
                    data.loc[train_ids, columns], data.loc[train_ids, "wob_binary"]
                )
                probability = fitted.predict_proba(data.loc[test_ids, columns])[:, 1]
                actual = data.loc[test_ids, "wob_binary"].to_numpy(int)
                fold_metric = metrics(actual, probability, threshold)
                fold_metric.update(
                    {
                        "feature_set": feature_set,
                        "repeat": int(repeat),
                        "outer_fold": int(outer_fold),
                        "threshold": threshold,
                        "inner_roc_auc": float(candidate_auc[best_index]),
                        "best_max_depth": GRID[best_index]["max_depth"],
                        "best_min_samples_leaf": GRID[best_index]["min_samples_leaf"],
                    }
                )
                fold_rows.append(fold_metric)
                for child_id, target, estimate in zip(test_ids, actual, probability):
                    predictions.append(
                        {
                            "feature_set": feature_set,
                            "repeat": int(repeat),
                            "outer_fold": int(outer_fold),
                            "child_id": child_id,
                            "actual_wob": int(target),
                            "probability_wob": float(estimate),
                            "threshold": threshold,
                            "predicted_wob": int(estimate >= threshold),
                        }
                    )
                print(
                    f"{feature_set} repeat {repeat} fold {outer_fold}: "
                    f"AUC={fold_metric['roc_auc']:.3f} BA={fold_metric['balanced_accuracy']:.3f}",
                    flush=True,
                )

    write(OUT / "predictions.csv", predictions)
    write(OUT / "fold_metrics.csv", fold_rows)
    frame = pd.DataFrame(predictions)
    summary = {}
    for feature_set in feature_sets:
        repeat_rows = []
        for repeat in sorted(frame.repeat.unique()):
            subset = frame[(frame.feature_set == feature_set) & (frame.repeat == repeat)]
            repeat_rows.append(metrics(subset.actual_wob, subset.probability_wob, 0.5))
            # Replace decisions with fold-specific, inner-selected thresholds.
            decision = subset.predicted_wob.to_numpy(int)
            y = subset.actual_wob.to_numpy(int)
            tp = np.sum((y == 1) & (decision == 1)); fn = np.sum((y == 1) & (decision == 0))
            tn = np.sum((y == 0) & (decision == 0)); fp = np.sum((y == 0) & (decision == 1))
            repeat_rows[-1].update(
                sensitivity=float(tp / (tp + fn)),
                specificity=float(tn / (tn + fp)),
                balanced_accuracy=float((tp / (tp + fn) + tn / (tn + fp)) / 2),
            )
        names = ["sensitivity", "specificity", "balanced_accuracy", "roc_auc", "pr_auc", "brier"]
        summary[feature_set] = {
            "feature_count": len(feature_sets[feature_set]),
            "summary": {
                name: {
                    "mean": float(np.mean([row[name] for row in repeat_rows])),
                    "std": float(np.std([row[name] for row in repeat_rows], ddof=1)),
                }
                for name in names
            },
            "repeats": repeat_rows,
        }
    with (OUT / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
