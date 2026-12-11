#!/usr/bin/env python3
"""Leakage-safe clinical-context and video-context WoB comparisons.

Thresholds and hyperparameters are selected from inner-fold predictions only.
The difficult-breathing-history feature is intentionally retained and reported
explicitly because it is prespecified metadata, but its near-deterministic
relationship with the observed outcome requires cautious interpretation.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "outputs" / "context_fusion"
SEED = 20260829
MIN_INNER_SENSITIVITY = 0.85
CS = [0.01, 0.1, 1.0]
NUMERIC_CONTEXT = ["age"]
CATEGORICAL_CONTEXT = [
    "sex", "cough_history", "cough_observed", "diff_breath_history", "facility_code"
]


def context_pipeline(c, video_columns=None):
    transformers = [
        ("numeric_context", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC_CONTEXT),
        ("categorical_context", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL_CONTEXT),
    ]
    if video_columns:
        transformers.append(("video", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=48, svd_solver="randomized", random_state=SEED)),
        ]), video_columns))
    return Pipeline([
        ("features", ColumnTransformer(transformers, sparse_threshold=0)),
        ("classifier", LogisticRegression(
            C=c, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=SEED
        )),
    ])


def constrained_threshold(y, probability):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    options = []
    for cutoff in candidates:
        decision = probability >= cutoff
        sensitivity = float(np.mean(decision[y == 1]))
        specificity = float(np.mean(~decision[y == 0]))
        if sensitivity >= MIN_INNER_SENSITIVITY:
            options.append(((sensitivity + specificity) / 2, specificity, cutoff))
    if not options:
        return 0.0
    return float(max(options)[2])


def metrics(y, probability, decision):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    decision = np.asarray(decision, dtype=int)
    sensitivity = float(np.mean(decision[y == 1] == 1))
    specificity = float(np.mean(decision[y == 0] == 0))
    return {
        "accuracy": float(np.mean(decision == y)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    optical = pd.read_csv(DERIVED / "optical_flow_features.csv", dtype={"child_id": str})
    frozen = pd.read_csv(DERIVED / "r3d18_frozen_features.csv", dtype={"child_id": str})
    data = cohort.merge(optical, on="child_id", validate="one_to_one").merge(
        frozen, on="child_id", validate="one_to_one"
    ).set_index("child_id", drop=False)
    video_columns = [column for column in optical if column not in {"child_id", "feature_version"}]
    video_columns += [column for column in frozen if column.startswith("r3d_")]
    outer = pd.read_csv(DERIVED / "splits" / "wob_outer.csv", dtype={"child_id": str})
    inner = pd.read_csv(DERIVED / "splits" / "wob_inner.csv", dtype={"child_id": str})
    predictions = []
    folds = []

    # This transparent rule is identical in every repeat but retained alongside
    # trained models to expose the outcome/history relationship.
    for repeat in sorted(outer.repeat.unique()):
        assignments = outer[(outer.repeat == repeat) & (outer.partition == "test")]
        for outer_fold in sorted(assignments.outer_fold.unique()):
            test_ids = assignments.loc[assignments.outer_fold == outer_fold, "child_id"].tolist()
            y = data.loc[test_ids, "wob_binary"].to_numpy(int)
            probability = (data.loc[test_ids, "diff_breath_history"].to_numpy(int) == 1).astype(float)
            decision = probability.astype(int)
            result = metrics(y, probability, decision)
            result.update({"condition": "history_rule", "repeat": int(repeat), "outer_fold": int(outer_fold), "C": "", "threshold": 0.5})
            folds.append(result)
            for child_id, target, p, d in zip(test_ids, y, probability, decision):
                predictions.append({"condition": "history_rule", "repeat": int(repeat), "outer_fold": int(outer_fold), "child_id": child_id, "actual_wob": int(target), "probability_wob": float(p), "threshold": 0.5, "predicted_wob": int(d)})

    for condition, columns in (("clinical_context", None), ("video_clinical_context", video_columns)):
        for repeat in sorted(outer.repeat.unique()):
            for outer_fold in sorted(outer.loc[outer.repeat == repeat, "outer_fold"].unique()):
                outer_assignment = outer[(outer.repeat == repeat) & (outer.outer_fold == outer_fold)]
                test_ids = outer_assignment.loc[outer_assignment.partition == "test", "child_id"].tolist()
                nested = inner[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
                candidate = []
                for c in CS:
                    inner_y, inner_probability = [], []
                    for inner_fold in sorted(nested.inner_fold.unique()):
                        assignment = nested[nested.inner_fold == inner_fold]
                        fit_ids = assignment.loc[assignment.partition == "fit", "child_id"].tolist()
                        validation_ids = assignment.loc[assignment.partition == "validation", "child_id"].tolist()
                        fitted = context_pipeline(c, columns).fit(data.loc[fit_ids], data.loc[fit_ids, "wob_binary"])
                        inner_y.extend(data.loc[validation_ids, "wob_binary"].astype(int))
                        inner_probability.extend(fitted.predict_proba(data.loc[validation_ids])[:, 1])
                    cutoff = constrained_threshold(inner_y, inner_probability)
                    candidate.append((balanced_accuracy_score(inner_y, np.asarray(inner_probability) >= cutoff), c, cutoff))
                _, best_c, cutoff = max(candidate)
                train_ids = outer_assignment.loc[outer_assignment.partition == "train", "child_id"].tolist()
                fitted = context_pipeline(best_c, columns).fit(data.loc[train_ids], data.loc[train_ids, "wob_binary"])
                probability = fitted.predict_proba(data.loc[test_ids])[:, 1]
                decision = (probability >= cutoff).astype(int)
                y = data.loc[test_ids, "wob_binary"].to_numpy(int)
                result = metrics(y, probability, decision)
                result.update({"condition": condition, "repeat": int(repeat), "outer_fold": int(outer_fold), "C": best_c, "threshold": cutoff})
                folds.append(result)
                for child_id, target, p, d in zip(test_ids, y, probability, decision):
                    predictions.append({"condition": condition, "repeat": int(repeat), "outer_fold": int(outer_fold), "child_id": child_id, "actual_wob": int(target), "probability_wob": float(p), "threshold": cutoff, "predicted_wob": int(d)})
                print(condition, repeat, outer_fold, f"BA={result['balanced_accuracy']:.3f}", flush=True)

    for filename, rows in (("predictions.csv", predictions), ("fold_metrics.csv", folds)):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    frame = pd.DataFrame(predictions)
    summary = {}
    for condition, group in frame.groupby("condition"):
        repeat_metrics = [
            metrics(subset.actual_wob, subset.probability_wob, subset.predicted_wob)
            for _, subset in group.groupby("repeat")
        ]
        summary[condition] = {
            key: {"mean": float(np.mean([row[key] for row in repeat_metrics])), "std": float(np.std([row[key] for row in repeat_metrics], ddof=1))}
            for key in repeat_metrics[0]
        }
    with (OUT / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
