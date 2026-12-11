#!/usr/bin/env python3
"""Leakage-safe linear heads on frozen VideoMAE-base representations.

This intentionally mirrors the locked frozen-R3D experiment: identical child-level
outer/inner assignments, model families, tuning grids, and threshold selection.
Only the representation changes, making the comparison interpretable.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "outputs" / "frozen_videomae_baseline"
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
LOGISTIC_CS = [0.0001, 0.001, 0.01, 0.1, 1.0]


def rr_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    difference = p - y
    return {
        "n": len(y),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(mean_squared_error(y, p, squared=False)),
        "pearson_r": float(pearsonr(y, p).statistic),
        "spearman_r": float(spearmanr(y, p).statistic),
        "bland_altman_bias": float(difference.mean()),
        "bland_altman_lower": float(difference.mean() - 1.96 * difference.std(ddof=1)),
        "bland_altman_upper": float(difference.mean() + 1.96 * difference.std(ddof=1)),
    }


def classification_metrics(y, probability, threshold):
    y = np.asarray(y, int)
    probability = np.asarray(probability, float)
    predicted = probability >= threshold
    tp = np.sum((y == 1) & predicted)
    fn = np.sum((y == 1) & ~predicted)
    tn = np.sum((y == 0) & ~predicted)
    fp = np.sum((y == 0) & predicted)
    return {
        "n": len(y),
        "positive": int(y.sum()),
        "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def threshold_from_inner(y, probability):
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    scores = np.asarray([balanced_accuracy_score(y, probability >= t) for t in candidates])
    return float(candidates[np.flatnonzero(scores == scores.max())[0]])


def ridge(alpha):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def logistic(c):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=3000, solver="liblinear"),
    )


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(embeddings_path=DERIVED / "videomae_base_features.csv", out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    embeddings = pd.read_csv(embeddings_path, dtype={"child_id": str})
    data = cohort.merge(embeddings, on="child_id", validate="one_to_one").set_index("child_id", drop=False)
    features = [column for column in embeddings if column.startswith("videomae_")]
    if len(data) != 332 or len(features) != 1536:
        raise AssertionError(f"Unexpected frozen feature shape: {len(data)} x {len(features)}")

    rr_predictions, rr_folds = [], []
    for facility in sorted(data.facility_code.unique()):
        train = data[data.facility_code != facility]
        test = data[data.facility_code == facility]
        scores = []
        for alpha in RIDGE_ALPHAS:
            inner_errors = []
            for validation_facility in sorted(train.facility_code.unique()):
                fit = train[train.facility_code != validation_facility]
                validation = train[train.facility_code == validation_facility]
                fitted = ridge(alpha).fit(fit[features], fit.respiratory_rate)
                inner_errors.append(
                    mean_absolute_error(validation.respiratory_rate, fitted.predict(validation[features]))
                )
            scores.append(float(np.mean(inner_errors)))
        chosen = RIDGE_ALPHAS[int(np.argmin(scores))]
        fitted = ridge(chosen).fit(train[features], train.respiratory_rate)
        prediction = fitted.predict(test[features])
        metric = rr_metrics(test.respiratory_rate, prediction)
        metric.update({"held_out_facility": int(facility), "alpha": chosen})
        rr_folds.append(metric)
        for child_id, actual, estimate in zip(test.child_id, test.respiratory_rate, prediction):
            rr_predictions.append(
                {
                    "child_id": child_id,
                    "held_out_facility": int(facility),
                    "actual_rr": actual,
                    "predicted_rr": float(estimate),
                }
            )
    write(out / "rr_predictions.csv", rr_predictions)
    write(out / "rr_fold_metrics.csv", rr_folds)
    rr_overall = rr_metrics(
        [row["actual_rr"] for row in rr_predictions],
        [row["predicted_rr"] for row in rr_predictions],
    )

    outer = pd.read_csv(DERIVED / "splits" / "wob_outer.csv", dtype={"child_id": str})
    inner = pd.read_csv(DERIVED / "splits" / "wob_inner.csv", dtype={"child_id": str})
    wob_predictions, wob_folds = [], []
    for repeat in sorted(outer.repeat.unique()):
        for outer_fold in sorted(outer.loc[outer.repeat == repeat, "outer_fold"].unique()):
            assignment = outer[(outer.repeat == repeat) & (outer.outer_fold == outer_fold)]
            train_ids = assignment.loc[assignment.partition == "train", "child_id"].tolist()
            test_ids = assignment.loc[assignment.partition == "test", "child_id"].tolist()
            nested = inner[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
            candidate_auc, candidate_targets, candidate_probabilities = [], [], []
            for c in LOGISTIC_CS:
                targets, probabilities = [], []
                for inner_fold in sorted(nested.inner_fold.unique()):
                    fold = nested[nested.inner_fold == inner_fold]
                    fit_ids = fold.loc[fold.partition == "fit", "child_id"].tolist()
                    validation_ids = fold.loc[fold.partition == "validation", "child_id"].tolist()
                    fitted = logistic(c).fit(data.loc[fit_ids, features], data.loc[fit_ids, "wob_binary"])
                    targets.extend(data.loc[validation_ids, "wob_binary"].astype(int))
                    probabilities.extend(fitted.predict_proba(data.loc[validation_ids, features])[:, 1])
                candidate_targets.append(np.asarray(targets))
                candidate_probabilities.append(np.asarray(probabilities))
                candidate_auc.append(roc_auc_score(targets, probabilities))
            best = int(np.argmax(candidate_auc))
            chosen_c = LOGISTIC_CS[best]
            threshold = threshold_from_inner(candidate_targets[best], candidate_probabilities[best])
            fitted = logistic(chosen_c).fit(data.loc[train_ids, features], data.loc[train_ids, "wob_binary"])
            probability = fitted.predict_proba(data.loc[test_ids, features])[:, 1]
            actual = data.loc[test_ids, "wob_binary"].to_numpy(int)
            metric = classification_metrics(actual, probability, threshold)
            metric.update(
                {
                    "repeat": int(repeat),
                    "outer_fold": int(outer_fold),
                    "C": chosen_c,
                    "inner_roc_auc": candidate_auc[best],
                }
            )
            wob_folds.append(metric)
            for child_id, target, estimate in zip(test_ids, actual, probability):
                wob_predictions.append(
                    {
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
                f"repeat {repeat} fold {outer_fold}: AUC={metric['roc_auc']:.3f} "
                f"sensitivity={metric['sensitivity']:.3f} specificity={metric['specificity']:.3f}",
                flush=True,
            )
    write(out / "wob_predictions.csv", wob_predictions)
    write(out / "wob_fold_metrics.csv", wob_folds)

    repeat_results = []
    frame = pd.DataFrame(wob_predictions)
    for repeat in sorted(frame.repeat.unique()):
        subset = frame[frame.repeat == repeat]
        y = subset.actual_wob.to_numpy(int)
        predicted = subset.predicted_wob.to_numpy(int)
        probability = subset.probability_wob.to_numpy(float)
        tp = np.sum((y == 1) & (predicted == 1))
        fn = np.sum((y == 1) & (predicted == 0))
        tn = np.sum((y == 0) & (predicted == 0))
        fp = np.sum((y == 0) & (predicted == 1))
        repeat_results.append(
            {
                "repeat": int(repeat),
                "sensitivity": float(tp / (tp + fn)),
                "specificity": float(tn / (tn + fp)),
                "balanced_accuracy": float((tp / (tp + fn) + tn / (tn + fp)) / 2),
                "roc_auc": float(roc_auc_score(y, probability)),
                "pr_auc": float(average_precision_score(y, probability)),
                "brier": float(np.mean((probability - y) ** 2)),
            }
        )
    names = ["sensitivity", "specificity", "balanced_accuracy", "roc_auc", "pr_auc", "brier"]
    wob_summary = {
        name: {
            "mean": float(np.mean([row[name] for row in repeat_results])),
            "std": float(np.std([row[name] for row in repeat_results], ddof=1)),
        }
        for name in names
    }
    result = {
        "representation": "MCG-NJU/videomae-base",
        "feature_count": len(features),
        "rr": {"overall": rr_overall, "folds": rr_folds},
        "wob": {"summary": wob_summary, "repeats": repeat_results},
    }
    with (out / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"rr": rr_overall, "wob": wob_summary}, indent=2))


if __name__ == "__main__":
    main()
