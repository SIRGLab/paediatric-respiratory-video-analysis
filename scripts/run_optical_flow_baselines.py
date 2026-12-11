#!/usr/bin/env python3
"""Run leakage-safe optical-flow RR and WoB baselines."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import model_checkpoints
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "outputs" / "optical_flow_baseline"
SEED = 20260829


def load():
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    features = pd.read_csv(DERIVED / "optical_flow_features.csv", dtype={"child_id": str})
    data = cohort.merge(features, on="child_id", validate="one_to_one")
    feature_columns = [
        column for column in features.columns
        if column not in {
            "child_id", "feature_version", "decoded_frames", "expected_frames",
            "sampled_frames", "source_fps", "effective_fps", "decode_fraction",
        }
    ]
    return data, feature_columns


def rr_metrics(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    difference = prediction - y
    return {
        "n": len(y),
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(mean_squared_error(y, prediction, squared=False)),
        "pearson_r": float(pearsonr(y, prediction).statistic),
        "spearman_r": float(spearmanr(y, prediction).statistic),
        "bland_altman_bias": float(np.mean(difference)),
        "bland_altman_lower": float(np.mean(difference) - 1.96 * np.std(difference, ddof=1)),
        "bland_altman_upper": float(np.mean(difference) + 1.96 * np.std(difference, ddof=1)),
    }


def wob_metrics(y, probability, threshold=0.5):
    y, probability = np.asarray(y, dtype=int), np.asarray(probability, dtype=float)
    prediction = (probability >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (prediction == 1)))
    tn = int(np.sum((y == 0) & (prediction == 0)))
    fp = int(np.sum((y == 0) & (prediction == 1)))
    fn = int(np.sum((y == 1) & (prediction == 0)))
    return {
        "n": len(y), "positive": int(y.sum()),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def write_predictions(path, rows):
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_rr(data, feature_columns, save_checkpoints=False, out=None):
    out = OUT if out is None else out
    y = data["respiratory_rate"].to_numpy(float)
    direct_columns = [
        "chest_vertical_peak_bpm", "abdomen_vertical_peak_bpm",
        "chest_motion_peak_bpm", "abdomen_motion_peak_bpm", "residual_motion_peak_bpm",
    ]
    direct = {column: rr_metrics(y, data[column].to_numpy(float)) for column in direct_columns}
    predictions = []
    fold_metrics = {}
    for facility in sorted(data["facility_code"].unique()):
        train = data["facility_code"] != facility
        test = ~train
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=500, min_samples_leaf=4, max_features=0.6,
                n_jobs=-1, random_state=SEED + int(facility),
            ),
        )
        model.fit(data.loc[train, feature_columns], y[train])
        if save_checkpoints:
            model_checkpoints.save(out / "checkpoints", f"facility-{facility}.joblib", model)
        estimate = model.predict(data.loc[test, feature_columns])
        fold_metrics[str(int(facility))] = rr_metrics(y[test], estimate)
        for child_id, actual, predicted in zip(data.loc[test, "child_id"], y[test], estimate):
            predictions.append({
                "child_id": child_id, "held_out_facility": int(facility),
                "actual_rr": actual, "predicted_rr": float(predicted),
            })
    ordered = pd.DataFrame(predictions).sort_values("child_id")
    overall = rr_metrics(ordered["actual_rr"], ordered["predicted_rr"])
    write_predictions(out / "rr_predictions.csv", predictions)
    return {"direct_spectral": direct, "lofo_random_forest": {"overall": overall, "facilities": fold_metrics}}


def classifier(parameters, seed):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample", n_jobs=-1,
            random_state=seed, max_features="sqrt", **parameters,
        ),
    )


def run_wob(data, feature_columns, *, derived=DERIVED, out=OUT, repeats=None):
    outer = pd.read_csv(derived / "splits" / "wob_outer.csv", dtype={"child_id": str})
    inner = pd.read_csv(derived / "splits" / "wob_inner.csv", dtype={"child_id": str})
    indexed = data.set_index("child_id", drop=False)
    grid = [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth in (3, 6, None) for leaf in (3, 8)
    ]
    prediction_rows = []
    fold_results = []
    for repeat in sorted(outer["repeat"].unique()) if repeats is None else repeats:
        for outer_fold in sorted(outer.loc[outer["repeat"] == repeat, "outer_fold"].unique()):
            assignment = outer[(outer["repeat"] == repeat) & (outer["outer_fold"] == outer_fold)]
            train_ids = assignment.loc[assignment["partition"] == "train", "child_id"].tolist()
            test_ids = assignment.loc[assignment["partition"] == "test", "child_id"].tolist()
            inner_assignment = inner[(inner["repeat"] == repeat) & (inner["outer_fold"] == outer_fold)]
            scores = []
            for parameter_index, parameters in enumerate(grid):
                validation_scores = []
                for inner_fold in sorted(inner_assignment["inner_fold"].unique()):
                    fold = inner_assignment[inner_assignment["inner_fold"] == inner_fold]
                    fit_ids = fold.loc[fold["partition"] == "fit", "child_id"].tolist()
                    validation_ids = fold.loc[fold["partition"] == "validation", "child_id"].tolist()
                    model = classifier(parameters, SEED + repeat * 1000 + outer_fold * 100 + inner_fold * 10 + parameter_index)
                    model.fit(indexed.loc[fit_ids, feature_columns], indexed.loc[fit_ids, "wob_binary"])
                    probability = model.predict_proba(indexed.loc[validation_ids, feature_columns])[:, 1]
                    validation_scores.append(roc_auc_score(indexed.loc[validation_ids, "wob_binary"], probability))
                scores.append(float(np.mean(validation_scores)))
            best_index = int(np.argmax(scores))
            best = grid[best_index]
            model = classifier(best, SEED + repeat * 100 + outer_fold)
            model.fit(indexed.loc[train_ids, feature_columns], indexed.loc[train_ids, "wob_binary"])
            probability = model.predict_proba(indexed.loc[test_ids, feature_columns])[:, 1]
            actual = indexed.loc[test_ids, "wob_binary"].to_numpy(int)
            metrics = wob_metrics(actual, probability)
            metrics.update({
                "repeat": int(repeat), "outer_fold": int(outer_fold),
                "best_max_depth": best["max_depth"], "best_min_samples_leaf": best["min_samples_leaf"],
                "inner_roc_auc": scores[best_index],
            })
            fold_results.append(metrics)
            for child_id, target, estimate in zip(test_ids, actual, probability):
                prediction_rows.append({
                    "repeat": int(repeat), "outer_fold": int(outer_fold), "child_id": child_id,
                    "actual_wob": int(target), "probability_wob": float(estimate),
                })
            print(f"WoB repeat {repeat} fold {outer_fold}: AUC={metrics['roc_auc']:.3f} PR={metrics['pr_auc']:.3f}", flush=True)
    write_predictions(out / "wob_predictions.csv", prediction_rows)
    write_predictions(out / "wob_fold_metrics.csv", fold_results)
    metric_names = ["sensitivity", "specificity", "balanced_accuracy", "roc_auc", "pr_auc", "brier"]
    aggregate = {}
    for name in metric_names:
        values = np.array([row[name] for row in fold_results], dtype=float)
        aggregate[name] = {"mean": float(np.mean(values)), "std_across_folds": float(np.std(values, ddof=1))}
    # Pool each repeat's disjoint outer predictions, then describe repeat variability.
    repeat_metrics = []
    for repeat in sorted({row["repeat"] for row in prediction_rows}):
        subset = [row for row in prediction_rows if row["repeat"] == repeat]
        repeat_metrics.append(wob_metrics([row["actual_wob"] for row in subset], [row["probability_wob"] for row in subset]))
    aggregate["pooled_by_repeat"] = {
        name: {"mean": float(np.mean([row[name] for row in repeat_metrics])), "std": float(np.std([row[name] for row in repeat_metrics], ddof=1)) if len(repeat_metrics) > 1 else None}
        for name in metric_names
    }
    return {"aggregate": aggregate, "folds": fold_results, "repeat_metrics": repeat_metrics}


def main(save_checkpoints=False):
    OUT.mkdir(parents=True, exist_ok=True)
    data, feature_columns = load()
    if len(data) != 332:
        raise AssertionError(f"Expected 332 merged rows, got {len(data)}")
    results = {
        "feature_count": len(feature_columns),
        "rr": run_rr(data, feature_columns, save_checkpoints),
        "wob": run_wob(data, feature_columns),
    }
    with (OUT / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, allow_nan=True)
        handle.write("\n")
    print(json.dumps({
        "rr_lofo": results["rr"]["lofo_random_forest"]["overall"],
        "wob_pooled": results["wob"]["aggregate"]["pooled_by_repeat"],
    }, indent=2))


if __name__ == "__main__":
    main(model_checkpoints.save_option())
