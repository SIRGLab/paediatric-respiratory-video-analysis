#!/usr/bin/env python3
"""Fit the optical forest comparator for held-facility respiratory rate."""

import csv
from pathlib import Path

import model_checkpoints
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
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


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    data,columns=load()
    if len(data)!=332: raise ValueError("Expected the 332-child cohort")
    run_rr(data,columns)
