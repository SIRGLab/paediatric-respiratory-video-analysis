#!/usr/bin/env python3
"""Bootstrap the extended video-only experiments against the locked model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analyze_and_report import bootstrap_repeated_classification, stratified_bootstrap_indices


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "paper" / "tables"
SEED = 20260829
BOOTSTRAPS = 2000


def load(path, condition_column=None, condition=None):
    frame = pd.read_csv(ROOT / path, dtype={"child_id": str})
    if condition_column:
        frame = frame[frame[condition_column] == condition].copy()
    required = {"repeat", "child_id", "actual_wob", "probability_wob", "predicted_wob"}
    if not required.issubset(frame):
        raise AssertionError(f"{path} lacks {required - set(frame.columns)}")
    if len(frame) != 3320 or frame.duplicated(["repeat", "child_id"]).any():
        raise AssertionError(f"{path}: expected one prediction per child in each of ten repeats")
    return frame.sort_values(["repeat", "child_id"]).reset_index(drop=True)


def paired_auc(model, reference, rng=None):
    repeats = sorted(model.repeat.unique())
    children = reference[reference.repeat == repeats[0]][["child_id", "actual_wob"]].sort_values("child_id")
    y = children.actual_wob.to_numpy(int)
    model_probabilities, reference_probabilities = {}, {}
    for repeat in repeats:
        left = model[model.repeat == repeat].sort_values("child_id")
        right = reference[reference.repeat == repeat].sort_values("child_id")
        if not np.array_equal(left.child_id.to_numpy(), children.child_id.to_numpy()) or not np.array_equal(
            right.child_id.to_numpy(), children.child_id.to_numpy()
        ):
            raise AssertionError("Models do not contain identical child/repeat predictions")
        model_probabilities[repeat] = left.probability_wob.to_numpy(float)
        reference_probabilities[repeat] = right.probability_wob.to_numpy(float)
    point = float(np.mean([
        roc_auc_score(y, model_probabilities[repeat]) - roc_auc_score(y, reference_probabilities[repeat])
        for repeat in repeats
    ]))
    if rng is None:
        rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(BOOTSTRAPS):
        index = stratified_bootstrap_indices(y, rng)
        samples.append(np.mean([
            roc_auc_score(y[index], model_probabilities[repeat][index])
            - roc_auc_score(y[index], reference_probabilities[repeat][index])
            for repeat in repeats
        ]))
    return point, float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def main(public_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    models = {
        "Locked temporal RR-guided": load(
            "outputs/temporal_adapter/predictions.csv", "condition", "temporal_rr_guided"
        ),
        "Frozen VideoMAE-base": load("outputs/frozen_videomae_baseline/wob_predictions.csv"),
        "Anatomy-normalized zones": load(
            "outputs/torso_zone_ablations/predictions.csv", "feature_set", "torso_zones"
        ),
        "Optical plus anatomy-normalized zones": load(
            "outputs/torso_zone_ablations/predictions.csv", "feature_set", "optical_plus_torso"
        ),
    }
    if not public_only:
        models["Sign-guided quality-aware MIL"] = load("outputs/sign_guided_mil/predictions.csv")
    rows = []
    for name, frame in models.items():
        result = bootstrap_repeated_classification(frame, n=BOOTSTRAPS)
        row = {"model": name}
        for metric, values in result.items():
            row[f"{metric}_estimate"] = values["estimate"]
            row[f"{metric}_ci_low"] = values["ci_low"]
            row[f"{metric}_ci_high"] = values["ci_high"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "extended_video_results.csv", index=False)

    reference = models["Locked temporal RR-guided"]
    paired = []
    for name, frame in models.items():
        if name == "Locked temporal RR-guided":
            continue
        estimate, low, high = paired_auc(frame, reference)
        paired.append({"model": name, "reference": "Locked temporal RR-guided", "auc_difference": estimate, "ci_low": low, "ci_high": high})
    pd.DataFrame(paired).to_csv(OUT / "extended_video_paired_auc.csv", index=False)

    rr_rows = []
    for name, path in {
        "Optical flow RF": "outputs/optical_flow_baseline/rr_predictions.csv",
        "Frozen R3D linear": "outputs/frozen_r3d18_baseline/rr_predictions.csv",
        "Frozen VideoMAE-base": "outputs/frozen_videomae_baseline/rr_predictions.csv",
    }.items():
        frame = pd.read_csv(ROOT / path)
        error = frame.predicted_rr - frame.actual_rr
        rr_rows.append({
            "model": name,
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "bias": float(np.mean(error)),
        })
    pd.DataFrame(rr_rows).to_csv(OUT / "extended_rr_results.csv", index=False)
    print(pd.DataFrame(rows)[["model", "balanced_accuracy_estimate", "roc_auc_estimate"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-only", action="store_true")
    main(parser.parse_args().public_only)
