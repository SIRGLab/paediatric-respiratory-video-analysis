#!/usr/bin/env python3
"""Paired full-cohort comparison for dense whole-video MIL."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "dense_whole_video_mil"
SEED, BOOTSTRAPS = 20260829, 2000


def load(path, condition=None):
    frame = pd.read_csv(ROOT / path, dtype={"child_id": str})
    if condition is not None: frame = frame[frame.condition == condition]
    if len(frame) != 3320 or frame.duplicated(["repeat", "child_id"]).any(): raise AssertionError(path)
    return frame.sort_values(["repeat", "child_id"]).reset_index(drop=True)


def metric(y, p, d):
    return {"roc_auc": roc_auc_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, d)}


def compare(candidate, reference):
    repeats = sorted(candidate.repeat.unique()); children = candidate[candidate.repeat == repeats[0]][["child_id", "actual_wob"]].sort_values("child_id")
    y = children.actual_wob.to_numpy(int); matrices = {}
    for name, frame in (("candidate", candidate), ("reference", reference)):
        matrices[name] = {}
        for repeat in repeats:
            subset = frame[frame.repeat == repeat].sort_values("child_id")
            if not np.array_equal(subset.child_id, children.child_id): raise AssertionError("child mismatch")
            matrices[name][repeat] = (subset.probability_wob.to_numpy(float), subset.predicted_wob.to_numpy(int))
    names = ("roc_auc", "balanced_accuracy"); point = {}
    for metric_name in names:
        point[metric_name] = float(np.mean([
            metric(y, *matrices["candidate"][repeat])[metric_name] - metric(y, *matrices["reference"][repeat])[metric_name]
            for repeat in repeats
        ]))
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0); rng = np.random.default_rng(SEED); samples = {name: [] for name in names}
    for _ in range(BOOTSTRAPS):
        index = np.r_[rng.choice(positive, len(positive), replace=True), rng.choice(negative, len(negative), replace=True)]
        for metric_name in names:
            samples[metric_name].append(np.mean([
                metric(y[index], matrices["candidate"][repeat][0][index], matrices["candidate"][repeat][1][index])[metric_name]
                - metric(y[index], matrices["reference"][repeat][0][index], matrices["reference"][repeat][1][index])[metric_name]
                for repeat in repeats
            ]))
    return {name: {"difference": point[name], "ci_low": float(np.percentile(samples[name], 2.5)), "ci_high": float(np.percentile(samples[name], 97.5))} for name in names}


def majority(frame):
    result = frame.groupby("child_id").agg(actual_wob=("actual_wob", "first"), probability=("probability_wob", "mean"), positive_vote=("predicted_wob", "mean")).reset_index()
    result["decision"] = (result.positive_vote >= 0.5).astype(int); result["correct"] = result.decision == result.actual_wob
    return result


def main():
    dense = load("outputs/dense_whole_video_mil/predictions.csv")
    locked = load("outputs/temporal_adapter/predictions.csv", "temporal_rr_guided")
    sparse = load("outputs/clip_mil/predictions.csv")
    comparisons = {"versus_locked_temporal_rr_guided": compare(dense, locked), "versus_sparse_clip_mil": compare(dense, sparse)}
    dense_m, locked_m, sparse_m = majority(dense), majority(locked), majority(sparse)
    transitions = dense_m[["child_id", "actual_wob", "correct"]].rename(columns={"correct": "dense_correct"}).merge(
        locked_m[["child_id", "correct"]].rename(columns={"correct": "locked_correct"}), on="child_id"
    ).merge(sparse_m[["child_id", "correct"]].rename(columns={"correct": "sparse_correct"}), on="child_id")
    transition_counts = transitions.groupby(["locked_correct", "dense_correct"]).size().rename("children").reset_index()
    transition_counts.to_csv(OUT / "dense_vs_locked_child_transitions.csv", index=False)
    report = {
        "paired_2000_child_bootstrap": comparisons,
        "majority_vote_diagnostic": {
            "dense_correct": int(dense_m.correct.sum()), "locked_correct": int(locked_m.correct.sum()), "sparse_clip_correct": int(sparse_m.correct.sum()),
            "dense_rescued_locked_errors": int((~transitions.locked_correct & transitions.dense_correct).sum()),
            "dense_lost_locked_correct_cases": int((transitions.locked_correct & ~transitions.dense_correct).sum()),
        },
    }
    with (OUT / "comparison.json").open("w") as handle: json.dump(report, handle, indent=2); handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
