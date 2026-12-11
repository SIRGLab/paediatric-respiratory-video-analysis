#!/usr/bin/env python3
"""Weakly supervised clip evidence with child-disjoint nested evaluation.

Whole-video labels supervise 12 clips per child. The resulting clip probability
is a candidate evidence score, not a validated clinical-event localization.
Pooling and the decision threshold are selected using inner folds only.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
CACHE = ROOT / "artifacts" / "features" / "r3d18_frozen_v1"
OUT = ROOT / "outputs" / "clip_mil"
SEED = 20260829
POOLING = ("mean", "top3", "max")


def classifier(seed):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SGDClassifier(
            loss="log_loss", alpha=1e-3, class_weight="balanced", max_iter=2000,
            tol=1e-4, random_state=seed, average=True,
        ),
    )


def flatten(sequences, labels):
    return sequences.reshape(-1, sequences.shape[-1]), np.repeat(labels, sequences.shape[1])


def pool(probability, method):
    if method == "mean":
        return probability.mean(axis=1)
    if method == "max":
        return probability.max(axis=1)
    return np.sort(probability, axis=1)[:, -3:].mean(axis=1)


def threshold(y, probability):
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    scores = [balanced_accuracy_score(y, probability >= cutoff) for cutoff in candidates]
    return float(candidates[int(np.argmax(scores))])


def metrics(y, probability, decision):
    y = np.asarray(y, int); decision = np.asarray(decision, int)
    sensitivity = float(np.mean(decision[y == 1] == 1)); specificity = float(np.mean(decision[y == 0] == 0))
    return {
        "sensitivity": sensitivity, "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str}).set_index("child_id", drop=False)
    child_ids = cohort.child_id.tolist()
    sequences = {child: np.load(CACHE / f"{child}.npz")["sequence"].astype(np.float32) for child in child_ids}
    outer = pd.read_csv(DERIVED / "splits" / "wob_outer.csv", dtype={"child_id": str})
    inner = pd.read_csv(DERIVED / "splits" / "wob_inner.csv", dtype={"child_id": str})
    video_rows, clip_rows = [], []

    for repeat in sorted(outer.repeat.unique()):
        for outer_fold in sorted(outer.loc[outer.repeat == repeat, "outer_fold"].unique()):
            assignment = outer[(outer.repeat == repeat) & (outer.outer_fold == outer_fold)]
            train_ids = assignment.loc[assignment.partition == "train", "child_id"].tolist()
            test_ids = assignment.loc[assignment.partition == "test", "child_id"].tolist()
            nested = inner[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
            validation_y, validation_clip = [], []
            for inner_fold in sorted(nested.inner_fold.unique()):
                inner_assignment = nested[nested.inner_fold == inner_fold]
                fit_ids = inner_assignment.loc[inner_assignment.partition == "fit", "child_id"].tolist()
                validation_ids = inner_assignment.loc[inner_assignment.partition == "validation", "child_id"].tolist()
                fit_sequence = np.stack([sequences[child] for child in fit_ids])
                fit_y = cohort.loc[fit_ids, "wob_binary"].to_numpy(int)
                x, y = flatten(fit_sequence, fit_y)
                fitted = classifier(SEED + repeat * 100 + outer_fold * 10 + inner_fold).fit(x, y)
                validation_sequence = np.stack([sequences[child] for child in validation_ids])
                validation_clip.extend(fitted.predict_proba(validation_sequence.reshape(-1, 512))[:, 1].reshape(-1, 12))
                validation_y.extend(cohort.loc[validation_ids, "wob_binary"].astype(int))
            validation_y = np.asarray(validation_y, int); validation_clip = np.asarray(validation_clip)
            candidates = []
            for method in POOLING:
                probability = pool(validation_clip, method); cutoff = threshold(validation_y, probability)
                candidates.append((balanced_accuracy_score(validation_y, probability >= cutoff), method, cutoff))
            _, method, cutoff = max(candidates)

            train_sequence = np.stack([sequences[child] for child in train_ids]); train_y = cohort.loc[train_ids, "wob_binary"].to_numpy(int)
            x, y = flatten(train_sequence, train_y)
            fitted = classifier(SEED + 10000 + repeat * 10 + outer_fold).fit(x, y)
            test_sequence = np.stack([sequences[child] for child in test_ids])
            clip_probability = fitted.predict_proba(test_sequence.reshape(-1, 512))[:, 1].reshape(-1, 12)
            probability = pool(clip_probability, method); decision = (probability >= cutoff).astype(int)
            actual = cohort.loc[test_ids, "wob_binary"].to_numpy(int)
            for index, (child, target, p, d) in enumerate(zip(test_ids, actual, probability, decision)):
                video_rows.append({"repeat": repeat, "outer_fold": outer_fold, "child_id": child, "actual_wob": int(target), "probability_wob": float(p), "threshold": cutoff, "predicted_wob": int(d), "pooling": method})
                duration = float(cohort.loc[child, "actual_duration_seconds"])
                span = min(2.44, duration)
                starts = np.linspace(0, max(0, duration - span), 12)
                for clip_index, clip_p in enumerate(clip_probability[index]):
                    clip_rows.append({"repeat": repeat, "outer_fold": outer_fold, "child_id": child, "actual_wob": int(target), "clip_index": clip_index, "start_second": float(starts[clip_index]), "end_second": float(starts[clip_index] + span), "clip_evidence_probability": float(clip_p)})
            print(repeat, outer_fold, method, f"BA={metrics(actual, probability, decision)['balanced_accuracy']:.3f}", flush=True)

    for filename, rows in (("predictions.csv", video_rows), ("clip_evidence.csv", clip_rows)):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    frame = pd.DataFrame(video_rows); repeat_metrics = [metrics(group.actual_wob, group.probability_wob, group.predicted_wob) for _, group in frame.groupby("repeat")]
    summary = {key: {"mean": float(np.mean([row[key] for row in repeat_metrics])), "std": float(np.std([row[key] for row in repeat_metrics], ddof=1))} for key in repeat_metrics[0]}
    with (OUT / "metrics.json").open("w") as handle:
        json.dump(summary, handle, indent=2); handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
