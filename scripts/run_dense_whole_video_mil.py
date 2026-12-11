#!/usr/bin/env python3
"""Leakage-safe gap-free whole-video MIL using dense contiguous R3D windows.

Every source frame belongs to at least one 16-frame window. Pooling, calibration,
and thresholds are selected on inner-fold held-out children only. The full cohort
is evaluated; the preselected false-case cohort is reported only diagnostically.
"""

from dense_case_selection import select_cases

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
CACHE = ROOT / "artifacts" / "features" / "r3d18_dense_contiguous_v1"
OUT = ROOT / "outputs" / "dense_whole_video_mil"
SEED = 20260829
POOLING = ("mean", "top25pct", "top10pct", "max")


def classifier(seed):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        SGDClassifier(loss="log_loss", alpha=1e-3, class_weight="balanced", max_iter=2000, tol=1e-4, random_state=seed, average=True),
    )


def flatten(ids, sequences, labels):
    arrays = [sequences[child] for child in ids]
    return np.concatenate(arrays), np.concatenate([np.full(len(array), labels.loc[child], dtype=int) for child, array in zip(ids, arrays)])


def pool_one(probability, method):
    probability = np.asarray(probability, float)
    if method == "mean": return float(probability.mean())
    if method == "max": return float(probability.max())
    fraction = 0.25 if method == "top25pct" else 0.10
    count = max(1, int(np.ceil(len(probability) * fraction)))
    return float(np.partition(probability, len(probability) - count)[-count:].mean())


def threshold(y, probability):
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    scores = np.asarray([balanced_accuracy_score(y, probability >= cutoff) for cutoff in candidates])
    return float(candidates[np.flatnonzero(scores == scores.max())[0]])


def fit_calibrator(y, probability):
    p = np.clip(np.asarray(probability, float), 1e-5, 1 - 1e-5); logits = np.log(p / (1 - p)).reshape(-1, 1)
    return LogisticRegression(C=1.0, solver="lbfgs").fit(logits, np.asarray(y, int))


def calibrate(model, probability):
    p = np.clip(np.asarray(probability, float), 1e-5, 1 - 1e-5); logits = np.log(p / (1 - p)).reshape(-1, 1)
    return model.predict_proba(logits)[:, 1]


def metrics(y, probability, decision):
    y, probability, decision = np.asarray(y, int), np.asarray(probability, float), np.asarray(decision, int)
    tp = np.sum((y == 1) & (decision == 1)); fn = np.sum((y == 1) & (decision == 0))
    tn = np.sum((y == 0) & (decision == 0)); fp = np.sum((y == 0) & (decision == 1))
    return {
        "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float((tp / (tp + fn) + tn / (tn + fp)) / 2),
        "roc_auc": float(roc_auc_score(y, probability)), "pr_auc": float(average_precision_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str}).set_index("child_id", drop=False)
    labels = cohort.wob_binary.astype(int); sequences, timing = {}, {}
    for child in cohort.child_id:
        with np.load(CACHE / f"{child}.npz") as payload:
            sequences[child] = payload["sequence"].astype(np.float32)
            timing[child] = (payload["start_seconds"].astype(float), payload["end_seconds"].astype(float))
            if float(payload["frame_coverage"]) != 1.0: raise AssertionError(f"Incomplete frame coverage for {child}")
    outer = pd.read_csv(DERIVED / "splits" / "wob_outer.csv", dtype={"child_id": str})
    inner = pd.read_csv(DERIVED / "splits" / "wob_inner.csv", dtype={"child_id": str})
    predictions, folds = [], []
    raw_window_path = OUT / "dense_window_evidence.csv"
    with raw_window_path.open("w", newline="", encoding="utf-8") as window_handle:
        window_writer = csv.DictWriter(window_handle, fieldnames=["repeat", "outer_fold", "child_id", "actual_wob", "window_index", "start_second", "end_second", "window_probability"])
        window_writer.writeheader()
        for repeat in sorted(outer.repeat.unique()):
            for outer_fold in sorted(outer.loc[outer.repeat == repeat, "outer_fold"].unique()):
                assignment = outer[(outer.repeat == repeat) & (outer.outer_fold == outer_fold)]
                train_ids = assignment.loc[assignment.partition == "train", "child_id"].tolist()
                test_ids = assignment.loc[assignment.partition == "test", "child_id"].tolist()
                nested = inner[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
                validation_y, validation_windows = [], []
                for inner_fold in sorted(nested.inner_fold.unique()):
                    split = nested[nested.inner_fold == inner_fold]
                    fit_ids = split.loc[split.partition == "fit", "child_id"].tolist()
                    validation_ids = split.loc[split.partition == "validation", "child_id"].tolist()
                    x, y = flatten(fit_ids, sequences, labels)
                    fitted = classifier(SEED + repeat * 100 + outer_fold * 10 + inner_fold).fit(x, y)
                    for child in validation_ids:
                        validation_y.append(int(labels.loc[child])); validation_windows.append(fitted.predict_proba(sequences[child])[:, 1])
                validation_y = np.asarray(validation_y, int)
                candidates = []
                for method in POOLING:
                    raw = np.asarray([pool_one(values, method) for values in validation_windows])
                    calibration = fit_calibrator(validation_y, raw); probability = calibrate(calibration, raw)
                    cutoff = threshold(validation_y, probability)
                    candidates.append({"method": method, "calibrator": calibration, "threshold": cutoff, "balanced_accuracy": balanced_accuracy_score(validation_y, probability >= cutoff)})
                chosen = candidates[int(np.argmax([item["balanced_accuracy"] for item in candidates]))]
                x, y = flatten(train_ids, sequences, labels)
                fitted = classifier(SEED + 10000 + repeat * 10 + outer_fold).fit(x, y)
                actual, raw_video, all_windows = [], [], []
                for child in test_ids:
                    values = fitted.predict_proba(sequences[child])[:, 1]; all_windows.append(values)
                    raw_video.append(pool_one(values, chosen["method"])); actual.append(int(labels.loc[child]))
                    starts, ends = timing[child]
                    for index, (start, end, value) in enumerate(zip(starts, ends, values)):
                        window_writer.writerow({"repeat": repeat, "outer_fold": outer_fold, "child_id": child, "actual_wob": int(labels.loc[child]), "window_index": index, "start_second": float(start), "end_second": float(end), "window_probability": float(value)})
                probability = calibrate(chosen["calibrator"], raw_video); decision = (probability >= chosen["threshold"]).astype(int)
                metric = metrics(actual, probability, decision); metric.update({"repeat": int(repeat), "outer_fold": int(outer_fold), "pooling": chosen["method"], "threshold": chosen["threshold"], "inner_balanced_accuracy": chosen["balanced_accuracy"]}); folds.append(metric)
                for child, target, raw, p, d in zip(test_ids, actual, raw_video, probability, decision):
                    predictions.append({"repeat": repeat, "outer_fold": outer_fold, "child_id": child, "actual_wob": target, "raw_probability_wob": raw, "probability_wob": float(p), "threshold": chosen["threshold"], "predicted_wob": int(d), "pooling": chosen["method"], "dense_windows": len(sequences[child])})
                print(f"repeat {repeat} fold {outer_fold}: {chosen['method']} AUC={metric['roc_auc']:.3f} BA={metric['balanced_accuracy']:.3f}", flush=True)
    prediction_frame = pd.DataFrame(predictions); prediction_frame.to_csv(OUT / "predictions.csv", index=False); pd.DataFrame(folds).to_csv(OUT / "fold_metrics.csv", index=False)
    repeat_metrics = [metrics(group.actual_wob, group.probability_wob, group.predicted_wob) for _, group in prediction_frame.groupby("repeat")]
    summary = {key: {"mean": float(np.mean([row[key] for row in repeat_metrics])), "std": float(np.std([row[key] for row in repeat_metrics], ddof=1))} for key in repeat_metrics[0]}

    # Diagnostic only: these cases were selected because both earlier models failed.
    selected = select_cases(OUT.parent)
    selected = selected[selected.case_type.isin(["FP", "FN"])]
    aggregated = prediction_frame.groupby("child_id").agg(actual_wob=("actual_wob", "first"), dense_probability_mean=("probability_wob", "mean"), dense_probability_sd=("probability_wob", "std"), dense_positive_vote_fraction=("predicted_wob", "mean")).reset_index()
    corrections = selected[["child_id", "case_type", "output_name", "clip_probability_wob", "sign_probability_wob"]].merge(aggregated, on="child_id", validate="one_to_one")
    corrections["dense_majority_decision"] = (corrections.dense_positive_vote_fraction >= 0.5).astype(int)
    corrections["corrected_by_dense"] = corrections.dense_majority_decision == corrections.actual_wob
    corrections.to_csv(OUT / "selected_false_case_corrections.csv", index=False)

    evidence = pd.read_csv(raw_window_path, dtype={"child_id": str})
    evidence.groupby(["child_id", "window_index", "start_second", "end_second"], as_index=False).window_probability.agg(["mean", "std"]).reset_index().rename(columns={"mean": "probability_mean_across_repeats", "std": "probability_sd_across_repeats"}).to_csv(OUT / "dense_evidence_summary.csv", index=False)
    report = {
        "coverage": {"source_frame_coverage": 1.0, "frames_per_window": 16, "start_stride_frames": 12, "median_windows_per_video": float(np.median([len(value) for value in sequences.values()]))},
        "full_cohort": summary,
        "selected_false_cases_diagnostic": {"n": int(len(corrections)), "corrected": int(corrections.corrected_by_dense.sum()), "still_incorrect": int((~corrections.corrected_by_dense).sum()), "warning": "Post-hoc diagnostic cohort; not an unbiased accuracy estimate."},
    }
    with (OUT / "metrics.json").open("w") as handle: json.dump(report, handle, indent=2); handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
