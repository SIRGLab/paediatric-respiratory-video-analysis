#!/usr/bin/env python3
"""Compare WoB-only and RR-guided adapters on fused frozen representations.

For each outer fold, four inner models produce out-of-fold training
probabilities and an ensemble prediction for the untouched outer test set.
This supplies a leakage-safe threshold and avoids choosing a lucky validation
fold. The RR-guided condition differs only by its auxiliary loss.
"""

import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "outputs" / "multitask_adapter"
SEED = 20260829
# Fixed scale-balancing choice, not selected through a tuning grid. Because RR
# is standardised within each inner training fold, its initial MSE is about 1;
# 0.5 keeps the auxiliary task influential without dominating weighted BCE.
RR_LOSS_WEIGHT = 0.5
CONDITIONS = {"wob_only": 0.0, "rr_guided": RR_LOSS_WEIGHT}


class Adapter(torch.nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.shared = torch.nn.Sequential(
            torch.nn.Linear(inputs, 64), torch.nn.LayerNorm(64),
            torch.nn.GELU(), torch.nn.Dropout(0.35),
            torch.nn.Linear(64, 32), torch.nn.GELU(),
        )
        self.wob = torch.nn.Linear(32, 1)
        self.rr = torch.nn.Linear(32, 1)

    def forward(self, x):
        hidden = self.shared(x)
        return self.wob(hidden).squeeze(1), self.rr(hidden).squeeze(1)


def set_seed(seed):
    seed = int(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def preprocess(fit, validation, test):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    fit_scaled = scaler.fit_transform(imputer.fit_transform(fit))
    validation_scaled = scaler.transform(imputer.transform(validation))
    test_scaled = scaler.transform(imputer.transform(test))
    components = min(96, fit_scaled.shape[0] - 1, fit_scaled.shape[1])
    pca = PCA(n_components=components, svd_solver="randomized", random_state=SEED)
    return pca.fit_transform(fit_scaled), pca.transform(validation_scaled), pca.transform(test_scaled)


def train_one(x_fit, y_fit, rr_fit, x_validation, y_validation, rr_validation, rr_weight, seed, device):
    set_seed(seed)
    rr_mean, rr_std = float(np.mean(rr_fit)), float(np.std(rr_fit) + 1e-6)
    tensors = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in (x_fit, x_validation)]
    xf, xv = tensors
    yf = torch.as_tensor(y_fit, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_validation, dtype=torch.float32, device=device)
    rf = torch.as_tensor((rr_fit - rr_mean) / rr_std, dtype=torch.float32, device=device)
    rv = torch.as_tensor((rr_validation - rr_mean) / rr_std, dtype=torch.float32, device=device)
    model = Adapter(x_fit.shape[1]).to(device)
    positive = max(1.0, float(np.sum(y_fit == 0) / max(1, np.sum(y_fit == 1))))
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
    best_state, best_loss, stale = None, float("inf"), 0
    batch_size = 64
    generator = torch.Generator().manual_seed(int(seed))
    for epoch in range(180):
        model.train()
        order = torch.randperm(len(xf), generator=generator, device="cpu").to(device)
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            wob_logit, rr_prediction = model(xf[index])
            loss = bce(wob_logit, yf[index]) + rr_weight * torch.mean((rr_prediction - rf[index]) ** 2)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            wob_logit, rr_prediction = model(xv)
            validation_loss = bce(wob_logit, yv) + rr_weight * torch.mean((rr_prediction - rv) ** 2)
        value = float(validation_loss)
        if value < best_loss - 1e-4:
            best_loss, stale = value, 0
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 20:
                break
    model.load_state_dict(best_state)
    return model, rr_mean, rr_std


def predict(model, x, rr_mean, rr_std, device):
    model.eval()
    with torch.inference_mode():
        wob, rr = model(torch.as_tensor(x, dtype=torch.float32, device=device))
    return torch.sigmoid(wob).cpu().numpy(), rr.cpu().numpy() * rr_std + rr_mean


def choose_threshold(y, probability):
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    scores = np.asarray([balanced_accuracy_score(y, probability >= threshold) for threshold in candidates])
    return float(candidates[np.flatnonzero(scores == scores.max())[0]])


def metrics(y, probability, prediction):
    y = np.asarray(y, int); probability = np.asarray(probability); prediction = np.asarray(prediction, int)
    tp = np.sum((y == 1) & (prediction == 1)); fn = np.sum((y == 1) & (prediction == 0))
    tn = np.sum((y == 0) & (prediction == 0)); fp = np.sum((y == 0) & (prediction == 1))
    return {
        "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, probability)), "pr_auc": float(average_precision_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    optical = pd.read_csv(DERIVED / "optical_flow_features.csv", dtype={"child_id": str})
    frozen = pd.read_csv(DERIVED / "r3d18_frozen_features.csv", dtype={"child_id": str})
    data = cohort.merge(optical, on="child_id", validate="one_to_one").merge(frozen, on="child_id", validate="one_to_one").set_index("child_id", drop=False)
    optical_features = [c for c in optical if c not in {"child_id", "feature_version"}]
    frozen_features = [c for c in frozen if c.startswith("r3d_")]
    features = optical_features + frozen_features
    outer = pd.read_csv(DERIVED / "splits" / "wob_outer.csv", dtype={"child_id": str})
    inner = pd.read_csv(DERIVED / "splits" / "wob_inner.csv", dtype={"child_id": str})
    prediction_rows, fold_rows = [], []

    for repeat in sorted(outer.repeat.unique()):
        for outer_fold in sorted(outer.loc[outer.repeat == repeat, "outer_fold"].unique()):
            outer_assignment = outer[(outer.repeat == repeat) & (outer.outer_fold == outer_fold)]
            test_ids = outer_assignment.loc[outer_assignment.partition == "test", "child_id"].tolist()
            nested = inner[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
            for condition, rr_weight in CONDITIONS.items():
                inner_y, inner_probability = [], []
                test_probabilities, test_rr = [], []
                for inner_fold in sorted(nested.inner_fold.unique()):
                    assignment = nested[nested.inner_fold == inner_fold]
                    fit_ids = assignment.loc[assignment.partition == "fit", "child_id"].tolist()
                    validation_ids = assignment.loc[assignment.partition == "validation", "child_id"].tolist()
                    x_fit, x_validation, x_test = preprocess(data.loc[fit_ids, features], data.loc[validation_ids, features], data.loc[test_ids, features])
                    model, rr_mean, rr_std = train_one(
                        x_fit, data.loc[fit_ids, "wob_binary"].to_numpy(int), data.loc[fit_ids, "respiratory_rate"].to_numpy(float),
                        x_validation, data.loc[validation_ids, "wob_binary"].to_numpy(int), data.loc[validation_ids, "respiratory_rate"].to_numpy(float),
                        rr_weight, SEED + repeat * 1000 + outer_fold * 100 + inner_fold * 10 + int(rr_weight > 0), device,
                    )
                    validation_probability, _ = predict(model, x_validation, rr_mean, rr_std, device)
                    test_probability, rr_prediction = predict(model, x_test, rr_mean, rr_std, device)
                    inner_y.extend(data.loc[validation_ids, "wob_binary"].astype(int)); inner_probability.extend(validation_probability)
                    test_probabilities.append(test_probability); test_rr.append(rr_prediction)
                threshold = choose_threshold(np.asarray(inner_y), np.asarray(inner_probability))
                probability = np.mean(test_probabilities, axis=0); rr_prediction = np.mean(test_rr, axis=0)
                actual = data.loc[test_ids, "wob_binary"].to_numpy(int); predicted = (probability >= threshold).astype(int)
                fold_metric = metrics(actual, probability, predicted)
                fold_metric.update({"condition": condition, "repeat": int(repeat), "outer_fold": int(outer_fold), "threshold": threshold})
                fold_rows.append(fold_metric)
                for child_id, target, estimate, decision, rr_estimate in zip(test_ids, actual, probability, predicted, rr_prediction):
                    prediction_rows.append({
                        "condition": condition, "repeat": int(repeat), "outer_fold": int(outer_fold), "child_id": child_id,
                        "actual_wob": int(target), "probability_wob": float(estimate), "threshold": threshold,
                        "predicted_wob": int(decision), "actual_rr": float(data.loc[child_id, "respiratory_rate"]),
                        "auxiliary_rr_prediction": float(rr_estimate),
                    })
                print(f"{condition} repeat {repeat} fold {outer_fold}: AUC={fold_metric['roc_auc']:.3f} BA={fold_metric['balanced_accuracy']:.3f}", flush=True)

    for filename, rows in (("predictions.csv", prediction_rows), ("fold_metrics.csv", fold_rows)):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    frame = pd.DataFrame(prediction_rows)
    summary = {}
    for condition in CONDITIONS:
        repeat_metrics = []
        for repeat in sorted(frame.repeat.unique()):
            subset = frame[(frame.condition == condition) & (frame.repeat == repeat)]
            row = metrics(subset.actual_wob, subset.probability_wob, subset.predicted_wob)
            row["auxiliary_rr_mae"] = float(np.mean(np.abs(subset.auxiliary_rr_prediction - subset.actual_rr)))
            repeat_metrics.append(row)
        names = list(repeat_metrics[0])
        summary[condition] = {name: {"mean": float(np.mean([r[name] for r in repeat_metrics])), "std": float(np.std([r[name] for r in repeat_metrics], ddof=1))} for name in names}
    with (OUT / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2); handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
