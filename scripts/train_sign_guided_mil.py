#!/usr/bin/env python3
"""Quality-aware temporal MIL with masked granular-sign and RR supervision."""

import csv
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
CACHE = ROOT / "artifacts" / "features" / "r3d18_frozen_v1"
OUT = ROOT / "outputs" / "sign_guided_mil"
SEED = 20260829
SIGN_COLUMNS = ["granular_binary_concern", "recession_significant", "breathing_pattern_significant"]
BASE_PHYSIOLOGY = [
    "chest_vertical_peak_bpm", "abdomen_vertical_peak_bpm", "chest_motion_peak_bpm", "abdomen_motion_peak_bpm",
    "residual_motion_peak_bpm", "chest_vertical_peak_prominence", "abdomen_vertical_peak_prominence",
    "chest_motion_peak_prominence", "abdomen_motion_peak_prominence", "chest_vertical_spectral_entropy",
    "abdomen_vertical_spectral_entropy", "chest_motion_spectral_entropy", "abdomen_motion_spectral_entropy",
    "chest_motion_mean", "chest_motion_std", "chest_motion_p90", "abdomen_motion_mean", "abdomen_motion_std",
    "abdomen_motion_p90", "camera_motion_mean", "camera_motion_std", "camera_motion_p90", "residual_motion_mean",
    "residual_motion_std", "residual_motion_p90", "brightness_mean", "brightness_std", "blur_mean", "blur_p10",
    "dark_fraction_mean", "saturation_fraction_mean", "chest_abdomen_corr", "chest_abdomen_absdiff_mean",
    "motion_contamination_ratio",
]
warnings.filterwarnings("ignore", message="enable_nested_tensor is True")


class SignGuidedMIL(torch.nn.Module):
    def __init__(self, physiology_inputs, clips=12):
        super().__init__()
        self.project = torch.nn.Sequential(torch.nn.Linear(512, 64), torch.nn.LayerNorm(64), torch.nn.GELU())
        self.position = torch.nn.Parameter(torch.zeros(1, clips, 64))
        layer = torch.nn.TransformerEncoderLayer(64, 4, 128, dropout=0.25, activation="gelu", batch_first=True, norm_first=True)
        self.temporal = torch.nn.TransformerEncoder(layer, 1)
        self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, 64))
        self.reconstruct = torch.nn.Linear(64, 512)
        self.attention = torch.nn.Linear(64, 1)
        self.clip_wob = torch.nn.Linear(64, 1)
        self.physiology = torch.nn.Sequential(torch.nn.Linear(physiology_inputs, 32), torch.nn.LayerNorm(32), torch.nn.GELU())
        self.shared = torch.nn.Sequential(torch.nn.Linear(96, 64), torch.nn.GELU(), torch.nn.Dropout(0.3))
        self.video_wob = torch.nn.Linear(64, 1)
        self.rr = torch.nn.Linear(64, 1)
        self.signs = torch.nn.Linear(64, len(SIGN_COLUMNS))

    def forward(self, sequence, physiology, mask=None):
        projected = self.project(sequence) + self.position
        if mask is not None:
            projected = torch.where(mask.unsqueeze(-1), self.mask_token + self.position, projected)
        encoded = self.temporal(projected)
        normalized = torch.nn.functional.normalize(encoded, dim=-1)
        centre = torch.nn.functional.normalize(encoded.mean(dim=1, keepdim=True), dim=-1)
        stability = (normalized * centre).sum(dim=-1)
        attention = torch.softmax(self.attention(encoded).squeeze(-1) + 2.0 * stability, dim=1)
        pooled = torch.sum(encoded * attention.unsqueeze(-1), dim=1)
        hidden = self.shared(torch.cat([pooled, self.physiology(physiology)], dim=1))
        clip_logits = self.clip_wob(encoded).squeeze(-1)
        wob = self.video_wob(hidden).squeeze(-1) + torch.sum(attention * clip_logits, dim=1)
        return wob, self.rr(hidden).squeeze(-1), self.signs(hidden), attention, clip_logits, stability, self.reconstruct(encoded)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def normalize(sf, sv, st, pf, pv, pt):
    mean = sf.mean(axis=(0, 1), keepdims=True); std = sf.std(axis=(0, 1), keepdims=True) + 1e-5
    sequences = [((x - mean) / std).astype(np.float32) for x in (sf, sv, st)]
    imputer = SimpleImputer(strategy="median"); scaler = StandardScaler()
    fit = scaler.fit_transform(imputer.fit_transform(pf)); validation = scaler.transform(imputer.transform(pv)); test = scaler.transform(imputer.transform(pt))
    return sequences + [fit.astype(np.float32), validation.astype(np.float32), test.astype(np.float32)]


def masked_sign_loss(logits, targets):
    total = logits.sum() * 0
    for column in range(targets.shape[1]):
        mask = torch.isfinite(targets[:, column])
        if mask.sum() < 2:
            continue
        y = targets[mask, column]; z = logits[mask, column]
        positives = torch.sum(y == 1); negatives = torch.sum(y == 0)
        weight = negatives / torch.clamp(positives, min=1)
        total = total + torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=weight)
    return total


def train_one(sf, pf, yf, rrf, signs_f, sv, pv, yv, rrv, signs_v, seed, device):
    seed = int(seed); seed_all(seed); rr_mean = float(rrf.mean()); rr_std = float(rrf.std() + 1e-6)
    tensors = [torch.as_tensor(x, device=device) for x in (sf, pf, sv, pv)]
    sf, pf, sv, pv = tensors
    yf = torch.as_tensor(yf, dtype=torch.float32, device=device); yv = torch.as_tensor(yv, dtype=torch.float32, device=device)
    rrf = torch.as_tensor((rrf - rr_mean) / rr_std, dtype=torch.float32, device=device); rrv = torch.as_tensor((rrv - rr_mean) / rr_std, dtype=torch.float32, device=device)
    signs_f = torch.as_tensor(signs_f, dtype=torch.float32, device=device); signs_v = torch.as_tensor(signs_v, dtype=torch.float32, device=device)
    model = SignGuidedMIL(pf.shape[1], sf.shape[1]).to(device)
    positive_weight = torch.sum(yf == 0) / torch.clamp(torch.sum(yf == 1), min=1)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-3)
    best = None; best_loss = float("inf"); stale = 0; generator = torch.Generator().manual_seed(seed)
    for _ in range(160):
        model.train(); order = torch.randperm(len(sf), generator=generator)
        for start in range(0, len(order), 64):
            index = order[start:start + 64].to(device)
            mask = torch.rand((len(index), sf.shape[1]), device=device) < 0.20
            wob, rr, signs, attention, _, _, reconstruction = model(sf[index], pf[index], mask)
            entropy = -torch.mean(torch.sum(attention * torch.log(attention + 1e-8), dim=1))
            reconstruction_loss = torch.mean((reconstruction[mask] - sf[index][mask]) ** 2)
            loss = bce(wob, yf[index]) + 0.25 * torch.mean((rr - rrf[index]) ** 2) + 0.15 * masked_sign_loss(signs, signs_f[index]) + 0.10 * reconstruction_loss - 0.005 * entropy
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            wob, rr, signs, _, _, _, _ = model(sv, pv)
            loss = bce(wob, yv) + 0.25 * torch.mean((rr - rrv) ** 2) + 0.15 * masked_sign_loss(signs, signs_v)
        value = float(loss)
        if value < best_loss - 1e-4:
            best_loss = value; stale = 0; best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 18: break
    model.load_state_dict(best)
    return model, rr_mean, rr_std


def predict(model, sequence, physiology, rr_mean, rr_std, device):
    model.eval()
    with torch.inference_mode():
        wob, rr, signs, attention, clip_logits, stability, _ = model(torch.as_tensor(sequence, device=device), torch.as_tensor(physiology, device=device))
    return (torch.sigmoid(wob).cpu().numpy(), rr.cpu().numpy() * rr_std + rr_mean, torch.sigmoid(signs).cpu().numpy(), attention.cpu().numpy(), torch.sigmoid(clip_logits).cpu().numpy(), stability.cpu().numpy())


def fit_calibrator(y, probability):
    p = np.clip(probability, 1e-5, 1 - 1e-5); x = np.log(p / (1 - p)).reshape(-1, 1)
    return LogisticRegression(C=1, solver="lbfgs").fit(x, y)


def calibrate(model, probability):
    p = np.clip(probability, 1e-5, 1 - 1e-5); x = np.log(p / (1 - p)).reshape(-1, 1)
    return model.predict_proba(x)[:, 1]


def threshold(y, p):
    candidates = np.unique(np.r_[0, p, 1]); scores = [balanced_accuracy_score(y, p >= value) for value in candidates]
    return float(candidates[int(np.argmax(scores))])


def metrics(y, p, d):
    y = np.asarray(y, int); d = np.asarray(d, int)
    sensitivity = float(np.mean(d[y == 1] == 1)); specificity = float(np.mean(d[y == 0] == 0))
    return {"sensitivity": sensitivity, "specificity": specificity, "balanced_accuracy": (sensitivity + specificity) / 2, "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)), "brier": float(np.mean((p - y) ** 2))}


def main():
    OUT.mkdir(parents=True, exist_ok=True); device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    optical = pd.read_csv(DERIVED / "optical_flow_features.csv", dtype={"child_id": str})
    torso = pd.read_csv(DERIVED / "torso_zone_motion_features.csv", dtype={"child_id": str})
    granular = pd.read_csv(DERIVED / "granular_annotations.csv", dtype={"child_id": str})
    torso_source_columns = [column for column in torso if column not in {"child_id", "feature_version", "sampled_frames", "effective_fps", "decode_fraction"}]
    torso = torso[["child_id"] + torso_source_columns].rename(columns={column: f"torso_{column}" for column in torso_source_columns})
    data = cohort.merge(optical, on="child_id", validate="one_to_one").merge(torso, on="child_id", validate="one_to_one").set_index("child_id", drop=False)
    for column in SIGN_COLUMNS:
        data[column] = np.nan
        data.loc[granular.child_id, column] = granular.set_index("child_id")[column]
    torso_columns = [column for column in torso if column != "child_id"]
    physiology = BASE_PHYSIOLOGY + torso_columns
    sequence = {child: np.load(CACHE / f"{child}.npz")["sequence"].astype(np.float32) for child in data.child_id}
    outer = pd.read_csv(DERIVED / "splits" / "wob_outer.csv", dtype={"child_id": str}); inner = pd.read_csv(DERIVED / "splits" / "wob_inner.csv", dtype={"child_id": str})
    rows = []; clip_rows = []
    for repeat in sorted(outer.repeat.unique()):
        for outer_fold in sorted(outer.loc[outer.repeat == repeat, "outer_fold"].unique()):
            assignment = outer[(outer.repeat == repeat) & (outer.outer_fold == outer_fold)]; test_ids = assignment.loc[assignment.partition == "test", "child_id"].tolist()
            nested = inner[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
            validation_y = []; validation_p = []; test_outputs = []
            for inner_fold in sorted(nested.inner_fold.unique()):
                ia = nested[nested.inner_fold == inner_fold]; fit_ids = ia.loc[ia.partition == "fit", "child_id"].tolist(); validation_ids = ia.loc[ia.partition == "validation", "child_id"].tolist()
                arrays = normalize(np.stack([sequence[x] for x in fit_ids]), np.stack([sequence[x] for x in validation_ids]), np.stack([sequence[x] for x in test_ids]), data.loc[fit_ids, physiology], data.loc[validation_ids, physiology], data.loc[test_ids, physiology])
                sf, sv, st, pf, pv, pt = arrays
                model, rr_mean, rr_std = train_one(sf, pf, data.loc[fit_ids, "wob_binary"].to_numpy(int), data.loc[fit_ids, "respiratory_rate"].to_numpy(float), data.loc[fit_ids, SIGN_COLUMNS].to_numpy(float), sv, pv, data.loc[validation_ids, "wob_binary"].to_numpy(int), data.loc[validation_ids, "respiratory_rate"].to_numpy(float), data.loc[validation_ids, SIGN_COLUMNS].to_numpy(float), SEED + repeat * 1000 + outer_fold * 100 + inner_fold, device)
                vp, *_ = predict(model, sv, pv, rr_mean, rr_std, device); validation_y.extend(data.loc[validation_ids, "wob_binary"].astype(int)); validation_p.extend(vp)
                test_outputs.append(predict(model, st, pt, rr_mean, rr_std, device))
            calibrator = fit_calibrator(np.asarray(validation_y), np.asarray(validation_p)); calibrated_validation = calibrate(calibrator, np.asarray(validation_p)); cutoff = threshold(np.asarray(validation_y), calibrated_validation)
            raw = np.mean([output[0] for output in test_outputs], axis=0); probability = calibrate(calibrator, raw); decision = (probability >= cutoff).astype(int)
            rr = np.mean([output[1] for output in test_outputs], axis=0); signs = np.mean([output[2] for output in test_outputs], axis=0); attention = np.mean([output[3] for output in test_outputs], axis=0); clip_p = np.mean([output[4] for output in test_outputs], axis=0); stability = np.mean([output[5] for output in test_outputs], axis=0)
            actual = data.loc[test_ids, "wob_binary"].to_numpy(int)
            for i, child in enumerate(test_ids):
                rows.append({"repeat": repeat, "outer_fold": outer_fold, "child_id": child, "actual_wob": int(actual[i]), "raw_probability_wob": float(raw[i]), "probability_wob": float(probability[i]), "threshold": cutoff, "predicted_wob": int(decision[i]), "actual_rr": float(data.loc[child, "respiratory_rate"]), "rr_prediction": float(rr[i]), **{f"predicted_{name}": float(signs[i, j]) for j, name in enumerate(SIGN_COLUMNS)}})
                for clip in range(12): clip_rows.append({"repeat": repeat, "outer_fold": outer_fold, "child_id": child, "clip_index": clip, "attention": float(attention[i, clip]), "clip_wob_probability": float(clip_p[i, clip]), "stability": float(stability[i, clip]), "combined_evidence": float(attention[i, clip] * clip_p[i, clip])})
            print(repeat, outer_fold, metrics(actual, probability, decision), flush=True)
    for filename, payload in (("predictions.csv", rows), ("clip_evidence.csv", clip_rows)):
        with (OUT / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(payload[0])); writer.writeheader(); writer.writerows(payload)
    frame = pd.DataFrame(rows); repeat_metrics = [metrics(group.actual_wob, group.probability_wob, group.predicted_wob) for _, group in frame.groupby("repeat")]
    summary = {key: {"mean": float(np.mean([row[key] for row in repeat_metrics])), "std": float(np.std([row[key] for row in repeat_metrics], ddof=1))} for key in repeat_metrics[0]}
    summary["rr_mae"] = {"mean": float(np.mean([np.mean(np.abs(group.rr_prediction - group.actual_rr)) for _, group in frame.groupby("repeat")]))}
    with (OUT / "metrics.json").open("w") as handle: json.dump(summary, handle, indent=2); handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
