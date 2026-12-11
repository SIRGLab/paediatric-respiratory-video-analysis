#!/usr/bin/env python3
"""Train temporal adapters over frozen clip sequences with RR guidance."""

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

import model_checkpoints


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
CACHE = ROOT / "artifacts" / "features" / "r3d18_frozen_v1"
OUT = ROOT / "outputs" / "temporal_adapter"
SEED = 20260829
# Fixed scale-balancing choice, not selected through a tuning grid. Because RR
# is standardised within each inner training fold, its initial MSE is about 1;
# 0.5 keeps the auxiliary task influential without dominating weighted BCE.
RR_LOSS_WEIGHT = 0.5
CONDITIONS = {"temporal_wob_only": 0.0, "temporal_rr_guided": RR_LOSS_WEIGHT}
warnings.filterwarnings("ignore", message="enable_nested_tensor is True")
PHYSIOLOGY_FEATURES = [
    "chest_vertical_peak_bpm", "abdomen_vertical_peak_bpm", "chest_motion_peak_bpm",
    "abdomen_motion_peak_bpm", "residual_motion_peak_bpm",
    "chest_vertical_peak_prominence", "abdomen_vertical_peak_prominence",
    "chest_motion_peak_prominence", "abdomen_motion_peak_prominence",
    "chest_vertical_spectral_entropy", "abdomen_vertical_spectral_entropy",
    "chest_motion_spectral_entropy", "abdomen_motion_spectral_entropy",
    "chest_motion_mean", "chest_motion_std", "chest_motion_p90",
    "abdomen_motion_mean", "abdomen_motion_std", "abdomen_motion_p90",
    "camera_motion_mean", "camera_motion_std", "camera_motion_p90",
    "residual_motion_mean", "residual_motion_std", "residual_motion_p90",
    "brightness_mean", "brightness_std", "blur_mean", "blur_p10",
    "dark_fraction_mean", "saturation_fraction_mean",
    "chest_abdomen_corr", "chest_abdomen_absdiff_mean", "motion_contamination_ratio",
]


class TemporalAdapter(torch.nn.Module):
    def __init__(self, physiology_inputs, clips=12):
        super().__init__()
        self.project = torch.nn.Sequential(torch.nn.Linear(512, 64), torch.nn.LayerNorm(64), torch.nn.GELU())
        self.position = torch.nn.Parameter(torch.zeros(1, clips, 64))
        layer = torch.nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.25,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = torch.nn.TransformerEncoder(layer, num_layers=1)
        self.physiology = torch.nn.Sequential(torch.nn.Linear(physiology_inputs, 24), torch.nn.GELU())
        self.shared = torch.nn.Sequential(torch.nn.Linear(64 + 24, 48), torch.nn.GELU(), torch.nn.Dropout(0.3))
        self.wob = torch.nn.Linear(48, 1)
        self.rr = torch.nn.Linear(48, 1)

    def forward(self, sequence, physiology):
        temporal = self.temporal(self.project(sequence) + self.position).mean(dim=1)
        hidden = self.shared(torch.cat([temporal, self.physiology(physiology)], dim=1))
        return self.wob(hidden).squeeze(1), self.rr(hidden).squeeze(1)


def seed_all(seed):
    seed = int(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def normalize(fit_sequence, validation_sequence, test_sequence, fit_physiology, validation_physiology, test_physiology, state=None):
    mean = fit_sequence.mean(axis=(0, 1), keepdims=True)
    std = fit_sequence.std(axis=(0, 1), keepdims=True) + 1e-5
    sequences = tuple(((x - mean) / std).astype(np.float32) for x in (fit_sequence, validation_sequence, test_sequence))
    imputer = SimpleImputer(strategy="median"); scaler = StandardScaler()
    fit_p = scaler.fit_transform(imputer.fit_transform(fit_physiology))
    validation_p = scaler.transform(imputer.transform(validation_physiology))
    test_p = scaler.transform(imputer.transform(test_physiology))
    if state is not None:
        state.update(mean=mean, std=std, imputer=imputer, scaler=scaler)
    return sequences + (fit_p.astype(np.float32), validation_p.astype(np.float32), test_p.astype(np.float32))


def train_one(sf, pf, y, rr, sv, pv, yv, rrv, rr_weight, seed, device):
    seed_all(seed)
    rr_mean, rr_std = float(rr.mean()), float(rr.std() + 1e-6)
    sf, pf, sv, pv = [torch.as_tensor(x, device=device) for x in (sf, pf, sv, pv)]
    y = torch.as_tensor(y, dtype=torch.float32, device=device); yv = torch.as_tensor(yv, dtype=torch.float32, device=device)
    rr = torch.as_tensor((rr - rr_mean) / rr_std, dtype=torch.float32, device=device)
    rrv = torch.as_tensor((rrv - rr_mean) / rr_std, dtype=torch.float32, device=device)
    model = TemporalAdapter(pf.shape[1], clips=sf.shape[1]).to(device)
    positive_weight = float(torch.sum(y == 0) / torch.clamp(torch.sum(y == 1), min=1))
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=3e-3)
    best, best_loss, stale = None, float("inf"), 0
    generator = torch.Generator().manual_seed(int(seed)); batch_size = 64
    for _ in range(140):
        model.train(); order = torch.randperm(len(sf), generator=generator)
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size].to(device)
            logit, rr_prediction = model(sf[index], pf[index])
            loss = bce(logit, y[index]) + rr_weight * torch.mean((rr_prediction - rr[index]) ** 2)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            logit, rr_prediction = model(sv, pv)
            loss = bce(logit, yv) + rr_weight * torch.mean((rr_prediction - rrv) ** 2)
        value = float(loss)
        if value < best_loss - 1e-4:
            best_loss, stale = value, 0
            best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 16: break
    model.load_state_dict(best)
    return model, rr_mean, rr_std


def predict(model, sequence, physiology, rr_mean, rr_std, device):
    model.eval()
    with torch.inference_mode():
        logit, rr = model(torch.as_tensor(sequence, device=device), torch.as_tensor(physiology, device=device))
    return torch.sigmoid(logit).cpu().numpy(), rr.cpu().numpy() * rr_std + rr_mean


def threshold(y, probability):
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    scores = np.asarray([balanced_accuracy_score(y, probability >= value) for value in candidates])
    return float(candidates[np.flatnonzero(scores == scores.max())[0]])


def fit_calibrator(y, probability):
    clipped=np.clip(np.asarray(probability,float),1e-5,1-1e-5)
    logits=np.log(clipped/(1-clipped)).reshape(-1,1)
    calibrator=LogisticRegression(C=1.0,solver="lbfgs").fit(logits,np.asarray(y,int))
    return calibrator


def calibrate(calibrator, probability):
    clipped=np.clip(np.asarray(probability,float),1e-5,1-1e-5)
    logits=np.log(clipped/(1-clipped)).reshape(-1,1)
    return calibrator.predict_proba(logits)[:,1]


def score(y, probability, prediction):
    y=np.asarray(y,int); probability=np.asarray(probability,float); prediction=np.asarray(prediction,int)
    tp=np.sum((y==1)&(prediction==1)); fn=np.sum((y==1)&(prediction==0)); tn=np.sum((y==0)&(prediction==0)); fp=np.sum((y==0)&(prediction==1))
    return {
        "sensitivity":float(tp/(tp+fn)), "specificity":float(tn/(tn+fp)),
        "balanced_accuracy":float(balanced_accuracy_score(y,prediction)),
        "roc_auc":float(roc_auc_score(y,probability)), "pr_auc":float(average_precision_score(y,probability)),
        "brier":float(np.mean((probability-y)**2)),
    }


def run(derived, cache, out, expected_children, conditions, repeats=None, save_checkpoints=False):
    out.mkdir(parents=True, exist_ok=True); device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cohort=pd.read_csv(derived/"cohort_manifest.csv",dtype={"child_id":str})
    optical=pd.read_csv(derived/"optical_flow_features.csv",dtype={"child_id":str})
    data=cohort.merge(optical,on="child_id",validate="one_to_one").set_index("child_id",drop=False)
    child_ids=data.child_id.tolist()
    sequences=np.stack([np.load(cache/f"{child_id}.npz")["sequence"].astype(np.float32) for child_id in child_ids])
    if sequences.shape != (expected_children,12,512): raise AssertionError(f"Unexpected sequence shape {sequences.shape}")
    sequence_by_child={child_id:sequences[i] for i,child_id in enumerate(child_ids)}
    outer=pd.read_csv(derived/"splits"/"wob_outer.csv",dtype={"child_id":str}); inner=pd.read_csv(derived/"splits"/"wob_inner.csv",dtype={"child_id":str})
    predictions=[]; folds=[]
    for repeat in sorted(outer.repeat.unique()) if repeats is None else repeats:
        for outer_fold in sorted(outer.loc[outer.repeat==repeat,"outer_fold"].unique()):
            oa=outer[(outer.repeat==repeat)&(outer.outer_fold==outer_fold)]; test_ids=oa.loc[oa.partition=="test","child_id"].tolist()
            nested=inner[(inner.repeat==repeat)&(inner.outer_fold==outer_fold)]
            for condition,rr_weight in conditions.items():
                validation_y=[]; validation_p=[]; test_p=[]; test_rr=[]
                models = []
                for inner_fold in sorted(nested.inner_fold.unique()):
                    assignment=nested[nested.inner_fold==inner_fold]
                    fit_ids=assignment.loc[assignment.partition=="fit","child_id"].tolist(); validation_ids=assignment.loc[assignment.partition=="validation","child_id"].tolist()
                    state = {} if save_checkpoints else None
                    arrays=normalize(
                        np.stack([sequence_by_child[x] for x in fit_ids]),np.stack([sequence_by_child[x] for x in validation_ids]),np.stack([sequence_by_child[x] for x in test_ids]),
                        data.loc[fit_ids,PHYSIOLOGY_FEATURES],data.loc[validation_ids,PHYSIOLOGY_FEATURES],data.loc[test_ids,PHYSIOLOGY_FEATURES], state=state,
                    )
                    sf,sv,st,pf,pv,pt=arrays
                    model,rr_mean,rr_std=train_one(
                        sf,pf,data.loc[fit_ids,"wob_binary"].to_numpy(int),data.loc[fit_ids,"respiratory_rate"].to_numpy(float),
                        sv,pv,data.loc[validation_ids,"wob_binary"].to_numpy(int),data.loc[validation_ids,"respiratory_rate"].to_numpy(float),
                        rr_weight,SEED+repeat*1000+outer_fold*100+inner_fold*10+int(rr_weight>0),device,
                    )
                    if save_checkpoints:
                        state.update(weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                     rr_mean=rr_mean, rr_std=rr_std)
                        models.append(state)
                    vp,_=predict(model,sv,pv,rr_mean,rr_std,device); tp,tr=predict(model,st,pt,rr_mean,rr_std,device)
                    validation_y.extend(data.loc[validation_ids,"wob_binary"].astype(int));validation_p.extend(vp);test_p.append(tp);test_rr.append(tr)
                calibrator=fit_calibrator(validation_y,validation_p)
                calibrated_validation=calibrate(calibrator,validation_p)
                cutoff=threshold(np.asarray(validation_y),calibrated_validation)
                if save_checkpoints:
                    model_checkpoints.save(out / "checkpoints", f"{condition}-{repeat}-{outer_fold}.joblib",
                                           {"models": models, "features": PHYSIOLOGY_FEATURES,
                                            "calibrator": calibrator, "threshold": cutoff})
                raw_probability=np.mean(test_p,axis=0)
                probability=calibrate(calibrator,raw_probability)
                rr_prediction=np.mean(test_rr,axis=0)
                actual=data.loc[test_ids,"wob_binary"].to_numpy(int); decision=(probability>=cutoff).astype(int); metric=score(actual,probability,decision)
                metric.update({"condition":condition,"repeat":int(repeat),"outer_fold":int(outer_fold),"threshold":cutoff});folds.append(metric)
                for child_id,y,p_raw,p,d,r in zip(test_ids,actual,raw_probability,probability,decision,rr_prediction):
                    predictions.append({"condition":condition,"repeat":int(repeat),"outer_fold":int(outer_fold),"child_id":child_id,"actual_wob":int(y),"raw_probability_wob":float(p_raw),"probability_wob":float(p),"threshold":cutoff,"predicted_wob":int(d),"actual_rr":float(data.loc[child_id,"respiratory_rate"]),"auxiliary_rr_prediction":float(r)})
                print(f"{condition} repeat {repeat} fold {outer_fold}: AUC={metric['roc_auc']:.3f} BA={metric['balanced_accuracy']:.3f}",flush=True)
    for filename,rows in (("predictions.csv",predictions),("fold_metrics.csv",folds)):
        with (out/filename).open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    frame=pd.DataFrame(predictions); summary={}
    for condition in conditions:
        repeat_rows=[]
        for repeat in sorted(frame.repeat.unique()):
            subset=frame[(frame.condition==condition)&(frame.repeat==repeat)]; row=score(subset.actual_wob,subset.probability_wob,subset.predicted_wob)
            row["auxiliary_rr_mae"]=float(np.mean(np.abs(subset.auxiliary_rr_prediction-subset.actual_rr)));repeat_rows.append(row)
        summary[condition]={name:{"mean":float(np.mean([r[name] for r in repeat_rows])),"std":float(np.std([r[name] for r in repeat_rows],ddof=1))} for name in repeat_rows[0]}
    with (out/"metrics.json").open("w",encoding="utf-8") as handle:json.dump(summary,handle,indent=2);handle.write("\n")
    print(json.dumps(summary,indent=2))


def main(save_checkpoints=False):
    run(DERIVED, CACHE, OUT, 332, CONDITIONS, save_checkpoints=save_checkpoints)


if __name__ == "__main__":
    main(model_checkpoints.save_option())
