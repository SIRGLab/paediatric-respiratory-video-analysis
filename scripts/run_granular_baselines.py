#!/usr/bin/env python3
"""Exploratory nested-CV baselines for the 50 granularly reviewed cases."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT=Path(__file__).resolve().parents[1]; DERIVED=ROOT/"data"/"derived"; OUT=ROOT/"outputs"/"granular_baselines"
SEED=20260829; REPEATS=10; OUTER_FOLDS=4; INNER_FOLDS=3; CS=[0.001,0.01,0.1,1.0]
ENDPOINTS=["granular_binary_concern","recession_significant","breathing_pattern_significant"]


def model(c):
    return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(C=c,class_weight="balanced",solver="liblinear",max_iter=3000))


def threshold(y,p):
    candidates=np.unique(np.r_[0,p,1]); scores=np.array([balanced_accuracy_score(y,p>=x) for x in candidates])
    return float(candidates[np.flatnonzero(scores==scores.max())[0]])


def metrics(y,p,t):
    y=np.asarray(y,int);p=np.asarray(p,float);d=p>=t
    tp=np.sum((y==1)&d);fn=np.sum((y==1)&~d);tn=np.sum((y==0)&~d);fp=np.sum((y==0)&d)
    return {"sensitivity":float(tp/(tp+fn)),"specificity":float(tn/(tn+fp)),"balanced_accuracy":float(balanced_accuracy_score(y,d)),"roc_auc":float(roc_auc_score(y,p)),"pr_auc":float(average_precision_score(y,p)),"brier":float(np.mean((p-y)**2))}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cohort=pd.read_csv(DERIVED/"cohort_manifest.csv",dtype={"child_id":str})
    granular=pd.read_csv(DERIVED/"granular_annotations.csv",dtype={"child_id":str});granular=granular[granular.usable==1]
    optical=pd.read_csv(DERIVED/"optical_flow_features.csv",dtype={"child_id":str})
    frozen=pd.read_csv(DERIVED/"r3d18_frozen_features.csv",dtype={"child_id":str})
    data=granular.merge(cohort[["child_id","wob_binary"]],on="child_id",validate="one_to_one").merge(optical,on="child_id",validate="one_to_one").merge(frozen,on="child_id",validate="one_to_one")
    optical_columns=[c for c in optical if c not in {"child_id","feature_version"}]
    frozen_columns=[c for c in frozen if c.startswith("r3d_")]
    feature_sets={"optical":optical_columns,"frozen_r3d":frozen_columns,"fusion":optical_columns+frozen_columns}
    rows=[];fold_rows=[]
    for endpoint in ENDPOINTS:
        y=data[endpoint].to_numpy(int);indices=np.arange(len(data))
        for feature_name,columns in feature_sets.items():
            for repeat in range(REPEATS):
                outer=StratifiedKFold(OUTER_FOLDS,shuffle=True,random_state=SEED+repeat)
                for outer_fold,(train_index,test_index) in enumerate(outer.split(indices,y)):
                    inner=StratifiedKFold(INNER_FOLDS,shuffle=True,random_state=SEED+1000+repeat*10+outer_fold)
                    candidate_auc=[];candidate_y=[];candidate_p=[]
                    for c in CS:
                        iy=[];ip=[]
                        for fit_local,validation_local in inner.split(train_index,y[train_index]):
                            fit_index=train_index[fit_local];validation_index=train_index[validation_local]
                            fitted=model(c).fit(data.iloc[fit_index][columns],y[fit_index])
                            iy.extend(y[validation_index]);ip.extend(fitted.predict_proba(data.iloc[validation_index][columns])[:,1])
                        candidate_y.append(np.asarray(iy));candidate_p.append(np.asarray(ip));candidate_auc.append(roc_auc_score(iy,ip))
                    best=int(np.argmax(candidate_auc));cutoff=threshold(candidate_y[best],candidate_p[best])
                    fitted=model(CS[best]).fit(data.iloc[train_index][columns],y[train_index]);probability=fitted.predict_proba(data.iloc[test_index][columns])[:,1]
                    metric=metrics(y[test_index],probability,cutoff);metric.update({"endpoint":endpoint,"features":feature_name,"repeat":repeat,"outer_fold":outer_fold,"C":CS[best],"threshold":cutoff});fold_rows.append(metric)
                    for index,p in zip(test_index,probability):rows.append({"endpoint":endpoint,"features":feature_name,"repeat":repeat,"outer_fold":outer_fold,"child_id":data.iloc[index].child_id,"target":int(y[index]),"probability":float(p),"threshold":cutoff,"prediction":int(p>=cutoff)})
            print(endpoint,feature_name,"complete",flush=True)
    for filename,payload in (("predictions.csv",rows),("fold_metrics.csv",fold_rows)):
        with (OUT/filename).open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(payload[0]));writer.writeheader();writer.writerows(payload)
    frame=pd.DataFrame(rows);summary={}
    for endpoint in ENDPOINTS:
        summary[endpoint]={}
        for feature_name in feature_sets:
            repeat_scores=[]
            for repeat in range(REPEATS):
                s=frame[(frame.endpoint==endpoint)&(frame.features==feature_name)&(frame.repeat==repeat)]
                repeat_scores.append(metrics(s.target,s.probability,float("nan")) if False else metrics(s.target,s.probability,0.5))
                # Replace thresholded fields with the fold-specific decisions.
                y=s.target.to_numpy(int);d=s.prediction.to_numpy(int);tp=np.sum((y==1)&(d==1));fn=np.sum((y==1)&(d==0));tn=np.sum((y==0)&(d==0));fp=np.sum((y==0)&(d==1))
                repeat_scores[-1]["sensitivity"]=float(tp/(tp+fn));repeat_scores[-1]["specificity"]=float(tn/(tn+fp));repeat_scores[-1]["balanced_accuracy"]=float((tp/(tp+fn)+tn/(tn+fp))/2)
            summary[endpoint][feature_name]={name:{"mean":float(np.mean([r[name] for r in repeat_scores])),"std":float(np.std([r[name] for r in repeat_scores],ddof=1))} for name in repeat_scores[0]}
    with (OUT/"metrics.json").open("w",encoding="utf-8") as handle:json.dump(summary,handle,indent=2);handle.write("\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
