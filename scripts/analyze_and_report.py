#!/usr/bin/env python3
"""Create paper-ready metrics, uncertainty analyses, tables, and figures.

The primary estimator averages metrics across complete cross-validation repeats.
Bootstrap samples resample children within outcome classes and retain every
repeat. Child-averaged predictions are used for supplementary displays only.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    mean_absolute_error, mean_squared_error, roc_auc_score, roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "outputs" / "paper"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"
SEED = 20260829
BOOTSTRAPS = 2000


def classification_metrics(y, probability, decision):
    y=np.asarray(y,int); probability=np.asarray(probability,float); decision=np.asarray(decision,int)
    tp=np.sum((y==1)&(decision==1)); fn=np.sum((y==1)&(decision==0)); tn=np.sum((y==0)&(decision==0)); fp=np.sum((y==0)&(decision==1))
    return {
        "sensitivity":float(tp/(tp+fn)) if tp+fn else np.nan,
        "specificity":float(tn/(tn+fp)) if tn+fp else np.nan,
        "balanced_accuracy":float(balanced_accuracy_score(y,decision)) if len(np.unique(y))==2 else np.nan,
        "roc_auc":float(roc_auc_score(y,probability)) if len(np.unique(y))==2 else np.nan,
        "pr_auc":float(average_precision_score(y,probability)) if np.sum(y)>0 else np.nan,
        "brier":float(brier_score_loss(y,probability)),
    }


def stratified_bootstrap_indices(y, rng):
    y=np.asarray(y,int); positive=np.flatnonzero(y==1); negative=np.flatnonzero(y==0)
    return np.r_[rng.choice(positive,len(positive),replace=True),rng.choice(negative,len(negative),replace=True)]


def bootstrap_classification(frame, n=BOOTSTRAPS):
    rng=np.random.default_rng(SEED); y=frame.actual_wob.to_numpy(int); p=frame.probability_wob.to_numpy(float); d=frame.predicted_wob.to_numpy(int)
    point=classification_metrics(y,p,d); samples={key:[] for key in point}
    for _ in range(n):
        index=stratified_bootstrap_indices(y,rng); result=classification_metrics(y[index],p[index],d[index])
        for key,value in result.items(): samples[key].append(value)
    return {key:{"estimate":value,"ci_low":float(np.nanpercentile(samples[key],2.5)),"ci_high":float(np.nanpercentile(samples[key],97.5))} for key,value in point.items()}


def bootstrap_repeated_classification(frame,n=BOOTSTRAPS):
    """Bootstrap children and average the metric across complete CV repeats."""
    repeats=sorted(frame.repeat.unique()); children=frame[frame.repeat==repeats[0]][["child_id","actual_wob"]].sort_values("child_id").reset_index(drop=True)
    matrices={}
    for repeat in repeats:
        subset=frame[frame.repeat==repeat].sort_values("child_id").reset_index(drop=True)
        if not np.array_equal(subset.child_id,children.child_id):raise AssertionError("Repeated predictions do not contain identical children")
        matrices[repeat]=(subset.probability_wob.to_numpy(float),subset.predicted_wob.to_numpy(int))
    y=children.actual_wob.to_numpy(int); names=list(classification_metrics(y,*matrices[repeats[0]]))
    point={name:float(np.mean([classification_metrics(y,*matrices[r])[name] for r in repeats])) for name in names}
    samples={name:[] for name in names};rng=np.random.default_rng(SEED)
    for _ in range(n):
        index=stratified_bootstrap_indices(y,rng)
        replicate={name:[] for name in names}
        for repeat in repeats:
            result=classification_metrics(y[index],matrices[repeat][0][index],matrices[repeat][1][index])
            for name in names:replicate[name].append(result[name])
        for name in names:samples[name].append(np.nanmean(replicate[name]))
    return {name:{"estimate":point[name],"ci_low":float(np.nanpercentile(samples[name],2.5)),"ci_high":float(np.nanpercentile(samples[name],97.5))} for name in names}


def bootstrap_rr(frame,n=BOOTSTRAPS):
    rng=np.random.default_rng(SEED); y=frame.actual_rr.to_numpy(float); p=frame.predicted_rr.to_numpy(float)
    def values(index):
        error=p[index]-y[index]
        return {"mae":mean_absolute_error(y[index],p[index]),"rmse":mean_squared_error(y[index],p[index],squared=False),"bias":float(error.mean()),"loa_low":float(error.mean()-1.96*error.std(ddof=1)),"loa_high":float(error.mean()+1.96*error.std(ddof=1))}
    point=values(np.arange(len(y))); samples={key:[] for key in point}
    for _ in range(n):
        index=rng.choice(len(y),len(y),replace=True); result=values(index)
        for key,value in result.items():samples[key].append(value)
    return {key:{"estimate":float(value),"ci_low":float(np.percentile(samples[key],2.5)),"ci_high":float(np.percentile(samples[key],97.5))} for key,value in point.items()}


def load_models():
    specifications={
        "Optical flow RF":("outputs/optical_flow_baseline/wob_tuned_predictions.csv",None),
        "Frozen R3D linear":("outputs/frozen_r3d18_baseline/wob_predictions.csv",None),
        "Pooled fusion adapter":("outputs/multitask_adapter/predictions.csv","wob_only"),
        "Pooled RR-guided":("outputs/multitask_adapter/predictions.csv","rr_guided"),
        "Temporal fusion":("outputs/temporal_adapter/predictions.csv","temporal_wob_only"),
        "Temporal RR-guided":("outputs/temporal_adapter/predictions.csv","temporal_rr_guided"),
    }
    models={}
    for name,(path,condition) in specifications.items():
        frame=pd.read_csv(ROOT/path,dtype={"child_id":str})
        if condition is not None:frame=frame[frame.condition==condition]
        required={"repeat","child_id","actual_wob","probability_wob","predicted_wob"}
        if not required.issubset(frame.columns):raise ValueError(f"Missing columns for {name}")
        if len(frame)!=3320:raise ValueError(f"Expected 3320 predictions for {name}, got {len(frame)}")
        frame["confidence_wob"] = np.abs(frame["probability_wob"] - frame["threshold"])
        averaged=frame.groupby("child_id",as_index=False).agg(actual_wob=("actual_wob","first"),probability_wob=("probability_wob","mean"),predicted_wob=("predicted_wob",lambda x:int(np.mean(x)>=0.5)),confidence_wob=("confidence_wob","mean"))
        models[name]=(frame,averaged)
    return models


def ece(y,p,bins=10):
    data=pd.DataFrame({"y":y,"p":p}).sort_values("p");data["bin"]=pd.qcut(np.arange(len(data)),q=bins,labels=False)
    grouped=data.groupby("bin").agg(n=("y","size"),observed=("y","mean"),predicted=("p","mean")).reset_index()
    value=float(np.sum(grouped.n/len(data)*np.abs(grouped.observed-grouped.predicted)))
    return value,grouped


def risk_coverage(y,p,decision,confidence,quality):
    rows=[]
    for method,score in (("model_confidence",confidence),("quality_proxy",quality)):
        order=np.argsort(-score)
        for coverage in np.arange(0.3,1.01,0.05):
            keep=order[:max(2,int(round(len(y)*coverage)))]; subset_y=y[keep];subset_d=decision[keep]
            error=float(np.mean(subset_y!=subset_d));balanced_error=float(1-balanced_accuracy_score(subset_y,subset_d)) if len(np.unique(subset_y))==2 else np.nan
            positive_retained=int(np.sum(subset_y==1));negative_retained=int(np.sum(subset_y==0))
            tp=np.sum((subset_y==1)&(subset_d==1));tn=np.sum((subset_y==0)&(subset_d==0))
            rows.append({"method":method,"coverage":round(float(coverage),2),"n":len(keep),"positive_retained":positive_retained,"negative_retained":negative_retained,"positive_coverage":positive_retained/np.sum(y==1),"negative_coverage":negative_retained/np.sum(y==0),"selective_sensitivity":tp/positive_retained if positive_retained else np.nan,"selective_specificity":tn/negative_retained if negative_retained else np.nan,"error_rate":error,"balanced_error":balanced_error})
    return pd.DataFrame(rows)


def main():
    FIGURES.mkdir(parents=True,exist_ok=True);TABLES.mkdir(parents=True,exist_ok=True)
    cohort=pd.read_csv(DERIVED/"cohort_manifest.csv",dtype={"child_id":str});optical=pd.read_csv(DERIVED/"optical_flow_features.csv",dtype={"child_id":str})
    metadata=cohort.merge(optical,on="child_id",validate="one_to_one")
    metadata["age_group"]=pd.cut(metadata.age,[-1,1,11,59],labels=["0-1 months","2-11 months","12-59 months"])
    metadata["rr_group"]=pd.cut(metadata.respiratory_rate,[-np.inf,39.999,59.999,np.inf],labels=["<40","40-59","≥60"])
    metadata["sex_label"]=metadata.sex.map({1:"Male",2:"Female"})
    metadata["facility_label"]=metadata.facility_code.map({1:"ICMH",2:"Upazila",3:"Community"})

    models=load_models();summary={};comparison_rows=[]
    for name,(repeated,averaged) in models.items():
        ci=bootstrap_repeated_classification(repeated);repeat_results=[]
        for repeat in sorted(repeated.repeat.unique()):
            subset=repeated[repeated.repeat==repeat];repeat_results.append(classification_metrics(subset.actual_wob,subset.probability_wob,subset.predicted_wob))
        summary[name]={"repeated_cv_bootstrap":ci,"repeat_sd":{key:float(np.std([r[key] for r in repeat_results],ddof=1)) for key in repeat_results[0]}}
        row={"model":name}
        for metric in ("sensitivity","specificity","balanced_accuracy","roc_auc","pr_auc","brier"):
            x=ci[metric];row[metric]=x["estimate"];row[f"{metric}_ci"]=f"{x['ci_low']:.3f}–{x['ci_high']:.3f}";row[f"{metric}_repeat_sd"]=summary[name]["repeat_sd"][metric]
        comparison_rows.append(row)
    pd.DataFrame(comparison_rows).to_csv(TABLES/"model_comparison.csv",index=False)

    # Paired bootstrap differences against the strongest calibrated temporal model.
    reference_repeated=models["Temporal RR-guided"][0];reference=models["Temporal RR-guided"][1].sort_values("child_id").reset_index(drop=True);paired=[];rng=np.random.default_rng(SEED+1)
    repeats=sorted(reference_repeated.repeat.unique());base=reference_repeated[reference_repeated.repeat==repeats[0]].sort_values("child_id").reset_index(drop=True);y=base.actual_wob.to_numpy(int)
    reference_matrix={r:reference_repeated[reference_repeated.repeat==r].sort_values("child_id").probability_wob.to_numpy(float) for r in repeats}
    for name,(candidate_repeated,frame) in models.items():
        if name=="Temporal RR-guided":continue
        candidate=frame.sort_values("child_id").reset_index(drop=True);assert np.array_equal(reference.child_id,candidate.child_id)
        candidate_matrix={r:candidate_repeated[candidate_repeated.repeat==r].sort_values("child_id").probability_wob.to_numpy(float) for r in repeats}
        differences=[];point=float(np.mean([roc_auc_score(y,reference_matrix[r])-roc_auc_score(y,candidate_matrix[r]) for r in repeats]))
        for _ in range(BOOTSTRAPS):
            index=stratified_bootstrap_indices(y,rng);differences.append(np.mean([roc_auc_score(y[index],reference_matrix[r][index])-roc_auc_score(y[index],candidate_matrix[r][index]) for r in repeats]))
        paired.append({"reference":"Temporal RR-guided","comparator":name,"auc_difference":point,"ci_low":np.percentile(differences,2.5),"ci_high":np.percentile(differences,97.5)})
    pd.DataFrame(paired).to_csv(TABLES/"paired_auc_differences.csv",index=False)

    # Best model subgroup analysis.
    best=reference.merge(metadata,on="child_id",validate="one_to_one");subgroups=[]
    for variable in ("age_group","sex_label","facility_label","rr_group"):
        for level,group in best.groupby(variable,observed=True):
            result=classification_metrics(group.actual_wob,group.probability_wob,group.predicted_wob)
            subgroups.append({"variable":variable,"level":str(level),"n":len(group),"positives":int(group.actual_wob.sum()),**result})
    pd.DataFrame(subgroups).to_csv(TABLES/"wob_subgroups.csv",index=False)

    # RR analysis and subgroups from untouched LOFO predictions.
    rr=pd.read_csv(ROOT/"outputs/optical_flow_baseline/rr_predictions.csv",dtype={"child_id":str}).merge(metadata,on="child_id",validate="one_to_one")
    rr_summary=bootstrap_rr(rr);rr_subgroups=[]
    for variable in ("age_group","sex_label","facility_label","rr_group"):
        for level,group in rr.groupby(variable,observed=True):
            rr_subgroups.append({"variable":variable,"level":str(level),"n":len(group),"mae":mean_absolute_error(group.actual_rr,group.predicted_rr),"rmse":mean_squared_error(group.actual_rr,group.predicted_rr,squared=False),"bias":float((group.predicted_rr-group.actual_rr).mean())})
    pd.DataFrame(rr_subgroups).to_csv(TABLES/"rr_subgroups.csv",index=False)

    # Calibration table and plot for calibrated temporal models.
    temporal=reference;ece_value,calibration=ece(temporal.actual_wob,temporal.probability_wob);calibration.to_csv(TABLES/"temporal_calibration.csv",index=False);summary["Temporal RR-guided"]["ece_10_quantile"]=ece_value
    temporal_repeated=models["Temporal RR-guided"][0];calibration_rows=[]
    for probability_column,label in (("raw_probability_wob","Raw"),("probability_wob","Inner-fold Platt")):
        repeat_rows=[]
        for repeat in sorted(temporal_repeated.repeat.unique()):
            subset=temporal_repeated[temporal_repeated.repeat==repeat]
            repeat_ece,_=ece(subset.actual_wob,subset[probability_column]);repeat_rows.append({
                "brier":brier_score_loss(subset.actual_wob,subset[probability_column]),
                "ece":repeat_ece,"roc_auc":roc_auc_score(subset.actual_wob,subset[probability_column]),
            })
        calibration_rows.append({"calibration":label,**{f"{name}_mean":float(np.mean([row[name] for row in repeat_rows])) for name in repeat_rows[0]},**{f"{name}_repeat_sd":float(np.std([row[name] for row in repeat_rows],ddof=1)) for name in repeat_rows[0]}})
    pd.DataFrame(calibration_rows).to_csv(TABLES/"calibration_ablation.csv",index=False)
    fig,axis=plt.subplots(figsize=(5,5));axis.plot([0,1],[0,1],"--",color="0.5",label="Ideal");axis.plot(calibration.predicted,calibration.observed,"o-",label="Temporal RR-guided");axis.set(xlabel="Mean predicted probability",ylabel="Observed proportion",xlim=(0,1),ylim=(0,1));axis.legend();fig.tight_layout();fig.savefig(FIGURES/"calibration.png",dpi=300);fig.savefig(FIGURES/"calibration.pdf");plt.close(fig)

    # Transparent, label-independent quality proxy (larger means more reliable).
    quality_frame=metadata.set_index("child_id").loc[temporal.child_id]
    def robust_good(values,higher_is_good):
        values=np.asarray(values,float);median=np.nanmedian(values);scale=np.nanmedian(np.abs(values-median))+1e-9;z=np.clip((values-median)/(1.4826*scale),-3,3);return z if higher_is_good else -z
    quality=(robust_good(quality_frame.blur_p10,True)+robust_good(quality_frame.camera_motion_p90,False)+robust_good(quality_frame.dark_fraction_mean,False)+robust_good(quality_frame.motion_contamination_ratio,False))/4
    risk=risk_coverage(temporal.actual_wob.to_numpy(int),temporal.probability_wob.to_numpy(float),temporal.predicted_wob.to_numpy(int),temporal.confidence_wob.to_numpy(float),quality);risk.to_csv(TABLES/"risk_coverage.csv",index=False)
    fig,axis=plt.subplots(figsize=(6,4));
    for method,group in risk.groupby("method"):axis.plot(group.coverage,group.balanced_error,marker="o",label=method.replace("_"," "))
    axis.set(xlabel="Coverage (fraction decided)",ylabel="Balanced error",xlim=(0.28,1.02));axis.legend();fig.tight_layout();fig.savefig(FIGURES/"risk_coverage.png",dpi=300);fig.savefig(FIGURES/"risk_coverage.pdf");plt.close(fig)

    # ROC comparison.
    fig,axis=plt.subplots(figsize=(6,5));
    for name in ("Optical flow RF","Frozen R3D linear","Temporal RR-guided"):
        frame=models[name][1];fpr,tpr,_=roc_curve(frame.actual_wob,frame.probability_wob);auc=roc_auc_score(frame.actual_wob,frame.probability_wob);axis.plot(fpr,tpr,label=f"{name} ({auc:.2f})")
    axis.plot([0,1],[0,1],"--",color="0.5");axis.set(xlabel="False-positive rate",ylabel="True-positive rate",xlim=(0,1),ylim=(0,1));axis.legend(fontsize=8);fig.tight_layout();fig.savefig(FIGURES/"roc_comparison.png",dpi=300);fig.savefig(FIGURES/"roc_comparison.pdf");plt.close(fig)

    # RR scatter and Bland-Altman.
    fig,axis=plt.subplots(figsize=(5,5));axis.scatter(rr.actual_rr,rr.predicted_rr,s=14,alpha=.65);limits=[min(rr.actual_rr.min(),rr.predicted_rr.min()),max(rr.actual_rr.max(),rr.predicted_rr.max())];axis.plot(limits,limits,"--",color="0.4");axis.set(xlabel="Reference RR (breaths/min)",ylabel="Predicted RR (breaths/min)");fig.tight_layout();fig.savefig(FIGURES/"rr_scatter.png",dpi=300);fig.savefig(FIGURES/"rr_scatter.pdf");plt.close(fig)
    mean=(rr.actual_rr+rr.predicted_rr)/2;difference=rr.predicted_rr-rr.actual_rr;bias=difference.mean();sd=difference.std(ddof=1)
    fig,axis=plt.subplots(figsize=(6,4));axis.scatter(mean,difference,s=14,alpha=.65);axis.axhline(bias,color="black");axis.axhline(bias+1.96*sd,color="tab:red",linestyle="--");axis.axhline(bias-1.96*sd,color="tab:red",linestyle="--");axis.set(xlabel="Mean RR (breaths/min)",ylabel="Predicted − reference RR");fig.tight_layout();fig.savefig(FIGURES/"rr_bland_altman.png",dpi=300);fig.savefig(FIGURES/"rr_bland_altman.pdf");plt.close(fig)

    # Granular table from already repeated nested evaluation.
    granular=json.load(open(ROOT/"outputs/granular_baselines/metrics.json"));granular_rows=[]
    for endpoint,feature_sets in granular.items():
        for feature_set,values in feature_sets.items():
            granular_rows.append({"endpoint":endpoint,"features":feature_set,**{f"{metric}_mean":entry["mean"] for metric,entry in values.items()},**{f"{metric}_repeat_sd":entry["std"] for metric,entry in values.items()}})
    pd.DataFrame(granular_rows).to_csv(TABLES/"granular_results.csv",index=False)

    with (OUT/"statistical_summary.json").open("w",encoding="utf-8") as handle:json.dump({"classification":summary,"rr":rr_summary,"ece":ece_value,"bootstrap_replicates":BOOTSTRAPS},handle,indent=2);handle.write("\n")
    print(f"Wrote {len(list(TABLES.glob('*')))} tables and {len(list(FIGURES.glob('*')))} figure files to {OUT}")
    print("Temporal ECE",round(ece_value,4),"RR MAE CI",rr_summary["mae"])


if __name__=="__main__":main()
