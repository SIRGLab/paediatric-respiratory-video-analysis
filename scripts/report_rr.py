"""Fit the respiratory-rate estimator and export held-out metrics, intervals and Figure 2."""
import json

import model_checkpoints
import numpy as np
import pandas as pd

import analyze_and_report as reporting
import analyze_imci_rr as imci
import build_lancet_paper_assets as paper
import run_optical_flow_baselines as optical


def main(save_checkpoints=False):
    data, columns = optical.load()
    if len(data) != 332 or not data.child_id.is_unique:
        raise ValueError("Expected one optical feature row per cohort member")
    optical.OUT.mkdir(parents=True, exist_ok=True)
    estimates = optical.run_rr(data, columns, save_checkpoints)
    predictions = pd.read_csv(optical.OUT/"rr_predictions.csv", dtype={"child_id":str})
    frame = predictions.merge(data, on="child_id", validate="one_to_one")
    if len(frame) != len(data) or not np.array_equal(frame.held_out_facility, frame.facility_code) or not np.array_equal(frame.actual_rr, frame.respiratory_rate):
        raise ValueError("Held-out assignment or reference mismatch")
    frame["facility_label"] = frame.facility_code.map({1:"ICMH",2:"Upazila",3:"Community"})
    frame["rr_group"] = pd.cut(frame.actual_rr, [-np.inf,39.999,59.999,np.inf], labels=["<40","40-59","≥60"])
    frame["age_group"] = pd.cut(frame.age, [-1,1,11,59], labels=["0-1 months","2-11 months","12-59 months"])
    frame["sex_label"] = frame.sex.map({1:"Male",2:"Female"})
    rows = []
    for variable in ["age_group","sex_label","facility_label","rr_group"]:
        for level, group in frame.groupby(variable, observed=True):
            err = group.predicted_rr-group.actual_rr
            rows.append(dict(variable=variable, level=str(level), n=len(group), mae=err.abs().mean(),
                             rmse=np.sqrt((err**2).mean()), bias=err.mean()))
    reporting.TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(reporting.TABLES/"rr_subgroups.csv", index=False)
    summary = {"feature_count":len(columns),"metrics":estimates,"intervals":reporting.bootstrap_rr(frame)}
    (optical.OUT/"rr_metrics.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    imci.main()
    paper.FIGURES.mkdir(parents=True,exist_ok=True)
    paper.TABLES.mkdir(parents=True,exist_ok=True)
    paper.set_style()
    paper.make_rr_figure()
    print(json.dumps(summary["intervals"]["mae"],indent=2))


if __name__ == "__main__":
    main(model_checkpoints.save_option())
