#!/usr/bin/env python3
"""Aggregate held-out weakly supervised evidence into reviewable timelines.

These are candidate windows, not validated event localizations. Every value is
computed from outer-test predictions; repeat variability is retained as an
uncertainty signal.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
SOURCE = ROOT / "outputs" / "sign_guided_mil"
OUT = ROOT / "outputs" / "event_evidence"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(SOURCE / "clip_evidence.csv", dtype={"child_id": str})
    predictions = pd.read_csv(SOURCE / "predictions.csv", dtype={"child_id": str})
    optical = pd.read_csv(DERIVED / "optical_flow_features.csv", dtype={"child_id": str})
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    if len(clips) != 39840 or len(predictions) != 3320:
        raise AssertionError("Expected 10 held-out predictions for 332 children and 12 clips")

    timing = optical.set_index("child_id")[["expected_frames", "source_fps"]]
    timing["duration_seconds"] = timing.expected_frames / timing.source_fps
    # R3D input contains 16 frames sampled every four source frames: span=61.
    timing["clip_span_seconds"] = 61 / timing.source_fps
    rows = []
    for (child_id, clip_index), group in clips.groupby(["child_id", "clip_index"], sort=False):
        duration = float(timing.loc[child_id, "duration_seconds"])
        span = float(timing.loc[child_id, "clip_span_seconds"])
        start = float(np.linspace(0.0, max(duration - span, 0.0), 12)[int(clip_index)])
        values = group.combined_evidence.to_numpy(float)
        rows.append(
            {
                "child_id": child_id,
                "clip_index": int(clip_index),
                "start_seconds": start,
                "end_seconds": min(start + span, duration),
                "evidence_mean": float(values.mean()),
                "evidence_sd_across_repeats": float(values.std(ddof=1)),
                "attention_mean": float(group.attention.mean()),
                "clip_wob_probability_mean": float(group.clip_wob_probability.mean()),
                "stability_mean": float(group.stability.mean()),
            }
        )
    timeline = pd.DataFrame(rows)
    timeline["evidence_rank_within_video"] = timeline.groupby("child_id").evidence_mean.rank(
        method="first", ascending=False
    ).astype(int)
    timeline = timeline.sort_values(["child_id", "clip_index"])

    prediction_columns = [
        "probability_wob", "predicted_granular_binary_concern",
        "predicted_recession_significant", "predicted_breathing_pattern_significant", "rr_prediction",
    ]
    video = predictions.groupby("child_id")[prediction_columns].agg(["mean", "std"])
    video.columns = [f"{column}_{stat}_across_repeats" for column, stat in video.columns]
    video = video.reset_index().merge(
        cohort[["child_id", "wob_binary", "respiratory_rate", "facility_code"]],
        on="child_id", validate="one_to_one",
    )
    strongest = timeline.loc[timeline.evidence_rank_within_video == 1, [
        "child_id", "clip_index", "start_seconds", "end_seconds", "evidence_mean",
        "evidence_sd_across_repeats",
    ]].rename(columns={column: f"top_window_{column}" for column in [
        "clip_index", "start_seconds", "end_seconds", "evidence_mean", "evidence_sd_across_repeats"
    ]})
    video = video.merge(strongest, on="child_id", validate="one_to_one")

    timeline.to_csv(OUT / "heldout_clip_timeline.csv", index=False)
    video.to_csv(OUT / "heldout_video_summary.csv", index=False)
    signs = [
        "recession", "tracheal_tug", "head_bobbing", "nasal_flaring",
        "abnormal_breathing_pattern", "movement_contamination", "non_assessable_period",
    ]
    annotation_template = pd.DataFrame(
        [
            {"child_id": row.child_id, "video_path": row.video_path, "annotator_id": annotator, "sign": sign}
            for row in cohort[["child_id", "video_path"]].itertuples(index=False)
            for annotator in ("annotator_1", "annotator_2")
            for sign in signs
        ]
    )
    for column in ["start_seconds", "end_seconds", "assessable", "confidence", "notes"]:
        annotation_template[column] = ""
    annotation_template.to_csv(OUT / "clinician_timestamp_annotation_template.csv", index=False)
    report = {
        "status": "exploratory_unvalidated",
        "children": int(timeline.child_id.nunique()),
        "clips_per_child": 12,
        "heldout_repeat_predictions_per_child": 10,
        "interpretation": "Candidate review windows only; individual-sign onset/offset localization requires new independent clinician timestamps.",
    }
    (OUT / "README.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
