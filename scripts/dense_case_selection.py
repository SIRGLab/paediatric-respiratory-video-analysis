"""Post-hoc diagnostic selection from the sparse and sign-guided held-out predictions."""
import pandas as pd
import numpy as np


def prediction_summary(method, path):
    frame = pd.read_csv(path, dtype={"child_id": str})
    summary = frame.groupby("child_id").agg(
        actual_wob=("actual_wob", "first"), probability_wob=("probability_wob", "mean"),
        threshold=("threshold", "mean"), positive_vote_fraction=("predicted_wob", "mean"),
        probability_sd=("probability_wob", "std"),
    )
    summary["decision"] = (summary.positive_vote_fraction >= 0.5).astype(int)
    summary["confidence"] = (summary.probability_wob - summary.threshold).abs()
    return summary.add_prefix(f"{method}_")


def spaced_rows(frame, number):
    frame = frame.sort_values(["combined_confidence"], kind="mergesort")
    indices = np.linspace(0, len(frame) - 1, min(number, len(frame))).round().astype(int)
    return frame.iloc[np.unique(indices)]


def select_cases(outputs):
    merged = prediction_summary("clip", outputs / "clip_mil" / "predictions.csv").join(
        prediction_summary("sign", outputs / "sign_guided_mil" / "predictions.csv")
    )
    merged["actual_wob"] = merged.clip_actual_wob
    merged["methods_agree"] = merged.clip_decision == merged.sign_decision
    actual, decision = merged.actual_wob, merged.sign_decision
    merged["case_type"] = np.select(
        [(actual == 1) & (decision == 1), (actual == 0) & (decision == 0),
         (actual == 0) & (decision == 1), (actual == 1) & (decision == 0)],
        ["TP", "TN", "FP", "FN"], default="unclassified",
    )
    merged["combined_confidence"] = (merged.clip_confidence + merged.sign_confidence) / 2
    eligible = merged[merged.methods_agree].copy()
    pieces = []
    for case_type, count, rule in (
        ("FN", 999, "all jointly missed false negatives"),
        ("FP", 20, "20 evenly confidence-spaced jointly predicted false positives"),
        ("TP", 2, "two confidence-tertile true positives"),
        ("TN", 2, "two confidence-tertile true negatives"),
    ):
        group = eligible[eligible.case_type == case_type]
        if case_type == "FN": chosen = group.sort_values("combined_confidence")
        elif case_type in ("TP", "TN"):
            ordered = group.sort_values("combined_confidence")
            chosen = ordered.iloc[np.unique(np.round([len(ordered) / 3, 2 * len(ordered) / 3]).astype(int).clip(0, len(ordered)-1))]
        else: chosen = spaced_rows(group, count)
        chosen = chosen.copy(); chosen["selection_rule"] = rule; chosen["eligible_in_category"] = len(group)
        pieces.append(chosen)
    selected = pd.concat(pieces)
    selected["child_id"] = selected.index
    selected["category_rank"] = selected.groupby("case_type").cumcount() + 1
    selected["output_name"] = [f"{kind.lower()}_{rank:02d}.mp4" for kind, rank in zip(selected.case_type, selected.category_rank)]
    return selected.reset_index(drop=True)
