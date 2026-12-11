#!/usr/bin/env python3
"""Child-level bootstrap intervals and paired comparisons for context models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "context_fusion" / "predictions.csv"
TABLES = ROOT / "outputs" / "paper" / "tables"
REPLICATES = 2000
SEED = 20260829


def metrics(frame):
    y = frame.actual_wob.to_numpy(int)
    d = frame.predicted_wob.to_numpy(int)
    p = frame.probability_wob.to_numpy(float)
    sensitivity = float(np.mean(d[y == 1] == 1))
    specificity = float(np.mean(d[y == 0] == 0))
    return {
        "accuracy": float(np.mean(d == y)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
    }


def estimate(frame):
    by_repeat = [metrics(group) for _, group in frame.groupby("repeat")]
    return {key: float(np.mean([row[key] for row in by_repeat])) for key in by_repeat[0]}


def main():
    frame = pd.read_csv(INPUT, dtype={"child_id": str})
    conditions = sorted(frame.condition.unique())
    children = frame.child_id.drop_duplicates().to_numpy()
    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(children), len(children)) for _ in range(REPLICATES)]
    point = {condition: estimate(frame[frame.condition == condition]) for condition in conditions}
    bootstrap = {condition: {key: [] for key in point[condition]} for condition in conditions}

    indexed = {condition: frame[frame.condition == condition].set_index("child_id") for condition in conditions}
    for indices in samples:
        sampled = children[indices]
        for condition in conditions:
            # Repeated child IDs intentionally remain repeated bootstrap units.
            draw = indexed[condition].loc[sampled].reset_index()
            values = estimate(draw)
            for key, value in values.items():
                bootstrap[condition][key].append(value)

    rows = []
    for condition in conditions:
        row = {"condition": condition}
        for key, value in point[condition].items():
            lower, upper = np.quantile(bootstrap[condition][key], [0.025, 0.975])
            row[key] = value
            row[f"{key}_ci_low"] = float(lower)
            row[f"{key}_ci_high"] = float(upper)
        rows.append(row)

    paired_rows = []
    reference = "clinical_context"
    for condition in conditions:
        if condition == reference:
            continue
        row = {"comparison": f"{condition} minus {reference}"}
        for key in point[condition]:
            differences = np.asarray(bootstrap[condition][key]) - np.asarray(bootstrap[reference][key])
            lower, upper = np.quantile(differences, [0.025, 0.975])
            row[f"delta_{key}"] = point[condition][key] - point[reference][key]
            row[f"delta_{key}_ci_low"] = float(lower)
            row[f"delta_{key}_ci_high"] = float(upper)
        paired_rows.append(row)

    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / "context_fusion_results.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(TABLES / "context_fusion_paired_differences.csv", index=False)
    payload = {"bootstrap_replicates": REPLICATES, "seed": SEED, "results": rows, "paired_differences": paired_rows}
    with (ROOT / "outputs" / "context_fusion" / "statistical_summary.json").open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
