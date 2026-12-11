"""Evaluate the incremental value of video among children with and without reported history."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def summarize(study, work, out):
    cohort = pd.read_csv(
        study / "data/derived/cohort_manifest.csv", dtype={"child_id": str}
    )
    cohort = cohort.set_index("child_id", verify_integrity=True)
    scores = pd.read_csv(work / "wob_predictions.csv", dtype={"child_id": str})
    rows = []
    for protocol, block in scores.groupby("protocol", sort=False):
        for population in ("all", "history_positive"):
            selected = (
                block if population == "all" else block.loc[block.history_only == 1]
            )
            values = []
            for _, group in selected.groupby("repeat"):
                actual = cohort.loc[group.child_id]
                if (
                    not group.child_id.is_unique
                    or not np.array_equal(group.actual_wob, actual.wob_binary)
                    or not np.array_equal(
                        group.history_only, actual.diff_breath_history == 1
                    )
                ):
                    raise ValueError(
                        "History or reference labels do not match the cohort"
                    )
                values.append(
                    (
                        roc_auc_score(group.actual_wob, group.history_only),
                        roc_auc_score(group.actual_wob, group.history_conditional),
                    )
                )
            hist, combined = np.mean(values, axis=0)
            individuals = selected.drop_duplicates("child_id")
            rows.append(
                dict(
                    protocol=protocol,
                    population=population,
                    children=len(individuals),
                    positive=int(individuals.actual_wob.sum()),
                    history_positive=int(individuals.history_only.sum()),
                    positive_without_history=int(
                        (
                            (individuals.history_only == 0)
                            & (individuals.actual_wob == 1)
                        ).sum()
                    ),
                    repeats=len(values),
                    history_auc=hist,
                    history_and_video_auc=combined,
                    difference=combined - hist,
                )
            )
    pd.DataFrame(rows).to_csv(
        out / "history_context.csv", index=False, float_format="%.7f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "work", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summarize(args.study, args.work, args.out)
