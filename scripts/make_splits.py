#!/usr/bin/env python3
"""Create deterministic leakage-safe RR and WoB split assignments."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "derived" / "cohort_manifest.csv"
OUT = ROOT / "data" / "derived" / "splits"
SEED = 20260829
OUTER_FOLDS = 5
INNER_FOLDS = 4
REPEATS = 10
STUDY_ORDER = ROOT / "config" / "inner-training-order.json"


def cohort_digest(rows):
    keys = [[r["child_id"], str(r["wob_binary"])] for r in rows]
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def read_manifest():
    with MANIFEST.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def counts(rows, indices):
    selected = [rows[i] for i in indices]
    return {
        "n": len(selected),
        "positive": sum(int(row["wob_binary"]) for row in selected),
        "negative": sum(1 - int(row["wob_binary"]) for row in selected),
        "facility": dict(sorted(Counter(row["facility_code"] for row in selected).items())),
    }


def generate(rows, out, order="study"):
    if order not in ("study", "manifest", "historical-set"):
        raise ValueError(f"Unknown within-fold order: {order}")
    out.mkdir(parents=True, exist_ok=True)
    identifiers = np.array([row["child_id"] for row in rows])
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("This splitter expects one manifest row per child; aggregate clips/videos first")
    labels = np.array([int(row["wob_binary"]) for row in rows])
    saved_order = json.loads(STUDY_ORDER.read_text(encoding="utf-8"))
    study_cohort = saved_order["cohort_sha256"] == cohort_digest(rows)
    groups = identifiers.copy()
    dummy = np.zeros(len(rows))

    rr_rows = []
    rr_summary = {}
    for facility in sorted({row["facility_code"] for row in rows}):
        test_ids = {row["child_id"] for row in rows if row["facility_code"] == facility}
        for row in rows:
            rr_rows.append({
                "held_out_facility": facility,
                "child_id": row["child_id"],
                "partition": "test" if row["child_id"] in test_ids else "train",
            })
        rr_summary[facility] = {
            "train": counts(rows, [i for i, row in enumerate(rows) if row["child_id"] not in test_ids]),
            "test": counts(rows, [i for i, row in enumerate(rows) if row["child_id"] in test_ids]),
        }
    write_csv(out / "rr_leave_one_facility_out.csv", rr_rows, ["held_out_facility", "child_id", "partition"])

    outer_rows = []
    inner_rows = []
    wob_summary = {}
    for repeat in range(REPEATS):
        # One row equals one child in this release, so StratifiedKFold is both
        # child-disjoint and more class-balanced than shuffled SGKF here.
        outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED + repeat)
        wob_summary[str(repeat)] = {}
        for outer_fold, (train_index, test_index) in enumerate(outer.split(dummy, labels)):
            train_ids = set(identifiers[train_index])
            test_ids = set(identifiers[test_index])
            if train_ids & test_ids:
                raise AssertionError("Child overlap in outer split")
            for child_id in identifiers:
                outer_rows.append({
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "child_id": child_id,
                    "partition": "test" if child_id in test_ids else "train",
                })
            wob_summary[str(repeat)][str(outer_fold)] = {
                "train": counts(rows, train_index),
                "test": counts(rows, test_index),
            }

            inner_labels = labels[train_index]
            inner_groups = groups[train_index]
            # Preserve the recovered within-fold row order for the study cohort.
            # Other manifests retain their input order independently of PYTHONHASHSEED.
            ordered_train = inner_groups
            if order == "historical-set":
                ordered_train = list(train_ids)
            elif order == "study" and study_cohort:
                positions = saved_order["order"][f"{repeat}/{outer_fold}"]
                if sorted(positions) != list(range(len(inner_groups))):
                    raise ValueError("Invalid within-fold training order")
                ordered_train = inner_groups[positions]
            inner_dummy = np.zeros(len(train_index))
            inner = StratifiedKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=SEED + 1000 + repeat * OUTER_FOLDS + outer_fold,
            )
            for inner_fold, (fit_local, validation_local) in enumerate(inner.split(inner_dummy, inner_labels)):
                fit_ids = set(inner_groups[fit_local])
                validation_ids = set(inner_groups[validation_local])
                if fit_ids & validation_ids or test_ids & (fit_ids | validation_ids):
                    raise AssertionError("Child leakage in nested split")
                for child_id in ordered_train:
                    inner_rows.append({
                        "repeat": repeat,
                        "outer_fold": outer_fold,
                        "inner_fold": inner_fold,
                        "child_id": child_id,
                        "partition": "validation" if child_id in validation_ids else "fit",
                    })

    write_csv(out / "wob_outer.csv", outer_rows, ["repeat", "outer_fold", "child_id", "partition"])
    write_csv(out / "wob_inner.csv", inner_rows, ["repeat", "outer_fold", "inner_fold", "child_id", "partition"])
    with (out / "split_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"seed": SEED, "rr": rr_summary, "wob": wob_summary}, handle, indent=2)
        handle.write("\n")
    print(f"Wrote RR LOFO splits and {REPEATS} x {OUTER_FOLDS}-fold nested WoB splits to {out}")


def main():
    generate(read_manifest(), OUT)


if __name__ == "__main__":
    main()
