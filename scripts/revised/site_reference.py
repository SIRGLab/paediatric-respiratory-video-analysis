"""Build the optional three-facility WOB reference using the v1.3.1 temporal fitter."""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        help="Private output directory for partitions and predictions",
    )
    args = parser.parse_args()
    root = args.study.resolve()
    sys.path.insert(0, str(root / "scripts"))
    import train_temporal_adapter as temporal

    out = args.out or root / "outputs/wob_model_experiments/facility_held_out"
    derived = out / "derived"
    splits = derived / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    for name in ["cohort_manifest.csv", "optical_flow_features.csv"]:
        shutil.copyfile(root / "data/derived" / name, derived / name)
    cohort = pd.read_csv(derived / "cohort_manifest.csv", dtype={"child_id": str})
    if (
        len(cohort) != 332
        or cohort.facility_code.nunique() != 3
        or not cohort.child_id.is_unique
    ):
        raise ValueError("Expected the original 332-child, three-facility cohort")
    outer, inner = [], []
    for fold, site in enumerate(sorted(cohort.facility_code.unique())):
        test = cohort.facility_code == site
        outer.append(
            pd.DataFrame(
                dict(
                    child_id=cohort.child_id,
                    repeat=0,
                    outer_fold=fold,
                    partition=np.where(test, "test", "train"),
                )
            )
        )
        train = cohort.loc[~test].reset_index(drop=True)
        cv = StratifiedKFold(
            n_splits=4, shuffle=True, random_state=temporal.SEED + fold
        )
        for k, (_, val) in enumerate(cv.split(train.child_id, train.wob_binary)):
            split = np.full(len(train), "fit", dtype=object)
            split[val] = "validation"
            inner.append(
                pd.DataFrame(
                    dict(
                        child_id=train.child_id,
                        repeat=0,
                        outer_fold=fold,
                        inner_fold=k,
                        partition=split,
                    )
                )
            )
    pd.concat(outer, ignore_index=True).to_csv(splits / "wob_outer.csv", index=False)
    pd.concat(inner, ignore_index=True).to_csv(splits / "wob_inner.csv", index=False)
    with threadpool_limits(limits=1):
        temporal.run(
            derived,
            temporal.CACHE,
            out / "reference",
            332,
            {"temporal_rr_guided": temporal.RR_LOSS_WEIGHT},
        )


if __name__ == "__main__":
    os.umask(0o077)
    main()
