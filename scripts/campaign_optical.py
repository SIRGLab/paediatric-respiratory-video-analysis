"""Fit the optical WOB comparator for the three fixed campaign row orders."""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from joblib import parallel_backend
import pandas as pd

import run_optical_flow_baselines as optical
import tune_optical_flow_thresholds as thresholds
from run_replication_campaign import ORDERS, OUT, prepare


def fit_repeat(dest, repeat):
    out = dest / "optical" / str(repeat)
    out.mkdir(parents=True, exist_ok=True)
    data, columns = optical.load()
    with parallel_backend("sequential"):
        optical.run_wob(data, columns, derived=dest / "derived", out=out, repeats=[repeat])
        thresholds.main(dest / "derived", out)
    return out / "wob_tuned_predictions.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", choices=ORDERS, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    seed = ORDERS[args.order]
    if seed is not None and os.environ.get("PYTHONHASHSEED") != seed:
        subprocess.run([sys.executable, __file__, *sys.argv[1:]], env=dict(os.environ, PYTHONHASHSEED=seed), check=True)
    else:
        dest = OUT / args.order
        prepare(args.order)
        with ProcessPoolExecutor(args.workers) as pool:
            paths = list(pool.map(partial(fit_repeat, dest), range(10)))
        frames = [pd.read_csv(p, dtype={"child_id": str}, float_precision="round_trip") for p in paths]
        pd.concat(frames, ignore_index=True).to_csv(dest / "optical/wob_tuned_predictions.csv", index=False)
