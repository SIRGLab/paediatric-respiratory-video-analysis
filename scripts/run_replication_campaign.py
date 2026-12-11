"""Repeat the temporal experiment with the historical split writer's row orders."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

import make_splits
import train_temporal_adapter as temporal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/replication_campaign"
ORDERS = {"manifest": None, "hash-zero": "0", "hash-study": str(make_splits.SEED)}


def compare_membership(derived):
    for name in ["wob_outer.csv", "wob_inner.csv"]:
        baseline = pd.read_csv(temporal.DERIVED / "splits" / name, dtype=str)
        variant = pd.read_csv(derived / "splits" / name, dtype=str)
        columns = list(baseline.columns)
        if not baseline.sort_values(columns, ignore_index=True).equals(variant.sort_values(columns, ignore_index=True)):
            raise ValueError(f"Variant changed fold membership in {name}")


def run(order):
    seed = ORDERS[order]
    if seed is not None and os.environ.get("PYTHONHASHSEED") != seed:
        subprocess.run([sys.executable, __file__, "--order", order], check=True,
                       env=dict(os.environ, PYTHONHASHSEED=seed))
        return
    dest = OUT / order
    derived = dest / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    for name in ("cohort_manifest.csv", "optical_flow_features.csv"):
        shutil.copyfile(temporal.DERIVED / name, derived / name)
    rows = make_splits.read_manifest()
    make_splits.generate(rows, derived / "splits", "historical-set" if seed is not None else "manifest")
    compare_membership(derived)
    temporal.run(derived, temporal.CACHE, dest / "temporal_adapter", len(rows), temporal.CONDITIONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", choices=ORDERS, required=True)
    run(parser.parse_args().order)
