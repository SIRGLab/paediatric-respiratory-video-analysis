"""Repeat the temporal experiment with the historical split writer's row orders."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

import make_splits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/replication_campaign"
ORDERS = {"manifest": None, "hash-zero": "0", "hash-study": str(make_splits.SEED)}


def compare_membership(derived):
    for name in ["wob_outer.csv", "wob_inner.csv"]:
        baseline = pd.read_csv(make_splits.OUT / name, dtype=str)
        variant = pd.read_csv(derived / "splits" / name, dtype=str)
        columns = list(baseline.columns)
        if not baseline.sort_values(columns, ignore_index=True).equals(variant.sort_values(columns, ignore_index=True)):
            raise ValueError(f"Variant changed fold membership in {name}")


def run(order):
    import train_temporal_adapter as temporal

    seed = ORDERS[order]
    if seed is not None and os.environ.get("PYTHONHASHSEED") != seed:
        subprocess.run([sys.executable, __file__, "--order", order], check=True,
                       env=dict(os.environ, PYTHONHASHSEED=seed))
        return
    derived = prepare(order)
    temporal.run(derived, temporal.CACHE, OUT / order / "temporal_adapter", len(make_splits.read_manifest()), temporal.CONDITIONS)


def prepare(order):
    seed = ORDERS[order]
    dest = OUT / order
    derived = dest / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    for name in ("cohort_manifest.csv", "optical_flow_features.csv"):
        shutil.copyfile(make_splits.MANIFEST.parent / name, derived / name)
    rows = make_splits.read_manifest()
    make_splits.generate(rows, derived / "splits", "historical-set" if seed is not None else "manifest")
    compare_membership(derived)
    return derived


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--order", choices=ORDERS, help="Fit both temporal heads for this order")
    group.add_argument("--all", action="store_true", help="Run all fixed comparisons and generate aggregate tables")
    parser.add_argument("--workers", type=int, default=1, help="CPU processes for optical repeats and reports")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.all:
        for order in ORDERS:
            run(order)
            subprocess.run([sys.executable, str(ROOT / "scripts/campaign_optical.py"), "--order", order,
                            "--workers", str(args.workers)], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/run_videomae_campaign.py")], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/report_replication_campaign.py"),
                        "--workers", str(args.workers)], check=True)
    else:
        run(args.order)
