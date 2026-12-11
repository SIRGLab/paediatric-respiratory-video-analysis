"""Run the raw-video or cached revision workflow and verify the numerical release."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1]
STUDY = SCRIPTS.parent
WORK = STUDY / "outputs/revised"
AGGREGATES = WORK / "aggregates"


def commands(prepared):
    s = SCRIPTS
    r = s / "revised"
    if not prepared:
        yield [s / "build_manifests.py"]
        yield [s / "validate_dataset.py", "--verify-source"]
        yield [s / "make_splits.py"]
        yield [s / "extract_optical_flow_features.py"]
        yield [s / "extract_frozen_video_embeddings.py"]
        yield [s / "extract_dense_r3d18_embeddings.py"]
        yield [s / "run_optical_flow_baselines.py"]
        yield [s / "train_temporal_adapter.py"]
        yield [s / "run_age_sensitivity.py"]
        yield [r / "site_reference.py", STUDY]
    yield [
        s / "publication_tables.py",
        STUDY / "data/derived/cohort_manifest.csv",
        AGGREGATES / "cohort_case_mix_by_facility.csv",
    ]
    yield [r / "track.py", STUDY, WORK / "track", "--traces", WORK / "traces"]
    yield [r / "fit.py", STUDY, WORK, AGGREGATES]
    yield [r / "rr_intervals.py", STUDY, WORK, AGGREGATES]
    yield [
        r / "rr_manuscript_tables.py",
        STUDY / "data/derived/cohort_manifest.csv",
        WORK / "rr_predictions.csv",
        AGGREGATES / "rr_manuscript_tables.csv",
    ]
    yield [r / "history_context.py", STUDY, WORK, AGGREGATES]
    yield [r / "cadence_sensitivity.py", STUDY, WORK, AGGREGATES]
    yield [STUDY / "tools/check_results.py", "--refit", AGGREGATES]
    yield [
        r / "manuscript_tables.py",
        "--aggregates",
        AGGREGATES,
        "--output",
        WORK / "manuscript_tables",
    ]


def main(prepared=False, dry_run=False):
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for cmd in commands(prepared):
        print(
            "Running", *(str(x).replace(str(STUDY) + "/", "") for x in cmd), flush=True
        )
        if not dry_run:
            step_env = (
                {**env, "CUDA_VISIBLE_DEVICES": ""}
                if Path(cmd[0]).name == "site_reference.py"
                else env
            )
            if Path(cmd[0]).name in (
                "extract_frozen_video_embeddings.py",
                "train_temporal_adapter.py",
                "run_age_sensitivity.py",
            ):
                step_env = {**step_env, "OMP_NUM_THREADS": "2"}
            subprocess.run(
                [sys.executable, *map(str, cmd)], cwd=STUDY, env=step_env, check=True
            )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--prepared",
        action="store_true",
        help="Reuse the derived cohort, pretrained embeddings and comparator predictions",
    )
    p.add_argument("--dry-run", action="store_true")
    opts = p.parse_args()
    main(opts.prepared, opts.dry_run)
