"""Run clinic study analyses, figures or the cohort table."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REVISED = "revised/reproduce.py"
FIGURES = "revised/build_figures.py"
PREPARE = ["build_manifests.py", "validate_dataset.py", "make_splits.py"]
STAGES = {
    "primary": [REVISED],
    "revised": [REVISED],
    "age-sensitivity": [REVISED],
    "revised-refit": [REVISED],
    "figures": [FIGURES],
    "revised-figures": [FIGURES],
    "prepare": PREPARE,
    "table1": [*PREPARE, "publication_tables.py"],
    "demo": ["demo.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--font-dir",
        type=Path,
        help="Licensed local Calibri fonts for rendering figures",
    )
    args = parser.parse_args()
    steps = STAGES[args.stage]
    if args.font_dir and FIGURES not in steps:
        parser.error("--font-dir is only used when rendering figures")
    for script in steps:
        command = [sys.executable, str(ROOT / "scripts" / script)]
        if script == REVISED:
            if args.stage == "revised-refit":
                command.append("--prepared")
            if args.dry_run:
                command.append("--dry-run")
        elif script == FIGURES:
            command.extend(
                ["--study", str(ROOT), "--out", str(ROOT / "outputs/revised/figures")]
            )
            if args.font_dir:
                command.extend(["--font-dir", str(args.font_dir.resolve())])
        elif script == "validate_dataset.py":
            command.append("--verify-source")
        elif script == "publication_tables.py":
            command.extend(
                [
                    str(ROOT / "data/derived/cohort_manifest.csv"),
                    str(
                        ROOT
                        / "outputs/revised/aggregates/cohort_case_mix_by_facility.csv"
                    ),
                ]
            )
        if args.dry_run and script != REVISED:
            print("Running", "scripts/" + script, *command[2:], flush=True)
        else:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
