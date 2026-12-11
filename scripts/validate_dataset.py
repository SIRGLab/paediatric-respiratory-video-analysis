#!/usr/bin/env python3
"""Fail fast on dataset or manifest inconsistencies relevant to modelling."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_source_files(cohort):
    # Hash the same (case-folded basename, file SHA-256) pairs as the v2 deposit.
    stata_files = list((ROOT / "respiratory_distress").rglob("*.dta"))
    require(len(stata_files) == 1, "Expected one source Stata file")
    paths = [ROOT / row["video_path"] for row in cohort] + stata_files
    hashes = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes.append((path.name.casefold(), digest.hexdigest()))
    encoded = json.dumps(sorted(hashes), ensure_ascii=True, separators=(",", ":")).encode("ascii")
    require(hashlib.sha256(encoded).hexdigest() ==
            "80da4b4bd4365a1ceb3a49c05b4f4cc0cdd6752fa9b21ff1cc778c77295fefd5",
            "Source file names or contents differ from the Mendeley version 2 inventory")
    print(f"Verified {len(paths)} source files against Mendeley version 2")


def main(cohort_only=False, verify_source=False):
    with (DERIVED / "cohort_manifest.csv").open(encoding="utf-8") as handle:
        cohort = list(csv.DictReader(handle))

    require(len(cohort) == 332, f"Expected 332 cohort rows, got {len(cohort)}")
    require(len({row['child_id'] for row in cohort}) == 332, "child_id is not unique")
    require(len({row['filename'] for row in cohort}) == 332, "filename is not unique")
    require(all((ROOT / row["video_path"]).is_file() for row in cohort), "Missing video path")
    require(Counter(row["wob_binary"] for row in cohort) == {"0": 265, "1": 67}, "Unexpected WoB class counts")
    require(Counter(row["facility_code"] for row in cohort) == {"1": 137, "2": 92, "3": 103}, "Unexpected facility counts")
    require(all(row["RR_method"] == "1" for row in cohort), "Non-manual RR method found")
    require(all(abs(float(row["fps"]) - 25.0) < 0.001 for row in cohort), "Unexpected frame rate")
    require(all(row["codec"] == "h264" for row in cohort), "Unexpected video codec")
    if verify_source:
        verify_source_files(cohort)
    if cohort_only:
        print(f"Validated {len(cohort)} cohort members")
        return
    with (DERIVED / "granular_annotations.csv").open(encoding="utf-8") as handle:
        granular = list(csv.DictReader(handle))
    require(len(granular) == 50, f"Expected 50 granular rows, got {len(granular)}")
    require(sum(row["excluded"] == "1" for row in granular) == 2, "Expected two granular exclusions")
    require(sum(row["excluded"] == "0" for row in granular) == 48, "Expected 48 rows without the source exclusion flag")
    require(sum(row["usable"] == "1" for row in granular) == 50, "Expected all 50 granular rows to be usable")
    cohort_children = {row["child_id"] for row in cohort}
    require(all(row["child_id"] in cohort_children for row in granular), "Unlinked granular child")

    report = {
        "status": "PASS",
        "cohort_rows": len(cohort),
        "wob_counts": Counter(row["wob_binary"] for row in cohort),
        "granular_rows": len(granular),
        "granular_usable": 50,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-only", action="store_true")
    parser.add_argument("--verify-source", action="store_true", help="Verify all input files against the version 2 deposit")
    args = parser.parse_args()
    main(args.cohort_only, args.verify_source)
