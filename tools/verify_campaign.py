"""Compare freshly generated aggregate outputs to the versioned campaign release."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    "age": {"age_sensitivity": ["analysis", "model", "metric"],
            "age_sensitivity_counts": ["age_group", "facility"],
            "age_sensitivity_paired": ["contrast", "model", "metric"]},
    "comparators": {"age_sensitivity_comparators": ["analysis", "model", "metric"]},
    "campaign": {"replication_campaign": ["run", "model", "metric"],
                 "replication_campaign_ranking": ["run"],
                 "replication_campaign_splits": ["run"],
                 "replication_campaign_videomae_features": ["comparison"]},
}


def verify(family):
    dirname = "replication_campaign" if family == "campaign" else "age_sensitivity"
    for name, keys in FAMILIES[family].items():
        frames = []
        for directory in (ROOT / "results", ROOT / "outputs" / dirname):
            frame = pd.read_csv(directory / (name + ".csv"))
            frames.append(frame.set_index(keys, verify_integrity=True).sort_index())
        pd.testing.assert_frame_equal(*frames, check_exact=False, atol=5e-9, rtol=0)
        print(f"{name}: {len(frames[0])} aggregate rows matched")


def verify_age_repeat(second):
    first = ROOT / "outputs/age_sensitivity"
    def read(folder, name, keys):
        data = pd.read_csv(folder / name, dtype={"child_id": str}, float_precision="round_trip")
        return data.set_index(keys, verify_integrity=True).sort_index()

    keys = ["condition", "repeat", "outer_fold", "child_id"]
    wob = [read(d, "temporal_adapter/predictions.csv", keys) for d in (first, second)]
    pd.testing.assert_frame_equal(*wob, check_exact=True)
    cohort = [read(d, "derived/cohort_manifest.csv", ["child_id"]) for d in (first, second)]
    pd.testing.assert_frame_equal(*cohort, check_exact=True)
    rr = [read(d, "rr_predictions.csv", ["child_id"]) for d in (first, second)]
    pd.testing.assert_frame_equal(*rr, rtol=0, atol=1e-10, check_exact=False)
    if not rr[0].index.equals(cohort[0].index) or not cohort[0].age.between(2,59).all():
        raise ValueError("Repeated RR fits must cover the eligible cohort")
    cutoff = np.where(cohort[0].age < 12, 50, 40)
    np.testing.assert_array_equal(rr[0].predicted_rr >= cutoff, rr[1].predicted_rr >= cutoff)
    error = (rr[0].predicted_rr - rr[1].predicted_rr).abs().max()
    print(f"{len(wob[0])} temporal records identical; {len(rr[0])} fast-breathing decisions identical; "
          f"maximum absolute RR difference {error:.5g} breaths/min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=["all", *FAMILIES], default="all")
    parser.add_argument("--age-repeat", type=Path, help="Compare a second complete age fit with outputs/age_sensitivity")
    args = parser.parse_args()
    if args.age_repeat:
        verify_age_repeat(args.age_repeat)
    else:
        for group in FAMILIES if args.section == "all" else (args.section,):
            verify(group)
