"""Compare freshly generated aggregate outputs to the versioned campaign release."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    "age": {"age_sensitivity": ["analysis", "model", "metric"],
            "age_sensitivity_counts": ["age_group", "facility"],
            "age_sensitivity_paired": ["contrast", "model", "metric"]},
    "comparators": {"age_sensitivity_comparators": ["analysis", "model", "metric"]},
    "campaign": {"replication_campaign": ["run", "model", "metric"],
                 "replication_campaign_ranking": ["run"]},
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=["all", *FAMILIES], default="all")
    section = parser.parse_args().section
    for group in FAMILIES if section == "all" else (section,):
        verify(group)
