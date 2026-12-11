"""Agreement between recorded WOB and the workbook's derived recession endpoint."""
from pathlib import Path

import numpy as np
import pandas as pd


def estimates(actual, concern):
    tp = np.sum(actual & concern, axis=-1)
    fn = np.sum(actual & ~concern, axis=-1)
    fp = np.sum(~actual & concern, axis=-1)
    tn = np.sum(~actual & ~concern, axis=-1)
    n = tp + fn + fp + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
        observed = (tp + tn) / n
        expected = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n**2
        phi = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return {"sensitivity":sensitivity, "specificity":specificity,
                "balanced_accuracy":(sensitivity + specificity) / 2,
                "mcc":phi, "kappa":(observed - expected) / (1 - expected)}


def main():
    root = Path(__file__).resolve().parents[1]
    derived = root / "data/derived"
    cohort = pd.read_csv(derived / "cohort_manifest.csv")
    scores = pd.read_csv(derived / "granular_annotations.csv")
    frame = scores.merge(cohort[["child_id", "wob_binary"]], on="child_id", validate="one_to_one")
    fields = frame[["wob_binary", "granular_binary_concern"]]
    if len(fields) != 50 or not fields.isin([0, 1]).all().all():
        raise ValueError("Expected 50 complete paired binary outcomes")
    actual, concern = fields.to_numpy(bool).T
    index = np.random.default_rng(20260829).integers(0, len(actual), (10000, len(actual)))
    boot = estimates(actual[index], concern[index])
    rows = []
    for metric, value in estimates(actual, concern).items():
        low, high = np.nanpercentile(boot[metric], [2.5, 97.5])
        rows.append({"metric":metric, "estimate":value, "ci_low":low, "ci_high":high})
    out = root / "outputs/paper/tables"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "recession_agreement.csv", index=False)


if __name__ == "__main__":
    main()
