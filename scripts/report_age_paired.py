"""Paired changes from refitting on eligible children, evaluated on the same children."""
import numpy as np
import pandas as pd

from analyze_and_report import BOOTSTRAPS, SEED
from analyze_dense_whole_video import compare
from report_age_sensitivity import OUT, ROOT, age_groups, load
from train_temporal_adapter import CONDITIONS


def main():
    _, eligible = age_groups()
    ordered = sorted(eligible.child_id)
    full = ROOT / "outputs"
    rr = [load(path).set_index("child_id").loc[ordered] for path in
          (OUT / "rr_predictions.csv", full / "optical_flow_baseline/rr_predictions.csv")]
    if not np.array_equal(rr[0].actual_rr, rr[1].actual_rr):
        raise ValueError("Paired RR reference rates differ")
    errors = [(f.predicted_rr-f.actual_rr).abs().to_numpy() for f in rr]
    changes = errors[0]-errors[1]
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(changes, len(changes), replace=True).mean() for _ in range(BOOTSTRAPS)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows = [dict(model="RR forest", metric="mae", difference=changes.mean(), ci_low=lo, ci_high=hi)]
    models = [load(d / "temporal_adapter/predictions.csv") for d in (OUT, full)]
    for condition in CONDITIONS:
        candidate, reference = [f[(f.condition == condition) & f.child_id.isin(ordered)] for f in models]
        values = compare(candidate, reference)
        rows.extend(dict(model=condition, metric=metric, **res) for metric, res in values.items())
    frame = pd.DataFrame(rows)
    frame.insert(0, "contrast", "eligible_refit_minus_eligible_evaluation")
    frame.insert(2, "n", len(ordered))
    frame.to_csv(OUT / "age_sensitivity_paired.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
