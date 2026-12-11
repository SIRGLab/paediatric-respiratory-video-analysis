"""Site-stratified paired child bootstrap for the primary corrected RR estimator and benchmark."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from rates import SEED


def metrics(y, q, threshold):
    d = q - y
    positive = y >= threshold
    pred = q >= threshold
    return np.array(
        [
            abs(d).mean(),
            np.sqrt(np.mean(d * d)),
            d.mean(),
            pred[positive].mean(),
            (~pred[~positive]).mean(),
            roc_auc_score(positive, q - threshold),
        ]
    )


def main():
    p = argparse.ArgumentParser()
    for arg in ["study", "private", "out"]:
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    cohort = pd.read_csv(
        args.study / "data/derived/cohort_manifest.csv", dtype={"child_id": str}
    ).set_index("child_id")
    rows = []
    for age_group in ("all", "age_2to59"):
        q = (
            pd.read_csv(args.private / "rr_predictions.csv", dtype={"child_id": str})
            .query("cohort == @age_group")
            .set_index("child_id")
        )
        obs = cohort.loc[q.index]
        Y = obs.respiratory_rate.to_numpy()
        thresh = np.where(obs.age < 2, 60, np.where(obs.age < 12, 50, 40))
        site = obs.facility_code.to_numpy()
        rng = np.random.default_rng(SEED)
        samples = np.concatenate(
            [
                rng.choice(
                    np.flatnonzero(site == s), (4000, sum(site == s)), replace=True
                )
                for s in np.unique(site)
            ],
            axis=1,
        )
        methods = ["paper_forest", "ridge_corrected"]
        all_stats = []
        observed = []
        for name in methods:
            values = q[name].to_numpy()
            observed.append(metrics(Y, values, thresh))
            all_stats.append(
                np.array([metrics(Y[ix], values[ix], thresh[ix]) for ix in samples])
            )
        all_stats.append(all_stats[1] - all_stats[0])
        observed.append(observed[1] - observed[0])
        for name, point, values in zip(
            methods + ["paired_change"], observed, all_stats
        ):
            ci = np.percentile(values, [2.5, 97.5], axis=0)
            for idx, metric in enumerate(
                ["mae", "rmse", "bias", "sensitivity", "specificity", "fast_roc_auc"]
            ):
                rows.append(
                    dict(
                        cohort=age_group,
                        method=name,
                        n=len(q),
                        metric=metric,
                        estimate=point[idx],
                        ci_low=ci[0, idx],
                        ci_high=ci[1, idx],
                    )
                )
    pd.DataFrame(rows).to_csv(
        args.out / "rr_intervals.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    main()
