"""Child-level AUC comparisons and probability calibration summaries."""

import numpy as np
import pandas as pd


def ece(y, p, bins=10):
    data = pd.DataFrame({"y": y, "p": p}).sort_values("p")
    data["bin"] = pd.qcut(np.arange(len(data)), q=bins, labels=False)
    grouped = (
        data.groupby("bin")
        .agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"))
        .reset_index()
    )
    value = float(
        np.sum(grouped.n / len(data) * np.abs(grouped.observed - grouped.predicted))
    )
    return value, grouped


def ranked_pairs(predictions, y):
    pos, neg = predictions[:, y == 1], predictions[:, y == 0]
    diff = pos[:, :, None] - neg[:, None, :]
    return np.mean((diff > 0) + 0.5 * (diff == 0), axis=0)


def bootstrap_weights(y, site, value, n, rng):
    sites = site[y == value]
    out = np.zeros((n, len(sites)))
    for s in sorted(set(sites)):
        subset = sites == s
        count = subset.sum()
        out[:, subset] = rng.multinomial(count, np.full(count, 1.0 / count), n)
    return out


def stats(cohort, predictions, protocol, n, reference="paper_rr_guided"):
    site = cohort.facility_code.to_numpy()
    y = cohort.wob_binary.to_numpy()
    sp, sn = site[y == 1], site[y == 0]
    same = sp[:, None] == sn[None, :]
    masks = {
        "pooled": np.ones(same.shape, bool),
        "within_facility_pairs": same,
        "between_facility_pairs": ~same,
    }
    for s in sorted(set(site)):
        masks["facility_" + str(s)] = (sp[:, None] == s) & (sn[None, :] == s)
    rng = np.random.default_rng(20261211)
    wp = bootstrap_weights(y, site, 1, n, rng)
    wn = bootstrap_weights(y, site, 0, n, rng)
    rows = []
    base = ranked_pairs(predictions[reference], y)
    for name, p in predictions.items():
        assert np.isfinite(p).all()
        matrix = ranked_pairs(p, y)
        for subset, mask in masks.items():
            denom = mask.sum()  # stratum counts preserved by resampling
            boot = ((wp @ (matrix * mask)) * wn).sum(axis=1) / denom
            delta = ((wp @ ((matrix - base) * mask)) * wn).sum(axis=1) / denom
            rows.append(
                dict(
                    protocol=protocol,
                    model=name,
                    comparison=subset,
                    pairs=int(denom),
                    auc=matrix[mask].mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                    paired_difference=(matrix - base)[mask].mean(),
                    diff_low=np.quantile(delta, 0.025),
                    diff_high=np.quantile(delta, 0.975),
                )
            )
    return rows
