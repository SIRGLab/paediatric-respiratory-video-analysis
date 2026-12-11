"""Fit the revised clinic models and the prespecified age sensitivity on held-out children."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

from motion import read_bag, head
from rates import track_design, fit_correction
from paired import stats, bootstrap_weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_temporal_adapter import threshold, fit_calibrator, calibrate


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


def read(path):
    return pd.read_csv(path, dtype={"child_id": str})


def make_inputs(study, work, cohort):
    ids = cohort.index
    tracks = pd.concat(
        [pd.read_csv(work / "track" / (child + ".csv")) for child in ids],
        ignore_index=True,
    )
    flows = (
        read(study / "data/derived/optical_flow_features.csv")
        .set_index("child_id")
        .loc[ids]
    )
    cadence, correction, _ = track_design(tracks, flows)
    projection = np.linalg.qr(np.random.default_rng(3011).normal(size=(512, 64)))[
        0
    ].astype("f4")
    pooled, motion = [], []
    for child, rate in zip(ids, cadence):
        features, _ = read_bag(work / "traces" / (child + ".npz"), rate)
        with np.load(
            study / "artifacts/features/r3d18_dense_contiguous_v1" / (child + ".npz")
        ) as cache:
            sequence = cache["sequence"].astype("f4") @ projection
        pooled.append(np.r_[sequence.mean(axis=0), sequence.std(axis=0)])
        motion.append(features)
    motion = np.stack(motion)
    video = np.column_stack(
        [pooled, np.median(motion, axis=1), np.quantile(motion, 0.90, axis=1)]
    )
    if len(ids) != 332 or not ids.is_unique or not np.isfinite(video).all():
        raise ValueError("Expected a complete 332-child feature matrix")
    return cadence, correction, video


def rr_predictions(cohort, cadence, x, study):
    rows = []
    for name, eligible, directory in [
        ("all", cohort, "optical_flow_baseline"),
        ("age_2to59", cohort[cohort.age >= 2], "age_sensitivity"),
    ]:
        ref = (
            read(study / "outputs" / directory / "rr_predictions.csv")
            .set_index("child_id")
            .loc[eligible.index]
        )
        if not np.array_equal(
            ref.actual_rr, eligible.respiratory_rate
        ) or not np.array_equal(ref.held_out_facility, eligible.facility_code):
            raise ValueError("RR comparator reports different outcomes or facility")
        y = eligible.respiratory_rate.to_numpy()
        indices = cohort.index.get_indexer(eligible.index)
        rates = cadence[indices]
        features = x[indices]
        pred = np.full(len(eligible), np.nan)
        for site in sorted(eligible.facility_code.unique()):
            test = (eligible.facility_code == site).to_numpy()
            pred[test] = rates[test] + fit_correction(
                features[~test], y[~test] - rates[~test], features[test], n_jobs=1
            )
        rows.append(
            pd.DataFrame(
                dict(
                    cohort=name,
                    child_id=eligible.index,
                    actual_rr=y,
                    paper_forest=ref.predicted_rr,
                    ridge_median=rates,
                    ridge_corrected=pred,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def make_wob_predictions(cohort, x, study):
    data = study / "data/derived"
    outputs = study / "outputs"
    facility = outputs / "wob_model_experiments/facility_held_out"
    restricted = outputs / "age_sensitivity"
    designs = [
        ("child", data / "splits", outputs / "temporal_adapter", cohort),
        ("held_site", facility / "derived/splits", facility / "reference", cohort),
        (
            "age_2_59",
            restricted / "derived/splits",
            restricted / "temporal_adapter",
            cohort[cohort.age >= 2],
        ),
    ]
    y = cohort.wob_binary.to_numpy()
    history = (cohort.diff_breath_history == 1).astype(int).to_numpy()
    if not cohort.diff_breath_history.isin([1, 2]).all():
        raise ValueError("Invalid history code")
    parts = []
    for name, splits, refdir, eligible in designs:
        outer, inner = [
            read(splits / ("wob_" + k + ".csv")) for k in ("outer", "inner")
        ]
        paper = (
            read(refdir / "predictions.csv")
            .query("condition == 'temporal_rr_guided'")
            .set_index(["repeat", "outer_fold", "child_id"])
        )
        for (repeat, fold), group in outer.groupby(["repeat", "outer_fold"]):
            if not group.child_id.is_unique or set(group.child_id) != set(
                eligible.index
            ):
                raise ValueError("Split does not match eligible children")
            train = cohort.index.get_indexer(
                group.loc[group.partition == "train", "child_id"]
            )
            test = cohort.index.get_indexer(
                group.loc[group.partition == "test", "child_id"]
            )
            if np.intersect1d(train, test).size or len(train) + len(test) != len(
                eligible
            ):
                raise ValueError("Invalid outer partition")
            if name == "held_site" and set(cohort.facility_code.iloc[test]) & set(
                cohort.facility_code.iloc[train]
            ):
                raise ValueError("Facility leakage")
            inner_fit = inner[(inner.repeat == repeat) & (inner.outer_fold == fold)]
            val_rows, pred_rows = [], []
            for _, g in inner_fit.groupby("inner_fold"):
                fit = cohort.index.get_indexer(g.loc[g.partition == "fit", "child_id"])
                val = cohort.index.get_indexer(
                    g.loc[g.partition == "validation", "child_id"]
                )
                if sorted(np.r_[fit, val]) != sorted(train):
                    raise ValueError("Invalid inner partition")
                val_rows.extend(val)
                pred_rows.extend(head(x, y, fit).predict_proba(x[val])[:, 1])
            if sorted(val_rows) != sorted(train):
                raise ValueError(
                    "Development predictions must cover each training child once"
                )
            cut = threshold(y[val_rows], np.asarray(pred_rows))
            calibration = fit_calibrator(y[val_rows], np.asarray(pred_rows))
            p = head(x, y, train).predict_proba(x[test])[:, 1]
            conditional = head(x, y, train[history[train] == 1]).predict_proba(x[test])[
                :, 1
            ]
            ref = paper.loc[(repeat, fold)].loc[cohort.index[test]]
            if not np.array_equal(ref.actual_wob, y[test]):
                raise ValueError("Test reference mismatch")
            parts.append(
                pd.DataFrame(
                    dict(
                        protocol=name,
                        repeat=repeat,
                        outer_fold=fold,
                        child_id=cohort.index[test],
                        actual_wob=y[test],
                        direct_video=p,
                        direct_calibrated=calibrate(calibration, p),
                        threshold=cut,
                        predicted_wob=(p >= cut).astype(int),
                        paper_rr_guided=ref.probability_wob.to_numpy(),
                        history_only=history[test],
                        history_conditional=0.5 * (history[test] + conditional),
                    )
                )
            )
    return pd.concat(parts, ignore_index=True)


def wob_report(predictions, cohort, out):
    auc, metrics, calibration = [], [], []
    for protocol, block in predictions.groupby("protocol", sort=False):
        current = cohort.loc[cohort.index.isin(block.child_id)]
        y = current.wob_binary.to_numpy()
        sites = current.facility_code.to_numpy()

        def matrix(field):
            values = (
                block.pivot(index="repeat", columns="child_id", values=field)
                .loc[:, current.index]
                .to_numpy()
            )
            if not np.isfinite(values).all():
                raise ValueError("Incomplete outer predictions")
            return values

        p = {
            k: matrix(k)
            for k in (
                "paper_rr_guided",
                "direct_video",
                "direct_calibrated",
                "history_only",
                "history_conditional",
            )
        }
        auc.extend(stats(current, p, protocol, 4000))
        # Use the same site/outcome-stratified child multiplicities for every repeat.
        rng = np.random.default_rng(20261211)
        wp = bootstrap_weights(y, sites, 1, 4000, rng)
        wn = bootstrap_weights(y, sites, 0, 4000, rng)
        decisions = matrix("predicted_wob")

        def measures(tp, tn):
            fn, fp = sum(y == 1) - tp, sum(y == 0) - tn

            def fraction(numerator, denominator):
                return np.divide(
                    numerator,
                    denominator,
                    out=np.full(numerator.shape, np.nan, dtype=float),
                    where=denominator > 0,
                )

            return dict(
                sensitivity=tp / (tp + fn),
                specificity=tn / (tn + fp),
                balanced_accuracy=0.5 * (tp / (tp + fn) + tn / (tn + fp)),
                ppv=fraction(tp, tp + fp),
                npv=fraction(tn, tn + fn),
                accuracy=(tp + tn) / len(y),
            )

        points = measures(
            decisions[:, y == 1].sum(axis=1), (1 - decisions[:, y == 0]).sum(axis=1)
        )
        boots = measures(wp @ decisions[:, y == 1].T, wn @ (1 - decisions[:, y == 0]).T)
        for metric, value in points.items():
            distribution = boots[metric].mean(axis=1)
            valid = distribution[np.isfinite(distribution)]
            lo, hi = (
                np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            )
            metrics.append(
                dict(
                    protocol=protocol,
                    children=len(y),
                    repeats=len(decisions),
                    metric=metric,
                    estimate=value.mean(),
                    low=lo,
                    high=hi,
                )
            )
        weights = np.empty((len(wp), len(y)))
        weights[:, y == 1] = wp
        weights[:, y == 0] = wn
        average_precision = []
        for row in p["direct_video"]:
            order = np.argsort(-row, kind="stable")
            labels = y[order]
            ends = np.r_[np.flatnonzero(np.diff(row[order]) != 0), len(y) - 1]
            weighted = weights[:, order]
            n_selected = np.cumsum(weighted, axis=1)[:, ends]
            positives = np.cumsum(weighted * labels, axis=1)[:, ends]
            precision = np.divide(
                positives,
                n_selected,
                out=np.zeros_like(positives),
                where=n_selected > 0,
            )
            recall_step = np.diff(positives, axis=1, prepend=0) / sum(y == 1)
            average_precision.append((precision * recall_step).sum(axis=1))
        lo, hi = np.quantile(np.mean(average_precision, axis=0), [0.025, 0.975])
        metrics.append(
            dict(
                protocol=protocol,
                children=len(y),
                repeats=len(decisions),
                metric="average_precision",
                estimate=np.mean(
                    [average_precision_score(y, row) for row in p["direct_video"]]
                ),
                low=lo,
                high=hi,
            )
        )
        for name in ("direct_video", "direct_calibrated"):
            scores = p[name]
            calibration.append(
                dict(
                    protocol=protocol,
                    model=name,
                    children=len(y),
                    brier=np.mean((scores - y) ** 2),
                    ece_10_equal_count=np.mean([ece(y, row)[0] for row in scores]),
                )
            )
    for rows, name in (
        (auc, "wob_auc"),
        (metrics, "wob_operating"),
        (calibration, "wob_calibration"),
    ):
        pd.DataFrame(rows).to_csv(
            out / (name + ".csv"), index=False, float_format="%.7f"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "work", "out"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    a.work.mkdir(exist_ok=True, parents=True)
    a.out.mkdir(exist_ok=True, parents=True)
    cohort = read(a.study / "data/derived/cohort_manifest.csv").set_index("child_id")
    cadence, features, x = make_inputs(a.study, a.work, cohort)
    rr = rr_predictions(cohort, cadence, features, a.study)
    rr.to_csv(a.work / "rr_predictions.csv", index=False)
    wob = make_wob_predictions(cohort, x, a.study)
    wob.to_csv(a.work / "wob_predictions.csv", index=False)
    wob_report(wob, cohort, a.out)


if __name__ == "__main__":
    os.umask(0o077)
    main()
