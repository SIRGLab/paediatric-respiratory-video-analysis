"""Direct WOB model features and regularised probability head."""

from itertools import repeat

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

REGIONS = [(y, y + 2, x, x + 2) for y in (1, 3) for x in (1, 3, 5)]


def read_bag(path, rate):
    with np.load(path) as data:
        g = data["grid"].astype(float)
        fs = float(data["fs"])
    lo, hi = np.percentile(g, [2, 98], axis=0)
    if rate is None:
        band = [10 / 60, 120 / 60]
    else:
        f = rate / 60.0
        band = [max(0.1, 0.65 * f), min(0.44 * fs, 1.55 * f)]
    sos = butter(
        2,
        band,
        fs=fs,
        btype="bandpass",
        output="sos",
    )
    flow = sosfiltfilt(sos, np.clip(g, lo, hi), axis=0)
    dx, dy = flow[..., 0], flow[..., 1]
    xx, xy = np.gradient(dx, axis=2), np.gradient(dx, axis=1)
    yx, yy = np.gradient(dy, axis=2), np.gradient(dy, axis=1)
    strain = xx + yy
    analytic = hilbert(strain, axis=0)
    global_motion = np.sqrt((flow**2).sum(axis=-1)).mean(axis=(1, 2))
    width, stride = round(8 * fs), round(4 * fs)
    starts = np.linspace(0, len(g) - width, 14).round().astype(int)
    if len(g) < width or stride <= 0:
        raise ValueError("Incomplete video")
    features, times = [], []
    for start in starts:
        t = slice(start, start + width)
        spatial_scale = global_motion[t].mean() + 1e-7
        for i, (top, bottom, left, right) in enumerate(REGIONS):
            inside = np.zeros(strain.shape[1:], bool)
            inside[top:bottom, left:right] = True
            ring = np.zeros_like(inside)
            ring[top - 1 : bottom + 1, left - 1 : right + 1] = True
            ring &= ~inside
            a, b = (
                analytic[t][:, inside].mean(axis=1),
                analytic[t][:, ring].mean(axis=1),
            )
            am, bm = abs(a), abs(b)
            phase = (a * b.conj()).real / (am * bm + 1e-8)
            feat = [
                am.mean() / spatial_scale,
                bm.mean() / spatial_scale,
                np.mean(abs(a - b)) / spatial_scale,
                phase.mean(),
                np.quantile(phase, 0.1),
                np.mean(phase < -0.4),
                am.std() / (am.mean() + 1e-8),
            ]
            if rate is not None:
                feat.insert(0, rate)
            for z in [xx, yy, xy + yx, xy - yx, dx, dy]:
                v = z[t][:, inside]
                feat.extend(
                    [
                        np.log1p(np.abs(v).mean()),
                        np.quantile(abs(v), 0.9) / spatial_scale,
                    ]
                )
            features.append(feat)
            times.append(((start + 1) / fs, (start + width) / fs, i))
    return np.asarray(features), np.asarray(times)


def video_design(study, work, ids, cadence):
    """Pool clip embeddings and local motion summaries in model input order."""
    projection = np.linalg.qr(np.random.default_rng(3011).normal(size=(512, 64)))[
        0
    ].astype("f4")
    pooled, motion = [], []
    rates = repeat(None) if cadence is None else cadence
    for child, rate in zip(ids, rates):
        features, _ = read_bag(work / "traces" / (child + ".npz"), rate)
        with np.load(
            study / "artifacts/features/r3d18_dense_contiguous_v1" / (child + ".npz")
        ) as cache:
            sequence = cache["sequence"].astype("f4") @ projection
        pooled.append(np.r_[sequence.mean(axis=0), sequence.std(axis=0)])
        motion.append(features)
    motion = np.stack(motion)
    return np.column_stack(
        [pooled, np.median(motion, axis=1), np.quantile(motion, 0.90, axis=1)]
    )


def head(x, y, idx):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=0.025, max_iter=500)
    ).fit(x[idx], y[idx])
