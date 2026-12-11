"""Cadence features and the development-fitted residual regressor."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

SEED = 20260829


def ridge_candidates(frame):
    return frame[
        [
            f"{region}_{window}_track"
            for region in ["upper", "regions", "grid", "combined"]
            for window in [9, 16, 26]
        ]
    ].to_numpy()


def track_design(z, flows):
    chest = flows.chest_vertical_peak_bpm.to_numpy()
    broad = ridge_candidates(z)
    anchor = np.median(broad, axis=1)
    # Use only video measurements for RR. Age enters the separate classifier only to determine the study cutoff.
    detail = flows[
        [
            s
            for s in flows
            if s.endswith(("peak_bpm", "spectral_entropy", "peak_prominence"))
        ]
    ].to_numpy()
    features = np.column_stack(
        [z.to_numpy(), broad - anchor[:, None], chest, chest - anchor, detail]
    )
    return anchor, features, broad


def fit_correction(x, y_residual, evaluation_x, n_jobs=2):
    trees = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            max_features=0.65,
            n_jobs=n_jobs,
            random_state=SEED,
        ),
    )
    return trees.fit(x, y_residual).predict(evaluation_x)
