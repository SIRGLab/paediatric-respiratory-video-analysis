"""Save fitted primary fold models and replay their held-out predictions locally."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd


def save_option():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-checkpoints", action="store_true")
    return parser.parse_args().save_checkpoints


def save(directory, name, payload):
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump(payload, temporary)
        os.replace(temporary, directory / name)
    finally:
        if temporary.exists():
            temporary.unlink()


def replay_rr():
    import run_optical_flow_baselines as optical
    data, columns = optical.load()
    data = data.set_index("child_id")
    saved = pd.read_csv(optical.OUT / "rr_predictions.csv", dtype={"child_id": str}).set_index("child_id")
    if len(saved) != 332 or not saved.index.is_unique or set(saved.index) != set(data.index):
        raise ValueError("Incomplete RR prediction index")
    for facility, group in saved.groupby("held_out_facility"):
        fitted = joblib.load(optical.OUT / "checkpoints" / f"facility-{facility}.joblib")
        features = data.loc[group.index, columns]
        np.testing.assert_array_equal(data.loc[group.index, "facility_code"], group.held_out_facility)
        np.testing.assert_allclose(fitted.predict(features), group.predicted_rr, atol=1e-10, rtol=0)
    print(f"Replayed {len(saved)} facility-held-out RR estimates")


def replay_temporal():
    import torch
    import train_temporal_adapter as temporal
    from report_temporal import validate_predictions

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    features = pd.read_csv(temporal.DERIVED / "optical_flow_features.csv", dtype={"child_id": str}).set_index("child_id")
    cohort = pd.read_csv(temporal.DERIVED / "cohort_manifest.csv", dtype={"child_id": str}).set_index("child_id")
    splits = pd.read_csv(temporal.DERIVED / "splits/wob_outer.csv", dtype={"child_id": str})
    test = splits.loc[splits.partition == "test"]
    saved = pd.read_csv(temporal.OUT / "predictions.csv", dtype={"child_id": str}, float_precision="round_trip")
    if set(saved.condition) != set(temporal.CONDITIONS):
        raise ValueError("Expected both temporal model conditions")
    for _, frame in saved.groupby("condition"):
        validate_predictions(frame, test, cohort)
    sequences = {}
    for child in features.index:
        with np.load(temporal.CACHE / f"{child}.npz") as entry:
            sequences[child] = entry["sequence"].astype(np.float32)
    max_probability_error = 0.0
    max_rate_error = 0.0
    for (condition, repeat, fold), group in saved.groupby(["condition", "repeat", "outer_fold"]):
        bundle = joblib.load(temporal.OUT / "checkpoints" / f"{condition}-{repeat}-{fold}.joblib")
        sequence = np.stack([sequences[child] for child in group.child_id])
        physiology = features.loc[group.child_id, bundle["features"]]
        probabilities, rates = [], []
        for state in bundle["models"]:
            normalized = ((sequence - state["mean"]) / state["std"]).astype(np.float32)
            motion = state["scaler"].transform(state["imputer"].transform(physiology)).astype(np.float32)
            model = temporal.TemporalAdapter(motion.shape[1], clips=sequence.shape[1]).to(device)
            model.load_state_dict(state["weights"])
            probability, rate = temporal.predict(model, normalized, motion, state["rr_mean"], state["rr_std"], device)
            probabilities.append(probability)
            rates.append(rate)
        raw = np.mean(probabilities, axis=0)
        calibrated = temporal.calibrate(bundle["calibrator"], raw)
        rate = np.mean(rates, axis=0)
        max_probability_error = max(max_probability_error,
                                    np.abs(raw - group.raw_probability_wob).max(),
                                    np.abs(calibrated - group.probability_wob).max())
        max_rate_error = max(max_rate_error, np.abs(rate - group.auxiliary_rr_prediction).max())
        np.testing.assert_allclose(raw, group.raw_probability_wob, rtol=0, atol=1e-5)
        np.testing.assert_allclose(calibrated, group.probability_wob, rtol=0, atol=1e-5)
        np.testing.assert_allclose(rate, group.auxiliary_rr_prediction, rtol=0, atol=1e-3)
        np.testing.assert_allclose(group.threshold, bundle["threshold"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(calibrated >= bundle["threshold"], group.predicted_wob)
    print(f"Replayed {len(saved)} held-out temporal estimates and decisions. "
          f"Maximum absolute differences: probability {max_probability_error:.3g}, auxiliary RR {max_rate_error:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", choices=["rr", "recorded-outcome", "both"], default="both")
    endpoint = parser.parse_args().endpoint
    if endpoint in ("rr", "both"):
        replay_rr()
    if endpoint in ("recorded-outcome", "both"):
        replay_temporal()
