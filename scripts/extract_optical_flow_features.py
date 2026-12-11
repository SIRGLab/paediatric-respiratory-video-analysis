#!/usr/bin/env python3
"""Extract compact optical-flow, physiology, and quality features from videos.

The extractor streams frames, downsamples in memory, and stores only aggregate
numeric features. Per-video JSON checkpoints make long runs safely resumable.
"""

import argparse
import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from scipy import signal


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "derived" / "cohort_manifest.csv"
DEFAULT_CACHE = ROOT / "artifacts" / "features" / "optical_flow_v1"
OUTPUT = ROOT / "data" / "derived" / "optical_flow_features.csv"


def safe_summary(values, prefix):
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return {f"{prefix}_{key}": float("nan") for key in ("mean", "std", "p10", "p50", "p90", "max")}
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x)),
        f"{prefix}_p10": float(np.percentile(x, 10)),
        f"{prefix}_p50": float(np.percentile(x, 50)),
        f"{prefix}_p90": float(np.percentile(x, 90)),
        f"{prefix}_max": float(np.max(x)),
    }


def respiratory_spectrum(values, sampling_rate, prefix):
    """Describe periodic energy in the plausible 12--120 bpm band."""
    x = np.asarray(values, dtype=np.float64)
    result = {
        f"{prefix}_peak_bpm": float("nan"),
        f"{prefix}_peak_power": float("nan"),
        f"{prefix}_peak_prominence": float("nan"),
        f"{prefix}_bandpower": float("nan"),
        f"{prefix}_spectral_entropy": float("nan"),
    }
    if x.size < max(32, int(sampling_rate * 10)) or not np.isfinite(x).all():
        return result
    x = signal.detrend(x)
    upper = min(2.0, sampling_rate * 0.45)
    if upper <= 0.2:
        return result
    sos = signal.butter(3, [0.2, upper], btype="bandpass", fs=sampling_rate, output="sos")
    filtered = signal.sosfiltfilt(sos, x)
    frequencies, power = signal.welch(filtered, fs=sampling_rate, nperseg=min(len(filtered), int(sampling_rate * 30)))
    keep = (frequencies >= 0.2) & (frequencies <= upper)
    frequencies, power = frequencies[keep], power[keep]
    if power.size == 0 or float(power.sum()) <= 0:
        return result
    peak = int(np.argmax(power))
    normalized = power / power.sum()
    entropy = -(normalized * np.log(normalized + 1e-12)).sum() / math.log(max(2, len(normalized)))
    baseline = float(np.median(power)) + 1e-12
    result.update({
        f"{prefix}_peak_bpm": float(frequencies[peak] * 60.0),
        f"{prefix}_peak_power": float(power[peak]),
        f"{prefix}_peak_prominence": float(power[peak] / baseline),
        f"{prefix}_bandpower": float(np.trapz(power, frequencies)),
        f"{prefix}_spectral_entropy": float(entropy),
    })
    return result


def correlation_features(chest, abdomen):
    a = np.asarray(chest, dtype=np.float64)
    b = np.asarray(abdomen, dtype=np.float64)
    if len(a) < 10 or np.std(a) == 0 or np.std(b) == 0:
        return {"chest_abdomen_corr": float("nan"), "chest_abdomen_absdiff_mean": float("nan")}
    return {
        "chest_abdomen_corr": float(np.corrcoef(a, b)[0, 1]),
        "chest_abdomen_absdiff_mean": float(np.mean(np.abs(a - b))),
    }


def extract_one(task):
    child_id, relative_path, cache_dir, target_width, stride = task
    destination = Path(cache_dir) / f"{child_id}.json"
    if destination.exists():
        return child_id, "cached", str(destination)

    path = ROOT / relative_path
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    effective_fps = source_fps / stride
    previous = None
    frame_number = -1
    used = 0
    series = {key: [] for key in (
        "global_dx", "global_dy", "camera_motion", "residual_motion",
        "chest_vertical", "abdomen_vertical", "chest_motion", "abdomen_motion",
        "brightness", "blur", "dark_fraction", "saturation_fraction",
    )}

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_number += 1
        if frame_number % stride:
            continue
        height, width = frame.shape[:2]
        scaled_height = max(32, round(height * target_width / width))
        small = cv2.resize(frame, (target_width, scaled_height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        series["brightness"].append(float(gray.mean()))
        series["blur"].append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
        series["dark_fraction"].append(float(np.mean(gray < 25)))
        series["saturation_fraction"].append(float(np.mean(gray > 245)))
        if previous is not None:
            flow = cv2.calcOpticalFlowFarneback(previous, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            # Median flow approximates camera/caregiver translation. Subtract it
            # before measuring local breathing motion.
            global_dx = float(np.median(flow[..., 0]))
            global_dy = float(np.median(flow[..., 1]))
            residual = flow - np.array([global_dx, global_dy], dtype=np.float32)
            magnitude = np.linalg.norm(residual, axis=2)
            y0, y1, y2 = int(0.20 * scaled_height), int(0.52 * scaled_height), int(0.86 * scaled_height)
            x0, x1 = int(0.15 * target_width), int(0.85 * target_width)
            chest = residual[y0:y1, x0:x1]
            abdomen = residual[y1:y2, x0:x1]
            series["global_dx"].append(global_dx)
            series["global_dy"].append(global_dy)
            series["camera_motion"].append(float(math.hypot(global_dx, global_dy)))
            series["residual_motion"].append(float(np.mean(magnitude)))
            series["chest_vertical"].append(float(np.mean(chest[..., 1])))
            series["abdomen_vertical"].append(float(np.mean(abdomen[..., 1])))
            series["chest_motion"].append(float(np.mean(np.linalg.norm(chest, axis=2))))
            series["abdomen_motion"].append(float(np.mean(np.linalg.norm(abdomen, axis=2))))
        previous = gray
        used += 1
    capture.release()

    features = {
        "child_id": str(child_id),
        "feature_version": "optical_flow_v1",
        "decoded_frames": frame_number + 1,
        "expected_frames": expected_frames,
        "sampled_frames": used,
        "source_fps": source_fps,
        "effective_fps": effective_fps,
        "decode_fraction": (frame_number + 1) / expected_frames if expected_frames else float("nan"),
    }
    for key, values in series.items():
        features.update(safe_summary(values, key))
    for key in ("chest_vertical", "abdomen_vertical", "chest_motion", "abdomen_motion", "residual_motion"):
        features.update(respiratory_spectrum(series[key], effective_fps, key))
    features.update(correlation_features(series["chest_vertical"], series["abdomen_vertical"]))
    # A transparent quality proxy for baselines, not a human reliability label.
    camera = np.asarray(series["camera_motion"], dtype=float)
    residual = np.asarray(series["residual_motion"], dtype=float)
    features["motion_contamination_ratio"] = float(np.mean(camera) / (np.mean(residual) + 1e-6)) if camera.size else float("nan")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(features, allow_nan=True), encoding="utf-8")
    os.replace(temporary, destination)
    return child_id, "extracted", str(destination)


def merge(cache_dir):
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(Path(cache_dir).glob("*.json"))]
    if not payloads:
        raise RuntimeError("No cached features to merge")
    fields = list(payloads[0])
    for payload in payloads:
        if set(payload) != set(fields):
            raise ValueError(f"Feature schema mismatch for child {payload.get('child_id')}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(payloads)
    print(f"Merged {len(payloads)} rows into {OUTPUT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N rows for a smoke test")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit:
        rows = rows[:args.limit]
    tasks = [(row["child_id"], row["video_path"], str(args.cache_dir), args.width, args.stride) for row in rows]
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(extract_one, task) for task in tasks]
        for future in as_completed(futures):
            child_id, status, _ = future.result()
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(f"{completed}/{len(tasks)} complete (last child {child_id}: {status})", flush=True)
    merge(args.cache_dir)


if __name__ == "__main__":
    main()
