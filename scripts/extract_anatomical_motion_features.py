#!/usr/bin/env python3
"""Extract adaptive torso-surface regional motion and quality features.

The videos frequently crop out head and limbs, making generic pose tracking
unreliable. This extractor instead finds the dominant central skin/torso region,
measures motion in four normalized zones, and preserves mask stability as a
quality signal. Zones are orientation-agnostic and must not be called anatomical
organs without manual validation.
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

from extract_optical_flow_features import ROOT, respiratory_spectrum, safe_summary


MANIFEST = ROOT / "data" / "derived" / "cohort_manifest.csv"
DEFAULT_CACHE = ROOT / "artifacts" / "features" / "torso_zones_v1"
OUTPUT = ROOT / "data" / "derived" / "torso_zone_motion_features.csv"
ZONES = ("top", "bottom", "left", "right")


def torso_mask(frame):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask_y = cv2.inRange(ycrcb, np.array([15, 118, 68]), np.array([255, 190, 155]))
    mask_h = cv2.inRange(hsv, np.array([0, 18, 20]), np.array([35, 255, 255]))
    mask = cv2.bitwise_and(mask_y, mask_h)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return np.zeros(mask.shape, np.uint8), None
    height, width = mask.shape
    centre = np.array([width / 2, height / 2])
    candidates = []
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        distance = np.linalg.norm((centroids[label] - centre) / np.array([width, height]))
        candidates.append((area * max(0.1, 1 - distance), label))
    label = max(candidates)[1]
    selected = (labels == label).astype(np.uint8)
    x, y, w, h, area = stats[label]
    if area < 0.03 * width * height:
        return selected, None
    return selected, (int(x), int(y), int(w), int(h))


def region_masks(mask, box):
    x, y, w, h = box
    yy, xx = np.indices(mask.shape)
    base = mask.astype(bool)
    return {
        "top": base & (yy < y + h / 2),
        "bottom": base & (yy >= y + h / 2),
        "left": base & (xx < x + w / 2),
        "right": base & (xx >= x + w / 2),
    }


def extract_one(task):
    child_id, relative_path, cache_dir, target_width, stride = task
    destination = Path(cache_dir) / f"{child_id}.json"
    if destination.exists():
        return child_id, "cached"
    capture = cv2.VideoCapture(str(ROOT / relative_path))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS)); expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    effective_fps = source_fps / stride
    previous_gray = previous_mask = None
    frame_number = -1; used = 0; valid_masks = 0
    series = {f"zone_{zone}_{axis}": [] for zone in ZONES for axis in ("dx", "dy", "motion")}
    diagnostics = {key: [] for key in ("mask_coverage", "bbox_coverage", "centroid_x", "centroid_y", "mask_iou", "camera_motion", "unmasked_motion")}

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_number += 1
        if frame_number % stride:
            continue
        height, width = frame.shape[:2]; scaled_height = max(32, round(height * target_width / width))
        small = cv2.resize(frame, (target_width, scaled_height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask, box = torso_mask(small)
        diagnostics["mask_coverage"].append(float(mask.mean()))
        if box is None:
            diagnostics["bbox_coverage"].append(0.0); diagnostics["centroid_x"].append(np.nan); diagnostics["centroid_y"].append(np.nan)
        else:
            x, y, w, h = box; valid_masks += 1
            diagnostics["bbox_coverage"].append(float(w * h / (target_width * scaled_height)))
            moments = cv2.moments(mask)
            diagnostics["centroid_x"].append(float(moments["m10"] / max(moments["m00"], 1) / target_width))
            diagnostics["centroid_y"].append(float(moments["m01"] / max(moments["m00"], 1) / scaled_height))
        if previous_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(previous_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            global_flow = np.median(flow.reshape(-1, 2), axis=0); residual = flow - global_flow
            magnitude = np.linalg.norm(residual, axis=2)
            diagnostics["camera_motion"].append(float(np.linalg.norm(global_flow)))
            diagnostics["unmasked_motion"].append(float(magnitude.mean()))
            intersection = (mask > 0) & (previous_mask > 0)
            union = (mask > 0) | (previous_mask > 0)
            diagnostics["mask_iou"].append(float(intersection.sum() / max(union.sum(), 1)))
            current_box = box
            if current_box is not None and intersection.sum() > 25:
                zones = region_masks(intersection.astype(np.uint8), current_box)
                for zone, region in zones.items():
                    if region.sum() < 10:
                        values = (np.nan, np.nan, np.nan)
                    else:
                        values = (float(residual[..., 0][region].mean()), float(residual[..., 1][region].mean()), float(magnitude[region].mean()))
                    for axis, value in zip(("dx", "dy", "motion"), values):
                        series[f"zone_{zone}_{axis}"].append(value)
            else:
                for key in series:
                    series[key].append(np.nan)
        previous_gray, previous_mask = gray, mask
        used += 1
    capture.release()

    features = {"child_id": str(child_id), "feature_version": "torso_zones_v1", "sampled_frames": used, "effective_fps": effective_fps, "mask_valid_fraction": valid_masks / max(used, 1), "decode_fraction": (frame_number + 1) / expected if expected else np.nan}
    for key, values in diagnostics.items():
        finite = np.asarray(values, float); finite = finite[np.isfinite(finite)]
        features.update(safe_summary(finite, key))
    for key, values in series.items():
        x = np.asarray(values, float)
        if np.any(np.isfinite(x)):
            index = np.arange(len(x)); good = np.isfinite(x)
            x = np.interp(index, index[good], x[good])
        features.update(safe_summary(x[np.isfinite(x)], key))
        features.update(respiratory_spectrum(x, effective_fps, key))
    for axis in ("dx", "dy", "motion"):
        for a, b, name in (("top", "bottom", "tb"), ("left", "right", "lr")):
            x = np.asarray(series[f"zone_{a}_{axis}"], float); y = np.asarray(series[f"zone_{b}_{axis}"], float)
            good = np.isfinite(x) & np.isfinite(y)
            features[f"zone_{name}_{axis}_corr"] = float(np.corrcoef(x[good], y[good])[0, 1]) if good.sum() > 10 and np.std(x[good]) > 0 and np.std(y[good]) > 0 else np.nan
            features[f"zone_{name}_{axis}_absdiff"] = float(np.mean(np.abs(x[good] - y[good]))) if good.any() else np.nan
    camera = features.get("camera_motion_mean", np.nan); local = np.nanmean([features.get(f"zone_{zone}_motion_mean", np.nan) for zone in ZONES])
    features["tracking_contamination_ratio"] = float(camera / (local + 1e-6)) if np.isfinite(camera) and np.isfinite(local) else np.nan
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp"); temporary.write_text(json.dumps(features, allow_nan=True)); os.replace(temporary, destination)
    return child_id, "extracted"


def merge(cache_dir):
    rows = [json.loads(path.read_text()) for path in sorted(Path(cache_dir).glob("*.json"))]
    fields = list(rows[0])
    if any(set(row) != set(fields) for row in rows):
        raise ValueError("Torso-zone feature schemas differ")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print(f"Merged {len(rows)} rows into {OUTPUT}")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1)); parser.add_argument("--width", type=int, default=192); parser.add_argument("--stride", type=int, default=5); parser.add_argument("--limit", type=int); parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE); args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(MANIFEST.open())); rows = rows[:args.limit] if args.limit else rows
    tasks = [(row["child_id"], row["video_path"], str(args.cache_dir), args.width, args.stride) for row in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(extract_one, task) for task in tasks]
        for number, future in enumerate(as_completed(futures), 1):
            child, status = future.result()
            if number % 10 == 0 or number == len(tasks): print(f"{number}/{len(tasks)} (child {child}: {status})", flush=True)
    merge(args.cache_dir)


if __name__ == "__main__":
    main()
