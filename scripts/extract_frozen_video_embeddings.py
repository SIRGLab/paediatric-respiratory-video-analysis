#!/usr/bin/env python3
"""Extract label-independent frozen R3D-18 Kinetics embeddings.

Frames are sampled across the full minute, but only short clips are held in
memory. Each child is checkpointed independently for safe resumption.
"""

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.video import R3D_18_Weights, r3d_18


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "derived" / "cohort_manifest.csv"
CACHE = ROOT / "artifacts" / "features" / "r3d18_frozen_v1"
OUTPUT = ROOT / "data" / "derived" / "r3d18_frozen_features.csv"


def sample_indices(frame_count, clips=12, frames_per_clip=16, temporal_stride=4):
    span = (frames_per_clip - 1) * temporal_stride + 1
    if frame_count < span:
        raise ValueError(f"Video has only {frame_count} frames; need {span}")
    starts = np.linspace(0, frame_count - span, clips).round().astype(int)
    return [start + np.arange(frames_per_clip) * temporal_stride for start in starts]


def read_clips(path):
    probe = cv2.VideoCapture(str(path))
    frame_count = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    probe.release()
    groups = sample_indices(frame_count)
    wanted = {int(index) for group in groups for index in group}
    frames = {}
    capture = cv2.VideoCapture(str(path))
    current = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if current in wanted:
            frames[current] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        current += 1
    capture.release()
    if len(frames) != len(wanted):
        missing = sorted(wanted - set(frames))
        raise RuntimeError(f"Failed to decode {len(missing)} sampled frames from {path}")
    return [torch.from_numpy(np.stack([frames[int(index)] for index in group])) for group in groups]


def extract(model, preprocessing, clips, device, batch_size):
    outputs = []
    for start in range(0, len(clips), batch_size):
        # Transform accepts T,C,H,W uint8 and produces C,T,H,W float.
        batch = torch.stack([preprocessing(clip.permute(0, 3, 1, 2)) for clip in clips[start:start + batch_size]])
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            embedding = model(batch.to(device, non_blocking=True))
        outputs.append(embedding.float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def merge():
    paths = sorted(CACHE.glob("*.npz"), key=lambda path: int(path.stem))
    if not paths:
        raise RuntimeError("No embeddings found")
    rows = []
    for path in paths:
        payload = np.load(path)
        mean = payload["mean"]
        standard_deviation = payload["std"]
        row = {"child_id": path.stem, "feature_version": "r3d18_frozen_v1"}
        row.update({f"r3d_mean_{i:04d}": float(value) for i, value in enumerate(mean)})
        row.update({f"r3d_std_{i:04d}": float(value) for i, value in enumerate(standard_deviation)})
        rows.append(row)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"Merged {len(rows)} frozen embeddings into {OUTPUT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit:
        rows = rows[:args.limit]

    device = torch.device(args.device)
    weights = R3D_18_Weights.DEFAULT
    model = r3d_18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    preprocessing = weights.transforms()
    for number, row in enumerate(rows, 1):
        destination = CACHE / f"{row['child_id']}.npz"
        cache_has_sequence = False
        if destination.exists():
            with np.load(destination) as existing:
                cache_has_sequence = "sequence" in existing.files
        if cache_has_sequence:
            status = "cached"
        else:
            clips = read_clips(ROOT / row["video_path"])
            embedding = extract(model, preprocessing, clips, device, args.batch_size)
            temporary = destination.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                mean=embedding.mean(axis=0), std=embedding.std(axis=0),
                sequence=embedding.astype(np.float16), clips=embedding.shape[0],
            )
            os.replace(temporary, destination)
            status = "extracted"
        if number % 10 == 0 or number == len(rows):
            print(f"{number}/{len(rows)} complete (child {row['child_id']}: {status})", flush=True)
    merge()


if __name__ == "__main__":
    main()
