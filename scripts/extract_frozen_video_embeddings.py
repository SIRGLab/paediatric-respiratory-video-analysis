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


def read_clips(path, preprocessing):
    """Transform the original sampled frames a clip at a time to bound host memory."""
    capture = cv2.VideoCapture(str(path))
    try:
        groups = sample_indices(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        wanted = set(np.concatenate(groups))
        frames = {}
        clips = []
        current = 0
        for i, group in enumerate(groups):
            while current <= group[-1]:
                if not capture.grab():
                    raise RuntimeError(f"Could not decode sampled source frame {current}")
                if current in wanted:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise RuntimeError(f"Could not retrieve sampled source frame {current}")
                    frames[current] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                current += 1
            clip = torch.from_numpy(np.stack([frames[idx] for idx in group]))
            clips.append(preprocessing(clip.permute(0, 3, 1, 2)))
            if i + 1 < len(groups):
                frames = {idx: frame for idx, frame in frames.items() if idx >= groups[i + 1][0]}
        return clips
    finally:
        capture.release()


def extract(model, preprocessing, clips, device, batch_size):
    outputs = []
    for start in range(0, len(clips), batch_size):
        # Clips have already been transformed to C,T,H,W tensors.
        batch = torch.stack(clips[start:start + batch_size])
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
    # The CPU resize in the Kinetics preprocessing transform is thread-sensitive.
    # Two threads reproduce the archived inputs to the temporal comparator.
    torch.set_num_threads(2)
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
            clips = read_clips(ROOT / row["video_path"], preprocessing)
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
