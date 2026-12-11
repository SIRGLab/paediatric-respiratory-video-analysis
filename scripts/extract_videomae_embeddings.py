#!/usr/bin/env python3
"""Extract frozen VideoMAE clip embeddings locally from all videos."""

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import VideoMAEImageProcessor, VideoMAEModel


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "derived" / "cohort_manifest.csv"
CACHE = ROOT / "artifacts" / "features" / "videomae_base_v1"
OUTPUT = ROOT / "data" / "derived" / "videomae_base_features.csv"
CHECKPOINT = "MCG-NJU/videomae-base"
REVISION = "dc740ceda42fce44faed2ea03c6d447db72f6af9"


def sample_indices(frame_count, clips=12, frames_per_clip=16, temporal_stride=4):
    span = (frames_per_clip - 1) * temporal_stride + 1
    starts = np.linspace(0, frame_count - span, clips).round().astype(int)
    return [start + np.arange(frames_per_clip) * temporal_stride for start in starts]


def read_clips(path):
    capture = cv2.VideoCapture(str(path)); frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    groups = sample_indices(frame_count); wanted = {int(index) for group in groups for index in group}; frames = {}
    current = 0
    while True:
        ok, frame = capture.read()
        if not ok: break
        if current in wanted:
            frames[current] = cv2.cvtColor(cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        current += 1
    capture.release()
    if len(frames) != len(wanted): raise RuntimeError(f"Missing sampled frames from {path}")
    return np.stack([[frames[int(index)] for index in group] for group in groups])


def extract(model, processor, clips, device, batch_size):
    embeddings = []
    mean = torch.tensor(processor.image_mean).view(1, 1, 3, 1, 1)
    std = torch.tensor(processor.image_std).view(1, 1, 3, 1, 1)
    for start in range(0, len(clips), batch_size):
        inputs = torch.from_numpy(clips[start:start + batch_size]).permute(0, 1, 4, 2, 3).float().div_(255)
        inputs = ((inputs - mean) / std).to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            hidden = model(inputs).last_hidden_state.mean(dim=1)
        embeddings.append(hidden.float().cpu().numpy())
    return np.concatenate(embeddings)


def merge(cache=CACHE, output=OUTPUT, version="videomae_base_v1"):
    rows = []
    for path in sorted(cache.glob("*.npz"), key=lambda item: int(item.stem)):
        with np.load(path) as payload: sequence = payload["sequence"].astype(np.float32)
        row = {"child_id": path.stem, "feature_version": version}
        row.update({f"videomae_mean_{i:04d}": float(value) for i, value in enumerate(sequence.mean(0))})
        row.update({f"videomae_std_{i:04d}": float(value) for i, value in enumerate(sequence.std(0))})
        rows.append(row)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"Merged {len(rows)} VideoMAE embeddings into {output}")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--batch-size", type=int, default=4); parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu"); parser.add_argument("--limit", type=int); parser.add_argument("--num-shards", type=int, default=1); parser.add_argument("--shard-index", type=int, default=0); args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1"); CACHE.mkdir(parents=True, exist_ok=True); OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device); processor = VideoMAEImageProcessor.from_pretrained(CHECKPOINT, revision=REVISION); model = VideoMAEModel.from_pretrained(CHECKPOINT, revision=REVISION).eval().to(device)
    rows = list(csv.DictReader(MANIFEST.open())); rows = rows[:args.limit] if args.limit else rows
    rows = rows[args.shard_index::args.num_shards]
    for number, row in enumerate(rows, 1):
        destination = CACHE / f"{row['child_id']}.npz"
        if destination.exists(): status = "cached"
        else:
            sequence = extract(model, processor, read_clips(ROOT / row["video_path"]), device, args.batch_size)
            temporary = destination.with_suffix(".tmp.npz"); np.savez_compressed(temporary, sequence=sequence.astype(np.float16)); os.replace(temporary, destination); status = "extracted"
        if number % 10 == 0 or number == len(rows): print(f"{number}/{len(rows)} (child {row['child_id']}: {status})", flush=True)
    if len(list(CACHE.glob("*.npz"))) == 332: merge()
    else: print(f"Shard complete; {len(list(CACHE.glob('*.npz')))} of 332 cached")


if __name__ == "__main__":
    main()
