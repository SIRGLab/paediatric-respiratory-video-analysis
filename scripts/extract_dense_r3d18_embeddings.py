#!/usr/bin/env python3
"""Extract gap-free overlapping R3D-18 embeddings over every source video.

Sixteen consecutive frames form each 0.64-second window at 25 fps. Starts are
12 frames apart and the final possible start is always included, so adjacent
windows overlap and every source frame belongs to at least one window.
"""

import argparse
import csv
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.video import R3D_18_Weights, r3d_18


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "derived" / "cohort_manifest.csv"
CACHE = ROOT / "artifacts" / "features" / "r3d18_dense_contiguous_v1"
FRAMES_PER_CLIP = 16
START_STRIDE_FRAMES = 12


def starts_for(frame_count):
    last = frame_count - FRAMES_PER_CLIP
    if last < 0: raise ValueError(f"Only {frame_count} frames")
    starts = list(range(0, last + 1, START_STRIDE_FRAMES))
    if starts[-1] != last: starts.append(last)
    return np.asarray(starts, dtype=np.int32)


def resized_for_r3d(frame):
    height, width = frame.shape[:2]
    if height <= width:
        target_h, target_w = 128, round(width * 128 / height)
    else:
        target_w, target_h = 128, round(height * 128 / width)
    return cv2.cvtColor(cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def infer_batch(model, preprocessing, clips, device):
    batch = torch.stack([preprocessing(torch.from_numpy(clip).permute(0, 3, 1, 2)) for clip in clips])
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        embedding = model(batch.to(device, non_blocking=True))
    return embedding.float().cpu().numpy()


def extract_video(path, model, preprocessing, device, batch_size):
    capture = cv2.VideoCapture(str(path)); fps = float(capture.get(cv2.CAP_PROP_FPS)); frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    starts = starts_for(frame_count); ends = {int(start + FRAMES_PER_CLIP - 1) for start in starts}
    buffer = deque(maxlen=FRAMES_PER_CLIP); clips, outputs = [], []; frame_index = -1
    while True:
        ok, frame = capture.read()
        if not ok: break
        frame_index += 1; buffer.append(resized_for_r3d(frame))
        if frame_index in ends:
            if len(buffer) != FRAMES_PER_CLIP: raise AssertionError("Incomplete dense clip")
            clips.append(np.stack(buffer))
            if len(clips) == batch_size:
                outputs.append(infer_batch(model, preprocessing, clips, device)); clips = []
    capture.release()
    if clips: outputs.append(infer_batch(model, preprocessing, clips, device))
    sequence = np.concatenate(outputs)
    if len(sequence) != len(starts): raise AssertionError(f"Expected {len(starts)} clips, got {len(sequence)}")
    # Coverage proof in frame coordinates.
    covered = np.zeros(frame_count, dtype=bool)
    for start in starts: covered[start:start + FRAMES_PER_CLIP] = True
    if not covered.all(): raise AssertionError(f"{np.sum(~covered)} source frames were omitted")
    return sequence, starts / fps, (starts + FRAMES_PER_CLIP) / fps, fps, frame_count


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--batch-size", type=int, default=16); parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu"); parser.add_argument("--num-shards", type=int, default=1); parser.add_argument("--shard-index", type=int, default=0); parser.add_argument("--limit", type=int); args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True); rows = list(csv.DictReader(MANIFEST.open()))
    rows = rows[:args.limit] if args.limit else rows; rows = rows[args.shard_index::args.num_shards]
    device = torch.device(args.device); weights = R3D_18_Weights.DEFAULT
    model = r3d_18(weights=weights); model.fc = torch.nn.Identity(); model.eval().to(device); preprocessing = weights.transforms()
    for number, row in enumerate(rows, 1):
        destination = CACHE / f"{row['child_id']}.npz"
        if destination.exists(): status = "cached"
        else:
            sequence, starts, ends, fps, frame_count = extract_video(ROOT / row["video_path"], model, preprocessing, device, args.batch_size)
            temporary = destination.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, sequence=sequence.astype(np.float16), start_seconds=starts.astype(np.float32), end_seconds=ends.astype(np.float32), source_fps=fps, source_frames=frame_count, frame_coverage=1.0)
            os.replace(temporary, destination); status = f"{len(sequence)} dense clips"
        if number % 5 == 0 or number == len(rows): print(f"shard {args.shard_index}: {number}/{len(rows)} child {row['child_id']} ({status})", flush=True)


if __name__ == "__main__": main()
