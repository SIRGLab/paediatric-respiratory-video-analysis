"""Count nonstationary respiratory cycles with a signed optical-flow spectrogram ridge."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import signal

GRID = np.arange(10, 121)
SMOOTH_SCHEMES = ((9, 2.5), (16, 3.5), (26, 6.0))


def decode(path):
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        raise RuntimeError("Could not open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    stride = max(1, round(fps / 10))
    previous = None
    grid, crop, camera = [], [], []
    number = 0
    while cap.grab():
        if number % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError("Incomplete decode")
            h, w = frame.shape[:2]
            image = cv2.cvtColor(
                cv2.resize(
                    frame,
                    (144, max(48, round(144 * h / w))),
                    interpolation=cv2.INTER_AREA,
                ),
                cv2.COLOR_BGR2GRAY,
            )
            if previous is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    previous, image, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                shift = np.median(flow.reshape(-1, 2), axis=0)
                residual = flow - shift
                h2 = len(residual)
                means = []
                for top, bottom, left, right in [
                    (0.20, 0.52, 0.15, 0.85),
                    (0.30, 0.70, 0.15, 0.85),
                    (0.52, 0.86, 0.15, 0.85),
                    (0.20, 0.52, 0.10, 0.50),
                    (0.20, 0.52, 0.50, 0.90),
                    (0.12, 0.45, 0.20, 0.80),
                ]:
                    patch = residual[
                        int(top * h2) : int(bottom * h2),
                        int(left * image.shape[1]) : int(right * image.shape[1]),
                    ]
                    means.append(patch.mean(axis=(0, 1)))
                crop.append(means)
                camera.append(shift)
                grid.append(cv2.resize(residual, (8, 6), interpolation=cv2.INTER_AREA))
            previous = image
        number += 1
    cap.release()
    if len(grid) < 20 * fps / stride:
        raise ValueError("Insufficient frames for temporal analysis")
    return np.asarray(grid), np.asarray(crop), np.asarray(camera), fps / stride


def spectral_shape(chunk, fs):
    # Standardise spectra per channel so camera shake cannot dominate through its amplitude.
    z = signal.detrend(chunk, axis=0)
    low, high = np.percentile(z, [2, 98], axis=0)
    nfft = 1024
    p = (
        abs(
            np.fft.rfft(
                np.clip(z, low, high) * np.hanning(len(z))[:, None], n=nfft, axis=0
            )
        )
        ** 2
    )
    freq = np.fft.rfftfreq(nfft, 1 / fs) * 60
    p = np.stack([np.interp(GRID, freq, v) for v in p.T])
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-9)


def ridge(evidence, penalty, midpoints, total_seconds):
    # Forward dynamic programming with a Gaussian random-walk cadence model.
    displace = GRID[:, None] - GRID[None, :]
    transition = -((displace / penalty) ** 2) / 2
    score = evidence[0]
    back = np.zeros((len(evidence), len(GRID)), dtype=int)
    for t in range(1, len(evidence)):
        paths = score[:, None] + transition
        back[t] = np.argmax(paths, axis=0)
        score = np.max(paths, axis=0) + evidence[t]
    path = np.empty(len(evidence), dtype=int)
    path[-1] = np.argmax(score)
    for t in range(len(path) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    # Integrate segment estimates over their represented time.
    bounds = np.r_[0, (midpoints[:-1] + midpoints[1:]) / 2, total_seconds]
    return np.average(GRID[path], weights=np.diff(bounds))


def features(grid, crop, camera, fs):
    broad = crop[:, :, 1]
    xgrid = grid[:, 1:5, 1:7, 0].reshape(len(grid), -1)
    ygrid = grid[:, 1:5, 1:7, 1].reshape(len(grid), -1)
    x = np.column_stack([broad, crop[:, :, 0], ygrid, xgrid, camera])
    results = {}
    for window, smooth in SMOOTH_SCHEMES:
        length = min(len(x), round(window * fs))
        starts = list(range(0, len(x) - length + 1, max(1, round(2.5 * fs))))
        if starts[-1] != len(x) - length:
            starts.append(len(x) - length)
        profiles = {"upper": [], "regions": [], "grid": [], "combined": []}
        for s in starts:
            p = spectral_shape(x[s : s + length], fs)
            upper = p[0]
            region = np.average(p[:6], axis=0, weights=[3, 1, 0.5, 1, 1, 1])
            sub = p[12:60]
            # Give spatially repeated, narrowband oscillations more weight.
            spatial = np.average(sub, axis=0, weights=sub.max(axis=1) + 0.005)
            sensor = np.maximum(p[-2:].mean(axis=0) * len(GRID), 1)
            combined = (0.35 * upper + 0.30 * region + 0.35 * spatial) / sensor**0.13
            for name, value in zip(profiles, (upper, region, spatial, combined)):
                profiles[name].append(np.log(np.maximum(value * len(GRID), 0.01)))
        times = (np.array(starts) + length / 2) / fs
        for name, values in profiles.items():
            spec = np.array(values)
            results[f"{name}_{window}_track"] = ridge(spec, smooth, times, len(x) / fs)
            agg = np.mean(spec, axis=0)
            results[f"{name}_{window}_stationary"] = GRID[np.argmax(agg)]
            results[f"{name}_{window}_quality"] = np.quantile(agg, 0.99) - np.median(
                agg
            )
    return results


def one(task):
    src, dest, traces = task
    cache = None if traces is None else traces / (dest.stem + ".npz")
    if dest.exists() and (cache is None or cache.exists()):
        return
    values = decode(src)
    if cache is not None:
        temp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp, grid=values[0], crop=values[1], camera=values[2], fs=values[3]
        )
        temp.replace(cache)
    if dest.exists():
        return
    output = features(*values)
    pd.DataFrame([output]).to_csv(dest.with_suffix(".tmp"), index=False)
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--traces", type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    args.cache.mkdir(mode=0o700, exist_ok=True, parents=True)
    if args.traces is not None:
        args.traces.mkdir(mode=0o700, exist_ok=True, parents=True)
    cohort = pd.read_csv(
        args.repo / "data/derived/cohort_manifest.csv", dtype={"child_id": str}
    )
    tasks = [
        (args.repo / r.video_path, args.cache / (r.child_id + ".csv"), args.traces)
        for r in cohort.itertuples()
    ]
    tasks = tasks[args.shard :: args.shards]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, _ in enumerate(pool.map(one, tasks), 1):
            if n % 50 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)}", flush=True)
