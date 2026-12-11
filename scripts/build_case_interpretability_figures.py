#!/usr/bin/env python3
"""Build publication-candidate, face-excluded interpretability case figures.

The locked temporal RR-guided classifier is video-level. Candidate time windows
come from the separately evaluated sign-guided branch and are not clinical event
localisations. Heatmaps visualise residual optical-flow magnitude only.
"""

from pathlib import Path
import json

import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from extract_anatomical_motion_features import torso_mask
from case_motion import extract_signals


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs" / "manuscript" / "figures"

# Clinical case selections are stored locally and are never committed.
CASES_PATH = ROOT / "private" / "figure_cases.json"


def read_frame(capture, second):
    capture.set(cv2.CAP_PROP_POS_MSEC, float(second) * 1000)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Could not decode frame at {second:.2f}s")
    return frame


def flow_snapshot(path, start, end, width=480):
    capture = cv2.VideoCapture(str(path))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    centre = (start + end) / 2
    display = read_frame(capture, centre)
    target_h = round(display.shape[0] * width / display.shape[1])
    display = cv2.resize(display, (width, target_h), interpolation=cv2.INTER_AREA)
    _, box = torso_mask(display)

    motion_width = 160
    motion_height = round(target_h * motion_width / width)
    sample_times = np.arange(start, end, 2 / fps)
    previous = None
    magnitudes = []
    masks = []
    for second in sample_times:
        frame = read_frame(capture, second)
        frame = cv2.resize(frame, (motion_width, motion_height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current_mask, _ = torso_mask(frame)
        if previous is not None:
            flow = cv2.calcOpticalFlowFarneback(previous, gray, None, 0.5, 3, 19, 3, 5, 1.2, 0)
            global_flow = np.median(flow.reshape(-1, 2), axis=0)
            magnitudes.append(np.linalg.norm(flow - global_flow, axis=2))
            masks.append(current_mask > 0)
        previous = gray
    capture.release()

    if not magnitudes:
        raise ValueError("Review interval must contain at least two sampled frames")
    heat = np.mean(magnitudes, axis=0)
    stable_mask = np.mean(masks, axis=0) >= 0.5
    heat[~stable_mask] = 0
    positive = heat[stable_mask]
    scale = max(float(np.percentile(positive, 98)) if positive.size else 0.0, 1e-6)
    heat = np.clip(heat / scale, 0, 1)

    heat = cv2.resize(heat, (width, target_h), interpolation=cv2.INTER_LINEAR)
    stable_mask = cv2.resize(stable_mask.astype(np.uint8), (width, target_h), interpolation=cv2.INTER_NEAREST).astype(bool)
    crop = torso_crop(width, target_h, box)
    rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)[crop]
    return rgb, stable_mask[crop], heat[crop], centre


def torso_crop(width, target_h, box):
    if box is None:
        x, y, w, h = int(width * 0.18), int(target_h * 0.20), int(width * 0.64), int(target_h * 0.72)
    else:
        x, y, w, h = box
    # Expand around the detected torso, then remove the uppermost region to
    # exclude the child's face. Output panels contain no identifier or filename.
    x0 = max(0, x - int(0.12 * w)); x1 = min(width, x + w + int(0.12 * w))
    y0 = max(0, y + int(0.08 * h)); y1 = min(target_h, y + h + int(0.08 * h))
    if y1 - y0 < 100:
        y0, y1 = int(target_h * 0.25), int(target_h * 0.95)
    # The acquisition footage carries a study-ID strip near the lower edge.
    # Remove that region rather than attempting OCR-dependent redaction.
    y1 = y0 + int(0.79 * (y1 - y0))
    return np.s_[y0:y1, x0:x1]


def fitted_image(image, shape):
    """Letterbox an image to a common panel shape without distortion."""
    out = np.full((*shape, 3), 245, dtype=np.uint8)
    scale = min(shape[1] / image.shape[1], shape[0] / image.shape[0])
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    y = (shape[0] - size[1]) // 2; x = (shape[1] - size[0]) // 2
    out[y:y + size[1], x:x + size[0]] = resized
    return out, (x, y, size[0], size[1])


def panel_images(path, start, end):
    original, mask, heat, centre = flow_snapshot(path, start, end)
    shape = (360, 360)
    base, bounds = fitted_image(original, shape)
    x, y, w, h = bounds
    mask_fit = np.zeros(shape, bool); heat_fit = np.zeros(shape, float)
    mask_fit[y:y+h, x:x+w] = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    heat_fit[y:y+h, x:x+w] = cv2.resize(heat.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    segmented = np.full_like(base, 236)
    segmented[mask_fit] = (0.70 * base[mask_fit] + 0.30 * np.array([30, 160, 110])).astype(np.uint8)
    contours, _ = cv2.findContours(mask_fit.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(segmented, contours, -1, (15, 115, 78), 3)

    cmap = plt.get_cmap("inferno")
    coloured = (cmap(heat_fit)[..., :3] * 255).astype(np.uint8)
    overlay = base.copy()
    alpha = (0.20 + 0.70 * heat_fit)[..., None]
    use = mask_fit[..., None]
    overlay = np.where(use, (base * (1 - alpha) + coloured * alpha).astype(np.uint8), (base * 0.38).astype(np.uint8))
    return base, segmented, overlay, centre


def draw_case(fig, grid, row, case, manifest, timeline):
    label, child, result, _expert = case
    evidence = timeline[timeline.child_id == child].sort_values("clip_index")
    strongest = evidence.loc[evidence.evidence_mean.idxmax()]
    path = ROOT / manifest.loc[child, "video_path"]
    original, segmented, heatmap, centre = panel_images(path, strongest.start_seconds, strongest.end_seconds)
    signals, _ = extract_signals(path)

    titles = ("Face-excluded torso frame", "Automatic foreground mask", "Residual-motion heatmap")
    for col, (image, title) in enumerate(zip((original, segmented, heatmap), titles)):
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(image); ax.set_title(title, fontsize=9, pad=5); ax.axis("off")
        if col == 0:
            ax.text(0.02, 0.97, f"{label}  {result}", transform=ax.transAxes, va="top", color="white",
                    fontsize=9, fontweight="bold", bbox=dict(facecolor="#17212b", alpha=.88, pad=4, edgecolor="none"))
            ax.text(0.02, 0.04, f"candidate window {strongest.start_seconds:.1f}–{strongest.end_seconds:.1f} s",
                    transform=ax.transAxes, va="bottom", color="white", fontsize=7.5,
                    bbox=dict(facecolor="#17212b", alpha=.80, pad=3, edgecolor="none"))

    inner = grid[row, 3].subgridspec(2, 1, height_ratios=[1, 1.25], hspace=.10)
    ax = fig.add_subplot(inner[0])
    x = (evidence.start_seconds + evidence.end_seconds) / 2
    ax.errorbar(x, evidence.evidence_mean, yerr=evidence.evidence_sd_across_repeats,
                color="#1368aa", marker="o", markersize=3, linewidth=1, elinewidth=.6, alpha=.9)
    ax.axvspan(strongest.start_seconds, strongest.end_seconds, color="#f28e2b", alpha=.22)
    ax.axvline(centre, color="#a32929", linewidth=1)
    ax.set_xlim(0, max(60, evidence.end_seconds.max())); ax.set_ylabel("candidate\nevidence", fontsize=7)
    ax.set_title("Whole-video evidence and physiology", fontsize=9, pad=5)
    ax.tick_params(labelsize=7); ax.grid(alpha=.18)

    ax = fig.add_subplot(inner[1])
    ax.plot(signals["time"], signals["top"], color="#18a7b5", linewidth=.75, label="upper zone")
    ax.plot(signals["time"], signals["bottom"], color="#ed7d31", linewidth=.75, label="lower zone")
    ax.axvspan(strongest.start_seconds, strongest.end_seconds, color="#f28e2b", alpha=.22)
    ax.axvline(centre, color="#a32929", linewidth=1)
    ax.axhline(0, color="#69757f", linewidth=.5); ax.set_xlim(0, max(60, signals["time"].max()))
    ax.set_xlabel("video time (s)", fontsize=7); ax.set_ylabel("normalised vertical\nmotion", fontsize=7)
    ax.tick_params(labelsize=7); ax.grid(alpha=.18); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right")


def build(name, cases, destination, manifest, timeline):
    fig = plt.figure(figsize=(12.5, 6.8))
    grid = fig.add_gridspec(len(cases), 4, width_ratios=[1, 1, 1, 1.65], hspace=.30, wspace=.16,
                           left=.035, right=.985, top=.90, bottom=.06)
    for row, case in enumerate(cases):
        draw_case(fig, grid, row, case, manifest, timeline)
    fig.suptitle(name, x=.035, ha="left", fontsize=14, fontweight="bold")
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{destination}.{suffix}", dpi=300 if suffix == "png" else None,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    cases = json.loads(CASES_PATH.read_text())
    manifest = pd.read_csv(ROOT / "data/derived/cohort_manifest.csv", dtype={"child_id": str}).set_index("child_id")
    timeline = pd.read_csv(ROOT / "outputs/event_evidence/heldout_clip_timeline.csv", dtype={"child_id": str})
    predictions = pd.read_csv(ROOT / "outputs/temporal_adapter/predictions.csv", dtype={"child_id": str})
    guided = predictions[predictions.condition == "temporal_rr_guided"]
    if guided.duplicated(["child_id", "repeat"]).any():
        raise ValueError("Expected one held-out prediction per child and repeat")
    votes = guided.groupby("child_id").agg(
        count=("repeat", "nunique"), mean=("predicted_wob", "mean"),
        probability=("probability_wob", "mean"),
    )
    status = []
    for group in cases.values():
        for row in group:
            label, child, original, _ = row
            if votes.loc[child,"count"] != 10:
                raise ValueError("Expected ten held-out votes for each case")
            decision = votes.loc[child,"mean"] >= 0.5
            correct = decision == manifest.loc[child,"wob_binary"]
            row[2] = ("True " if correct else "False ") + ("positive" if decision else "negative")
            status.append({
                "case": label, "manuscript": original, "refit": row[2],
                "positive_votes": round(10 * votes.loc[child, "mean"]),
                "mean_calibrated_probability": float(votes.loc[child, "probability"]),
            })
    (FIGURES.parent/"case_decision_check.json").write_text(json.dumps(status,indent=2)+"\n")
    build("Illustrative held-out case interpretation", cases["main"], "illustrative_tp_fn", manifest, timeline)
    build("Supplementary held-out case interpretation", cases["supplement"], "figure_s1_case_interpretability", manifest, timeline)
    payload = {
        "privacy": "Source frames are face-excluded torso crops without identifiers; publication requires confirmation of participant-image consent and ethics approval.",
        "interpretation": "Candidate windows are weakly supervised and not validated clinical-event localisations; heatmaps show residual optical-flow magnitude.",
        "case_selection": "Prespecified illustrative TP, FN, FP, and TN from the locked temporal RR-guided repeated-CV decisions.",
        "files": ["illustrative_tp_fn.pdf", "figure_s1_case_interpretability.pdf"],
    }
    (ROOT / "outputs/manuscript/clinical_image_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
