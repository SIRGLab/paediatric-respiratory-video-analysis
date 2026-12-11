"""Render five manuscript figures from the local revised fits and original videos."""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

INK, MUTED, RULE = "#1d2c37", "#50636d", "#cdd5d8"
TEAL, PURPLE, RUST = "#00776e", "#644e91", "#ad4e27"
SITE = {
    1: ("Referral", "#126682", "o"),
    2: ("Subdistrict", "#b25427", "^"),
    3: ("Community", "#755b95", "s"),
}


def read(path):
    return pd.read_csv(path, dtype={"child_id": str})


def configure(font_dir):
    if font_dir:
        for path in sorted(font_dir.iterdir()):
            if path.suffix.lower() in (".otf", ".ttf", ".ttc"):
                font_manager.fontManager.addfont(str(path))
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    family = next(
        name for name in ("Calibri", "Carlito", "DejaVu Sans") if name in available
    )
    if font_dir and family != "Calibri":
        raise ValueError(
            "The requested manuscript font directory does not contain Calibri"
        )
    if family != "Calibri":
        print(
            f"Rendering with {family}. Supply licensed Calibri for the manuscript's exact typography."
        )
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 8.5,
            "font.weight": "normal",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.7,
            "axes.labelpad": 2.5,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": True,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def axes(fig, box):
    return fig.add_axes(box)


def header(fig, x, y, letter, title):
    fig.text(x, y, letter, weight="bold", size=11.7, va="baseline")
    fig.text(x + 0.030, y, title, weight="bold", size=10.9, va="baseline")


def export(fig, dest, stem):
    fig.savefig(
        dest / (stem + ".png"),
        dpi=360,
        metadata={"Software": "SIRG respiratory video analysis"},
    )
    fig.savefig(
        dest / (stem + ".pdf"),
        metadata={
            "Creator": "SIRG respiratory video analysis",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def crop_frame(study, child, second=12):
    cap = cv2.VideoCapture(str(study / child.video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, bgr = cap.read()
        if not ok:
            raise ValueError("Could not decode the illustration frame")
    finally:
        cap.release()
    h, w = bgr.shape[:2]
    # Use the interior of the torso and exclude the acquisition label along the lower border.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb[int(h * 0.26) : int(h * 0.75), int(w * 0.18) : int(w * 0.82)]


def rate_profile(tracker, crop, fs):
    window, penalty = tracker.SMOOTH_SCHEMES[1]
    length = round(window * fs)
    starts = list(range(0, len(crop) - length + 1, max(1, round(2.5 * fs))))
    if starts[-1] != len(crop) - length:
        starts.append(len(crop) - length)
    energy = np.stack(
        [tracker.spectral_shape(crop[s : s + length, 0, 1:2], fs)[0] for s in starts]
    )
    evidence = np.log(np.maximum(energy * len(tracker.GRID), 0.01))
    times = (np.asarray(starts) + length / 2) / fs
    # Decode the upper-band dynamic-programming state sequence used to form one of 12 rate estimates.
    grid = tracker.GRID
    transitions = -0.5 * ((grid[:, None] - grid[None, :]) / penalty) ** 2
    score = evidence[0]
    back = np.zeros(evidence.shape, dtype=int)
    for i in range(1, len(times)):
        cumulative = score[:, None] + transitions
        back[i] = cumulative.argmax(axis=0)
        score = cumulative.max(axis=0) + evidence[i]
    ix = int(score.argmax())
    path = [ix]
    for i in range(len(times) - 1, 0, -1):
        ix = back[i, ix]
        path.append(ix)
    result = grid[path[::-1]]
    edges = np.r_[0, (times[1:] + times[:-1]) / 2, len(crop) / fs]
    recovered = np.average(result, weights=np.diff(edges))
    if not np.isclose(
        recovered, tracker.ridge(evidence, penalty, times, len(crop) / fs)
    ):
        raise AssertionError("Illustrated path does not match the fitted tracker")
    return times, evidence, result, recovered


def draw_pipeline(study, work, out, c, rr, predictions, tracker):
    child = c.sort_index().iloc[len(c) // 2]
    with np.load(work / "traces" / (child.name + ".npz")) as data:
        crop, fs = data["crop"], float(data["fs"])
    tp, spectrum, path, rate = rate_profile(tracker, crop, fs)
    estimate = read(work / "track" / (child.name + ".csv")).upper_16_track.iloc[0]
    if not np.isclose(estimate, rate):
        raise AssertionError(
            "Displayed cadence disagrees with the source feature cache"
        )
    with np.load(
        study / "artifacts/features/r3d18_dense_contiguous_v1" / (child.name + ".npz")
    ) as d:
        time = (d["start_seconds"] + d["end_seconds"]) / 2
        projection = np.linalg.qr(np.random.default_rng(3011).normal(size=(512, 64)))[
            0
        ].astype("f4")
        latent = d["sequence"].astype("f4") @ projection
    # Each branch uses the same recording. The local motion summaries feed both
    # models; the learned correction for RR is separate from WOB classification.
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from spatial_motion import motion_crop

    example = rr.loc[child.name]
    case = predictions[
        (predictions.child_id == child.name) & (predictions.protocol == "held_site")
    ].iloc[0]
    frame = crop_frame(study, child)
    magnitude = motion_crop(study, work, child)
    fig = plt.figure(figsize=(7.35, 4.95))
    background = fig.add_axes([0, 0, 1, 1], zorder=-2)
    background.set(xlim=(0, 1), ylim=(0, 1))
    background.axis("off")

    def card(x, y, width, height, fill, edge):
        background.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0,rounding_size=0.012",
                facecolor=fill,
                edgecolor=edge,
                linewidth=0.85,
            )
        )

    def arrow(points, color=MUTED):
        for (x, y), (u, v) in zip(points[:-2], points[1:-1]):
            background.plot(
                [x, u], [y, v], color=color, lw=1.05, solid_capstyle="round"
            )
        background.add_patch(
            FancyArrowPatch(
                points[-2],
                points[-1],
                arrowstyle="-|>",
                lw=1.05,
                mutation_scale=8.5,
                color=color,
                shrinkA=0,
                shrinkB=0,
            )
        )

    def note(x, y, text, **kwargs):
        fig.text(x, y, text, va="center", fontsize=kwargs.pop("size", 8.0), **kwargs)

    def bar(artist, x, y, width, label, vmin, vmax):
        ax = axes(fig, [x, y, width, 0.009])
        artist.set_clim(vmin, vmax)
        scale = fig.colorbar(
            artist, cax=ax, orientation="horizontal", ticks=[vmin, vmax]
        )
        scale.outline.set_visible(False)
        scale.ax.set_xticklabels([f"{vmin:.2g}", f"{vmax:.2g}"], size=7)
        scale.ax.tick_params(length=0, pad=1)
        note(x + width / 2, y - 0.054, label, size=7.3, ha="center", color=MUTED)

    left, extract, model, outcome = 0.014, 0.275, 0.550, 0.830
    columns = [
        (left, 0.207, "Recording"),
        (extract, 0.216, "Feature extraction"),
        (model, 0.226, "Model"),
        (outcome, 0.156, "Held-out output"),
    ]
    for x, width, label in columns:
        note(x, 0.965, label, size=11.5, weight="bold")
        background.plot([x, x + width], [0.931, 0.931], color=RULE, lw=1.1)

    teal_bg, teal_edge = "#f0f8f6", "#9bc9c1"
    plum_bg, plum_edge = "#f5f2f9", "#bbb0cd"
    card(left, 0.350, 0.207, 0.386, "#f5f7f8", "#b9c6cd")
    card(extract, 0.563, 0.216, 0.323, teal_bg, teal_edge)
    card(model, 0.563, 0.226, 0.323, teal_bg, teal_edge)
    card(extract, 0.104, 0.216, 0.329, plum_bg, plum_edge)
    card(model, 0.104, 0.226, 0.329, plum_bg, plum_edge)
    card(outcome, 0.574, 0.156, 0.259, "#e3f3ef", teal_edge)
    card(outcome, 0.122, 0.156, 0.266, "#ede7f4", plum_edge)
    # A single branch supplies the optical flow and clip-encoding stages.
    background.plot([0.221, 0.245], [0.542, 0.542], color=MUTED, lw=1.05)
    arrow([(0.245, 0.542), (0.245, 0.725), (extract - 0.004, 0.725)])
    arrow([(0.245, 0.542), (0.245, 0.270), (extract - 0.004, 0.270)])
    arrow([(0.491, 0.725), (model - 0.004, 0.725)], TEAL)
    arrow([(0.491, 0.270), (model - 0.004, 0.270)], PURPLE)
    arrow([(0.513, 0.725), (0.513, 0.370), (model - 0.004, 0.370)], TEAL)
    background.plot(0.513, 0.725, "o", ms=2.4, color=TEAL)
    arrow([(0.776, 0.725), (outcome - 0.004, 0.725)], TEAL)
    arrow([(0.776, 0.270), (outcome - 0.004, 0.270)], PURPLE)

    note(left + 0.012, 0.704, "A   Clinical video", weight="bold", size=9)
    note(left + 0.012, 0.658, "One-minute RGB video", color=MUTED)
    photo = axes(fig, [left + 0.012, 0.453, 0.182, 0.183])
    photo.imshow(frame)
    photo.set_axis_off()
    # Coordinates for the displayed torso crop in the original recording.
    photo.axhline(
        (0.52 - 0.26) / (0.75 - 0.26) * frame.shape[0],
        color="white",
        ls=(0, (4, 3)),
        lw=0.8,
    )
    for label, y in [("Upper", 0.73), ("Lower", 0.22)]:
        photo.text(
            0.97,
            y,
            label,
            transform=photo.transAxes,
            ha="right",
            va="center",
            color="white",
            size=7,
            bbox=dict(facecolor="#182a33", alpha=0.74, edgecolor="none", pad=1.0),
        )
    note(left + 0.012, 0.418, "Torso crop at 12 s", color=MUTED)
    note(left + 0.012, 0.381, "Two fixed bands shown", size=7.5, color=MUTED)

    note(
        extract + 0.012,
        0.852,
        "B   Residual optical flow",
        weight="bold",
        size=9,
        color=TEAL,
    )
    note(extract + 0.012, 0.814, "Mean motion from 12 to 14 s", size=7.9)
    flow = axes(fig, [extract + 0.014, 0.667, 0.189, 0.130])
    shown = flow.imshow(magnitude, cmap="inferno", interpolation="nearest", vmin=0)
    flow.set_axis_off()
    maximum = float(magnitude.max())
    bar(shown, extract + 0.034, 0.650, 0.145, "Pixels per frame interval", 0, maximum)

    note(
        model + 0.012,
        0.852,
        "C   Track breathing rhythm",
        weight="bold",
        size=9,
        color=TEAL,
    )
    spec_ax = axes(fig, [model + 0.013, 0.682, 0.198, 0.125])
    spec_ax.pcolormesh(
        tp,
        tracker.GRID,
        spectrum.T,
        shading="nearest",
        cmap="viridis",
        vmin=-2,
        vmax=2.7,
        rasterized=True,
    )
    spec_ax.plot(tp, path, color=INK, lw=2.05)
    spec_ax.plot(tp, path, color="white", lw=1.05)
    spec_ax.set(xlim=(tp.min(), tp.max()), ylim=(10, 120))
    spec_ax.set_axis_off()
    for y, label in [(0.92, "120"), (0.11, "10")]:
        spec_ax.text(
            0.02,
            y,
            label,
            transform=spec_ax.transAxes,
            va="center",
            size=6.5,
            color="white",
            bbox=dict(facecolor=INK, alpha=0.78, edgecolor="none", pad=0.6),
        )
    note(model + 0.012, 0.653, "Cadence (breaths/min) over time", size=7.4)
    note(model + 0.012, 0.614, "12 tracks + tree correction", size=7.9)

    note(
        extract + 0.012,
        0.398,
        "D   R3D-18 encoder",
        weight="bold",
        size=9,
        color=PURPLE,
    )
    note(extract + 0.012, 0.357, "Fixed weights, 16-frame clips", size=7.9)
    embedding = axes(fig, [extract + 0.014, 0.218, 0.189, 0.115])
    lim = np.quantile(np.abs(latent), 0.99)
    encoded = embedding.pcolormesh(
        time,
        np.arange(1, 65),
        latent.T,
        cmap="PuOr_r",
        shading="nearest",
        vmin=-lim,
        vmax=lim,
        rasterized=True,
    )
    embedding.set_axis_off()
    bar(encoded, extract + 0.034, 0.193, 0.145, "Projected activation", -lim, lim)

    note(
        model + 0.012,
        0.400,
        "Combine video features",
        weight="bold",
        size=9,
        color=PURPLE,
    )
    note(model + 0.012, 0.352, "40 local motion features", size=8.2, color=TEAL)
    note(model + 0.012, 0.308, "+ 128 clip summary features", size=8.1, color=PURPLE)
    background.plot(
        [model + 0.012, model + 0.213], [0.274, 0.274], color=plum_edge, lw=0.7
    )
    note(model + 0.012, 0.232, "Standardise on training data", size=7.9)
    note(model + 0.012, 0.185, "L2 logistic regression", weight="bold", size=8.6)

    note(
        outcome + 0.011, 0.795, "Respiratory rate", size=8.9, weight="bold", color=TEAL
    )
    note(
        outcome + 0.011,
        0.728,
        f"{example.ridge_corrected:.1f}",
        size=18,
        weight="bold",
        color=TEAL,
    )
    note(outcome + 0.011, 0.672, "breaths/min", size=8.6)
    note(
        outcome + 0.011,
        0.612,
        f"Expert count: {example.actual_rr:g}",
        size=7.9,
        color=MUTED,
    )
    note(
        outcome + 0.011,
        0.354,
        "Difficult breathing",
        size=8.5,
        weight="bold",
        color=PURPLE,
    )
    note(
        outcome + 0.011,
        0.279,
        f"{case.direct_video:.2f}",
        size=18,
        weight="bold",
        color=PURPLE,
    )
    note(outcome + 0.011, 0.214, "Raw video score", size=8)
    recorded = "yes" if int(child.wob_binary) else "no"
    note(outcome + 0.011, 0.157, "Recorded: " + recorded, size=7.9, color=MUTED)
    fig.text(
        left,
        0.030,
        "Both estimates are for the same child, with the child's facility group held out during fitting.",
        size=8.2,
        color=MUTED,
    )
    export(fig, out, "figure1")
    return {
        "pipeline_sampling": "middle child after sorting study IDs; fixed time 12 s",
        "upper_band_16s_path_matches_cache": True,
    }


def draw_rr(out, c, rr):
    frame = rr.join(c[["facility_code"]])
    reference = frame.actual_rr.to_numpy()
    predicted = frame.ridge_corrected.to_numpy()
    errors = predicted - reference
    mean_rate = (predicted + reference) / 2
    bias = errors.mean()
    spread = 1.96 * errors.std(ddof=1)
    tracker_errors = np.abs(errors)
    forest_errors = np.abs(frame.paper_forest.to_numpy() - reference)
    paired_change = tracker_errors - forest_errors
    sites = frame.facility_code.to_numpy()

    fig = plt.figure(figsize=(7.0, 5.4))
    header(fig, 0.028, 0.953, "A", "Predicted and reference rates")
    header(fig, 0.519, 0.953, "B", "Bland–Altman agreement")
    agreement = axes(fig, [0.095, 0.569, 0.366, 0.291])
    bland_altman = axes(fig, [0.585, 0.569, 0.374, 0.291])
    for site, (label, color, marker) in SITE.items():
        select = sites == site
        agreement.scatter(
            reference[select],
            predicted[select],
            s=11,
            c=color,
            marker=marker,
            alpha=0.65,
            linewidths=0,
            label=label,
        )
        bland_altman.scatter(
            mean_rate[select],
            errors[select],
            s=10,
            c=color,
            marker=marker,
            alpha=0.59,
            linewidths=0,
        )
    rate_limits = (
        np.floor(min(reference.min(), predicted.min()) / 10) * 10,
        np.ceil(max(reference.max(), predicted.max()) / 10) * 10,
    )
    agreement.plot(
        rate_limits, rate_limits, ls=(0, (4, 3)), lw=0.8, color=MUTED, zorder=0
    )
    agreement.set(
        xlim=rate_limits,
        ylim=rate_limits,
        xlabel="Expert reference (breaths/min)",
        ylabel="Tracker estimate (breaths/min)",
    )
    bland_altman.set(
        xlabel="Mean of tracker and reference (breaths/min)",
        ylabel="Tracker − reference (breaths/min)",
    )
    for level, style in [(bias - spread, "--"), (bias, "-"), (bias + spread, "--")]:
        bland_altman.axhline(level, ls=style, lw=0.8, color=MUTED, zorder=0)
    fig.legend(
        *agreement.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.928),
        ncol=3,
        handletextpad=0.0,
        columnspacing=1.8,
    )
    header(fig, 0.028, 0.416, "C", "Mean absolute error")
    header(fig, 0.519, 0.416, "D", "Paired change in absolute error")
    rate_groups = [
        ("<40", reference < 40),
        ("40–59", (reference >= 40) & (reference < 60)),
        ("≥60", reference >= 60),
    ]
    groups = (
        [("All children", np.ones(len(reference), dtype=bool))]
        + [(label, sites == site) for site, (label, _, _) in SITE.items()]
        + [(f"RR {label}", select) for label, select in rate_groups]
    )
    group_axes = axes(fig, [0.134, 0.093, 0.325, 0.263])
    positions = [0, 1.35, 2.35, 3.35, 4.7, 5.7, 6.7]
    for i, ((_, select), row) in enumerate(zip(groups, positions)):
        forest = forest_errors[select].mean()
        tracker = tracker_errors[select].mean()
        group_axes.plot([tracker, forest], [row, row], color=RULE, lw=1.6, zorder=0)
        group_axes.plot(
            forest,
            row,
            "o",
            mec=MUTED,
            mfc="white",
            mew=1.15,
            markersize=4.5,
            label="Reference forest" if i == 0 else None,
        )
        group_axes.plot(
            tracker,
            row,
            "D",
            color=TEAL,
            markersize=4.0,
            label="Cadence tracker" if i == 0 else None,
        )
    group_axes.axhline(4.03, color=RULE, linewidth=0.6, zorder=0)
    group_axes.set(
        yticks=positions,
        yticklabels=[name for name, _ in groups],
        xlabel="Mean absolute error (breaths/min)",
        xlim=(0, 17),
        ylim=(7.24, -0.53),
        xticks=[0, 4, 8, 12, 16],
    )
    group_axes.tick_params(axis="y", length=0)
    group_axes.spines["left"].set_visible(False)
    group_axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 1.015),
        ncol=2,
        handlelength=0.8,
        handletextpad=0.3,
        columnspacing=0.8,
        borderaxespad=0,
    )

    distribution = axes(fig, [0.585, 0.093, 0.374, 0.263])
    rng = np.random.default_rng(875)
    for x, (_, select) in enumerate(rate_groups):
        values = paired_change[select]
        violin = distribution.violinplot(
            values,
            positions=[x],
            widths=0.70,
            bw_method="scott",
            points=120,
            showextrema=False,
        )["bodies"][0]
        # Keep density left of the centre line and render every paired child to its right.
        for path in violin.get_paths():
            path.vertices[:, 0] = np.minimum(path.vertices[:, 0], x)
        violin.set(facecolor="#9BCAC4", edgecolor=TEAL, linewidth=0.8, alpha=0.92)
        xjitter = x + rng.uniform(0.045, 0.30, size=len(values))
        for site, (_, color, marker) in SITE.items():
            mask = sites[select] == site
            distribution.scatter(
                xjitter[mask],
                values[mask],
                marker=marker,
                s=6,
                linewidths=0,
                color=color,
                alpha=0.53,
                zorder=3,
            )
        median = np.median(values)
        distribution.plot(
            [x - 0.19, x + 0.12], [median, median], color=INK, lw=1.5, zorder=4
        )
    distribution.axhline(0, color=MUTED, ls=(0, (3, 3)), lw=0.8, zorder=0)
    distribution.set(
        xlim=(-0.46, 2.46),
        xticks=range(3),
        yticks=[-40, -30, -20, -10, 0, 10],
        xticklabels=[f"{name}\n(n={mask.sum()})" for name, mask in rate_groups],
        xlabel="Expert reference rate (breaths/min)",
        ylabel="Tracker − forest (breaths/min)",
    )
    distribution.text(
        0.5,
        1.055,
        "Below zero favours the tracker",
        ha="center",
        transform=distribution.transAxes,
        color=MUTED,
        size=8.0,
    )
    export(fig, out, "figure2")


def roc_panel(ax, block):
    grid = np.linspace(0, 1, 401)
    for col, name, color, style in [
        ("direct_video", "Video only", TEAL, "-"),
        ("paper_rr_guided", "Previous model", MUTED, "--"),
        ("history_conditional", "History + video", PURPLE, "-."),
    ]:
        curves, aucs = [], []
        for _, part in block.groupby("repeat"):
            y = part.actual_wob
            f, t, _ = roc_curve(y, part[col])
            curves.append(np.interp(grid, f, t))
            aucs.append(roc_auc_score(y, part[col]))
        ax.plot(
            grid,
            np.mean(curves, axis=0),
            color=color,
            ls=style,
            lw=1.35,
            label=f"{name}  {np.mean(aucs):.3f}",
        )
    ax.plot([0, 1], [0, 1], lw=0.6, ls=":", color=MUTED)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    ax.legend(
        loc="lower right",
        handlelength=1.4,
        fontsize=7.7,
        handletextpad=0.4,
        borderpad=0.1,
    )


def draw_wob(out, predictions):
    from sklearn.metrics import average_precision_score, precision_recall_curve

    fig = plt.figure(figsize=(7.0, 4.85))
    header(fig, 0.032, 0.956, "A", "Held-out children")
    header(fig, 0.525, 0.956, "B", "Held-out facility groups")
    for x, d in [(0.108, "child"), (0.601, "held_site")]:
        roc_panel(
            axes(fig, [x, 0.564, 0.355, 0.326]), predictions[predictions.protocol == d]
        )
    header(fig, 0.032, 0.437, "C", "Calibration in held-out children")
    header(fig, 0.525, 0.437, "D", "Precision–recall in held-out children")
    a = axes(fig, [0.108, 0.115, 0.355, 0.269])
    child = predictions[predictions.protocol == "child"]
    colors = [MUTED, TEAL]
    for col, label, style, color in zip(
        ("direct_video", "direct_calibrated"),
        ("Raw score", "Calibrated probability"),
        ("--", "-"),
        colors,
    ):
        pts = []
        for _, g in child.groupby("repeat"):
            groups = np.array_split(np.argsort(g[col].to_numpy(), kind="stable"), 10)
            pts.append(
                [
                    [g[col].iloc[idx].mean(), g.actual_wob.iloc[idx].mean()]
                    for idx in groups
                ]
            )
        avg = np.mean(pts, axis=0)
        a.plot(
            avg[:, 0],
            avg[:, 1],
            marker="o",
            markersize=3,
            linestyle=style,
            color=color,
            label=label,
        )
    a.plot([0, 0.62], [0, 0.62], color=MUTED, ls=":", lw=0.7)
    a.set(
        xlim=(0, 0.64),
        ylim=(0, 0.64),
        xticks=[0, 0.2, 0.4, 0.6],
        yticks=[0, 0.2, 0.4, 0.6],
        xlabel="Predicted probability",
        ylabel="Observed proportion",
    )
    a.legend(loc="upper left", fontsize=7.7, handlelength=1.5, borderaxespad=0.2)
    pr = axes(fig, [0.601, 0.115, 0.355, 0.269])
    outcomes = child.drop_duplicates("child_id").actual_wob
    positives = int(outcomes.sum())
    counts = np.arange(1, positives + 1)
    recall_edges = np.arange(positives + 1) / positives
    for col, name, color, style in [
        ("direct_video", "Video only", TEAL, "-"),
        ("paper_rr_guided", "Previous model", MUTED, "--"),
    ]:
        steps = []
        for _, part in child.groupby("repeat"):
            y = part.actual_wob
            precision, recall, _ = precision_recall_curve(y, part[col])
            # Recall jumps at each distinct score. A tie can add several positives.
            # Expand each jump by its positive count to integrate the exact AP.
            detected = np.rint(recall[::-1] * positives).astype(int)
            step = precision[::-1][np.searchsorted(detected, counts, side="left")]
            if not np.isclose(step.mean(), average_precision_score(y, part[col])):
                raise ValueError(
                    "Precision–recall steps do not reproduce average precision"
                )
            steps.append(step)
        mean_precision = np.mean(steps, axis=0)
        pr.stairs(
            mean_precision,
            recall_edges,
            baseline=None,
            color=color,
            ls=style,
            lw=1.2,
            label=f"{name}  AP {mean_precision.mean():.3f}",
        )
    pr.axhline(
        outcomes.mean(),
        color=RUST,
        ls=":",
        lw=1.05,
        label=f"Prevalence  {positives}/{len(outcomes)}",
    )
    pr.set(
        xlabel="Recall (sensitivity)",
        ylabel="Precision (PPV)",
        xlim=(0, 1),
        ylim=(0, 1.02),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    pr.legend(loc="upper right", fontsize=7.7, handlelength=1.5, borderaxespad=0.2)
    export(fig, out, "figure3")


def subgroup_table(c, predictions):
    g = predictions[predictions.protocol == "child"]
    p = (
        g.pivot(index="repeat", columns="child_id", values="direct_video")
        .loc[:, c.index]
        .to_numpy()
    )
    y = c.wob_binary.to_numpy()
    rr = c.respiratory_rate.to_numpy()
    age = c.age.to_numpy()
    groups = [
        ("Facility", s[0], (c.facility_code == code).to_numpy())
        for code, s in SITE.items()
    ]
    groups.extend(
        [
            ("Age (months)", "0–1", age < 2),
            ("Age (months)", "2–11", (age >= 2) & (age < 12)),
            ("Age (months)", "12–59", age >= 12),
            ("Sex", "Female", (c.sex == 2).to_numpy()),
            ("Sex", "Male", (c.sex == 1).to_numpy()),
            ("Reference RR", "<40 breaths/min", rr < 40),
            ("Reference RR", "40–59 breaths/min", (rr >= 40) & (rr < 60)),
            ("Reference RR", "≥60 breaths/min", rr >= 60),
        ]
    )
    rows = []
    rng = np.random.default_rng(12437)
    for category, label, sel in groups:
        ysub = y[sel]
        scores = p[:, sel]
        pos = scores[:, ysub == 1]
        neg = scores[:, ysub == 0]
        diff = pos[:, :, None] - neg[:, None, :]
        wins = np.mean((diff > 0) + 0.5 * (diff == 0), axis=0)

        def weights(cls):
            sites = c.facility_code.to_numpy()[sel][ysub == cls]
            out = np.zeros((4000, len(sites)))
            for site in np.unique(sites):
                idx = np.flatnonzero(sites == site)
                out[:, idx] = rng.multinomial(
                    len(idx), np.full(len(idx), 1.0 / len(idx)), size=4000
                )
            return out

        boot = ((weights(1) @ wins) * weights(0)).sum(axis=1) / wins.size
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append(
            dict(
                group=category,
                label=label,
                children=int(sel.sum()),
                positive=int(ysub.sum()),
                auc=wins.mean(),
                low=low,
                high=high,
            )
        )
    return pd.DataFrame(rows)


def draw_groups(out, c, predictions):
    table = subgroup_table(c, predictions)
    table.to_csv(out / "figure4_subgroups.csv", index=False, float_format="%.7f")
    fig = plt.figure(figsize=(7.0, 4.65))
    ax = axes(fig, [0.520, 0.108, 0.445, 0.823])
    coords = np.array([0, 1, 2, 3.7, 4.7, 5.7, 7.4, 8.4, 10.1, 11.1, 12.1])
    ax.axvline(0.5, lw=0.85, ls=(0, (3, 3)), color=MUTED)
    ax.set(
        ylim=(12.8, -0.62),
        xlim=(0.12, 1.00),
        xticks=[0.2, 0.4, 0.5, 0.6, 0.8, 1],
        yticks=[],
        xlabel="Mean area under the ROC curve",
    )
    for row, y in zip(table.itertuples(), coords):
        ax.errorbar(
            row.auc,
            y,
            xerr=[[row.auc - row.low], [row.high - row.auc]],
            fmt="o",
            markersize=4.0,
            lw=1.15,
            color=PURPLE,
            capsize=2.1,
            mew=1.0,
        )
        fy = 0.108 + 0.823 * (12.8 - y) / (12.8 + 0.62)
        fig.text(0.045, fy, row.label, va="center", size=9)
        fig.text(
            0.393,
            fy,
            f"{row.positive} / {row.children}",
            va="center",
            ha="center",
            size=9,
        )
    # Labels are ordered identically to the plotted rows.
    for y in [2.86, 6.56, 9.26]:
        fy = 0.108 + 0.823 * (12.8 - y) / (12.8 + 0.62)
        fig.add_artist(
            Line2D(
                [0.04, 0.966], [fy, fy], transform=fig.transFigure, color=RULE, lw=0.55
            )
        )
    fig.text(0.043, 0.957, "Subgroup", weight="bold", size=10.5)
    fig.text(0.393, 0.957, "Positive / total", ha="center", weight="bold", size=10.2)
    fig.text(
        0.526, 0.957, "Video-only discrimination (95% CI)", weight="bold", size=10.2
    )
    # Age rows include their measurement units in the display.
    for txt in fig.texts:
        if txt.get_text() in ("0–1", "2–11", "12–59"):
            txt.set_text(txt.get_text() + " months")
    export(fig, out, "figure4")


def draw_cases(study, work, out, c, predictions):
    from spatial_motion import motion_crop

    g = predictions.query("protocol == 'child' and actual_wob == 1")
    summary = g.groupby("child_id").agg(
        score=("direct_video", "mean"),
        decisions=("predicted_wob", "sum"),
        repeats=("repeat", "nunique"),
    )
    cases = []
    for majority_positive in (True, False):
        subset = summary[(summary.decisions > summary.repeats / 2) == majority_positive]
        # Choose the closest score to the group median, with child order breaking ties.
        index = (
            (subset.score - subset.score.median())
            .abs()
            .sort_values(kind="stable")
            .index[0]
        )
        child = c.loc[index]
        photo = crop_frame(study, child)
        heat = motion_crop(study, work, child)
        # Use the smaller interior torso view of the original supplementary figure.
        photo = photo[:, int(photo.shape[1] * 0.17) : int(photo.shape[1] * 0.91)]
        heat = heat[:, int(heat.shape[1] * 0.17) : int(heat.shape[1] * 0.91)]
        with np.load(work / "traces" / (index + ".npz")) as data:
            upper = data["crop"][:, 0, 1]
            time = (np.arange(len(upper)) + 1) / float(data["fs"])
        keep = (time >= 8) & (time <= 20)
        repeats = g[g.child_id == index].sort_values("repeat")
        cases.append((photo, heat, time[keep], upper[keep], repeats))

    # Both cases have the same spatial view and absolute colour scale. The 99th
    # percentile of pooled pixel displacements limits rare large movements.
    all_pixels = np.concatenate([heat.ravel() for _, heat, _, _, _ in cases])
    limit = float(np.quantile(all_pixels, 0.99))
    if limit <= 0:
        raise ValueError("Motion illustration requires a nonzero displacement range.")
    movement_limit = max(np.max(np.abs(upper)) for _, _, _, upper, _ in cases) * 1.07
    highest_score = max(
        r[["direct_video", "threshold"]].to_numpy().max() for *_, r in cases
    )
    score_limit = max(0.5, highest_score + 0.04)

    fig = plt.figure(figsize=(7, 4.55))
    rows = []
    for i, (photo, heat, time, upper, repeats) in enumerate(cases):
        x = 0.032 + i * 0.505
        pos = int(repeats.predicted_wob.sum())
        header(fig, x, 0.945, "AB"[i], f"Detected in {pos} of {len(repeats)} repeats")
        for j, (title, image) in enumerate(
            [("Torso at 12 s", photo), ("Residual motion, 12–14 s", heat)]
        ):
            left = x + j * 0.223
            ax = axes(fig, [left, 0.699, 0.211, 0.188])
            ax.set_title(title, loc="left", fontsize=8.8, pad=3)
            if j:
                mappable = ax.imshow(
                    image, cmap="inferno", vmin=0, vmax=limit, interpolation="nearest"
                )
            else:
                ax.imshow(image)
            ax.axis("off")
        bar = fig.colorbar(
            mappable,
            cax=axes(fig, [x + 0.223, 0.658, 0.210, 0.014]),
            orientation="horizontal",
            extend="max",
            ticks=[0, limit / 2, limit],
        )
        bar.ax.set_xticklabels(["0", f"{limit / 2:.2f}", f"{limit:.2f}"])
        bar.ax.tick_params(labelsize=7.3, length=2, pad=1)
        bar.outline.set_visible(False)
        fig.text(x, 0.655, "Displacement (px/interval)", size=8.3, va="center")

        ax = axes(fig, [x + 0.055, 0.410, 0.375, 0.143])
        ax.axvspan(12, 14, linewidth=0, color="#f2e3c9")
        ax.axhline(0, lw=0.6, color=RULE)
        ax.plot(time, upper, color=TEAL, linewidth=0.85)
        ax.set(
            title="Upper-band vertical motion (px/interval)",
            xlim=(8, 20),
            ylim=(-movement_limit, movement_limit),
            xticks=[8, 12, 16, 20],
            xlabel="Video time (s)",
        )
        ax.title.set_fontsize(8.8)
        ax = axes(fig, [x + 0.055, 0.112, 0.375, 0.151])
        n = np.arange(1, len(repeats) + 1)
        ax.plot(
            n,
            repeats.direct_video,
            "o-",
            markersize=3,
            linewidth=1.15,
            color=PURPLE,
            label="Raw video score",
            zorder=3,
        )
        ax.plot(
            n,
            repeats.threshold,
            linestyle="--",
            linewidth=1.15,
            color=MUTED,
            label="Decision threshold",
        )
        ax.set(
            title="Held-out prediction",
            xlabel="Test repeat",
            xlim=(0.75, len(n) + 0.25),
            ylim=(0, score_limit),
            xticks=[1, 3, 5, 7, 10],
        )
        ax.title.set_fontsize(8.8)
        rows.append(
            dict(
                panel="AB"[i],
                repeats=len(repeats),
                positive=pos,
                mean_score=repeats.direct_video.mean(),
                mean_calibrated=repeats.direct_calibrated.mean(),
            )
        )

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.000),
        ncol=2,
        handlelength=2,
        columnspacing=1.6,
    )
    fig.add_artist(
        Line2D(
            [0.499, 0.499],
            [0.078, 0.951],
            transform=fig.transFigure,
            color=RULE,
            lw=0.7,
        )
    )
    export(fig, out, "figureS1")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument(
        "--work", type=Path, help="Defaults to outputs/revised in the study checkout"
    )
    p.add_argument(
        "--tracker",
        type=Path,
        help="Defaults to scripts/revised/track.py in the study checkout",
    )
    p.add_argument(
        "--font-dir",
        type=Path,
        help="Directory of locally licensed Calibri regular and bold fonts",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    work = args.work or args.study / "outputs/revised"
    configure(args.font_dir)
    spec = importlib.util.spec_from_file_location(
        "study_figure_tracker", args.tracker or args.study / "scripts/revised/track.py"
    )
    tracker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tracker)
    c = read(args.study / "data/derived/cohort_manifest.csv").set_index("child_id")
    rr = (
        read(work / "rr_predictions.csv")
        .query("cohort == 'all'")
        .set_index("child_id")
        .loc[c.index]
    )
    preds = read(work / "wob_predictions.csv")
    if (
        len(c) != 332
        or not c.index.is_unique
        or not np.array_equal(rr.actual_rr, c.respiratory_rate)
    ):
        raise ValueError("RR data do not match the full study population")
    for protocol, expected in [("child", 10), ("held_site", 1)]:
        groups = preds[preds.protocol == protocol].groupby("repeat")
        if len(groups) != expected:
            raise ValueError("Invalid number of repeats")
        for _, g in groups:
            y = g.set_index("child_id").loc[c.index].actual_wob
            if len(g) != len(c) or not np.array_equal(y, c.wob_binary):
                raise ValueError("Invalid WOB cohort")
    args.out.mkdir(parents=True, exist_ok=True)
    report = draw_pipeline(args.study, work, args.out, c, rr, preds, tracker)
    draw_rr(args.out, c, rr)
    draw_wob(args.out, preds)
    draw_groups(args.out, c, preds)
    report["illustrative_cases"] = draw_cases(args.study, work, args.out, c, preds)
    (args.out / "figure_checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    main()
