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
INDIGO, PURPLE, RUST = "#424d88", "#644e91", "#ad4e27"
SITE = {
    1: ("Referral", "#44598c", "o"),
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


def example_log_odds(study, work, cohort, rr, child, expected):
    """Recover exact grouped model terms for one facility-held-out prediction."""
    from motion import head, video_design
    from scipy.special import expit

    development = cohort[cohort.facility_code != child.facility_code]
    ids = development.index.append(pd.Index([child.name]))
    x = video_design(study, work, ids, rr.loc[ids, "ridge_median"].to_numpy())
    y = cohort.loc[ids, "wob_binary"].to_numpy()
    fit = head(x, y, np.arange(len(development)))
    scaled = fit[0].transform(x[-1:])[0]
    contributions = scaled * fit[1].coef_[0]
    if contributions.shape != (168,):
        raise ValueError("Expected 128 clip summaries and 40 motion descriptors")
    terms = np.array(
        [fit[1].intercept_[0], contributions[:128].sum(), contributions[128:].sum()]
    )
    if not np.isclose(expit(terms.sum()), expected, rtol=0, atol=1e-7):
        raise ValueError(
            "Illustrated contributions disagree with the saved held-out prediction"
        )
    return terms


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
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
    from spatial_motion import motion_crop

    frame = crop_frame(study, child)
    motion = motion_crop(study, work, child)
    example = rr.loc[child.name]
    case = (
        predictions.query("protocol == 'held_site'")
        .set_index("child_id")
        .loc[child.name]
    )
    terms = example_log_odds(study, work, c, rr, child, case.direct_video)
    fig = plt.figure(figsize=(7.5, 5.35))
    canvas = fig.add_axes([0, 0, 1, 1], zorder=-1)
    canvas.set(xlim=(0, 1), ylim=(0, 1))
    canvas.axis("off")
    ink, grey = "#312d35", "#55505a"
    copper, indigo = "#984a2d", "#483f70"

    def label(x, y, s, size=8.4, color=ink, bold=False, **kw):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            va="center",
            **kw,
        )

    def box(x, y, width, height, fill, edge, shadow=False):
        if shadow:
            canvas.add_patch(
                FancyBboxPatch(
                    (x + 0.003, y - 0.006),
                    width,
                    height,
                    boxstyle="round,pad=0,rounding_size=.009",
                    lw=0,
                    fc="#ded9d4",
                    alpha=0.7,
                )
            )
        canvas.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0,rounding_size=.009",
                lw=0.65,
                ec=edge,
                fc=fill,
            )
        )

    def arrow(points):
        # Every charcoal arrow has the same meaning: an input to the next step.
        if len(points) > 2:
            canvas.plot(*zip(*points[:-1]), lw=1.15, color=ink, solid_capstyle="round")
        canvas.add_patch(
            FancyArrowPatch(
                points[-2],
                points[-1],
                arrowstyle="-|>",
                color=ink,
                lw=1.15,
                mutation_scale=8,
                shrinkA=0,
                shrinkB=0,
            )
        )

    # Images, spectra and encoder features are real measurements. Only the four
    # shaded encoder stages are schematic, with their channel widths labelled.
    label(0.023, 0.954, "A", 13, grey, True)
    label(0.048, 0.954, "Study recording", 10.1, ink, True)
    label(0.247, 0.954, "B", 13, copper, True)
    label(0.274, 0.954, "Image motion", 10.1, ink, True)
    label(0.510, 0.954, "C", 13, copper, True)
    label(0.536, 0.954, "Breathing rhythm", 10.1, ink, True)
    label(0.804, 0.954, "Held-out estimates", 10.1, ink, True)

    # A lightly offset film mount and explicit annotation are kept outside the
    # torso crop. Neither the mount nor the dashed boundary is anatomical.
    box(0.022, 0.716, 0.181, 0.119, "#dfd5c9", "#b8ab9e")
    box(0.026, 0.723, 0.182, 0.118, "#f8f4ee", "#b5a898", True)
    photo = axes(fig, [0.032, 0.730, 0.170, 0.104])
    photo.imshow(frame)
    photo.axis("off")
    boundary = (0.52 - 0.26) / (0.75 - 0.26) * frame.shape[0]
    photo.axhline(boundary, color="white", lw=1.3, ls=(0, (3, 2)))
    for yy, name in [(0.75, "Upper"), (0.24, "Lower")]:
        photo.text(
            0.94,
            yy,
            name,
            transform=photo.transAxes,
            ha="right",
            va="center",
            size=7.5,
            color="white",
            bbox=dict(fc="#312622", ec="none", alpha=0.8, pad=1.2),
        )
    label(0.024, 0.892, "One-minute colour video", 8.0, grey)
    label(0.025, 0.675, "Torso crop at 12 s", 8.6, ink, True)
    label(
        0.025,
        0.615,
        "Dashes mark the boundary\nbetween measurement bands.",
        8.1,
        grey,
        linespacing=1.16,
    )

    arrow([(0.206, 0.768), (0.239, 0.768)])
    flow = axes(fig, [0.249, 0.726, 0.192, 0.117])
    # Use the same physical crop and display aspect as the source image.
    flow.imshow(motion, cmap="inferno", interpolation="nearest", vmin=0)
    flow.axis("off")
    label(0.248, 0.893, "Whole-frame shift removed", 8.0, grey)
    bar = axes(fig, [0.251, 0.690, 0.186, 0.012])
    scale = fig.colorbar(
        flow.images[0],
        cax=bar,
        orientation="horizontal",
        ticks=[0, float(motion.max())],
    )
    scale.outline.set_visible(False)
    scale.ax.set_xticklabels(["0", f"{motion.max():.2f}"], size=7.1)
    scale.ax.tick_params(length=0, pad=1)
    label(0.247, 0.621, "Mean displacement, 12–14 s", 8.15, ink, True)
    label(0.247, 0.586, "Pixels per retained-frame interval", 7.5, grey)

    arrow([(0.446, 0.768), (0.505, 0.768)])
    cadence = axes(fig, [0.553, 0.694, 0.194, 0.157])
    heat = LinearSegmentedColormap.from_list(
        "cadence", ["#211d36", "#493059", "#91516c", "#d68865", "#f8dba5"]
    )
    cadence.pcolormesh(
        tp,
        tracker.GRID,
        spectrum.T,
        shading="nearest",
        cmap=heat,
        vmin=-2,
        vmax=2.7,
        rasterized=True,
    )
    cadence.plot(tp, path, color="#2b2330", lw=2.6)
    cadence.plot(tp, path, color="white", lw=1.2)
    cadence.set(
        xlim=(tp.min(), tp.max()),
        ylim=(10, 120),
        yticks=[10, 60, 120],
        xticks=[15, 30, 45],
        xlabel="Time (s)",
    )
    cadence.tick_params(axis="both", labelsize=7, length=2, pad=1)
    cadence.xaxis.label.set_size(7.3)
    label(0.511, 0.891, "Candidate rate (breaths/min)", 8.0, grey)
    label(0.511, 0.604, "White line tracks breathing rate", 8.1, ink, True)
    label(0.511, 0.568, "Brighter colours show stronger rhythm", 7.5, grey)
    label(0.511, 0.533, "12 tracks feed the rate correction", 7.65, grey)
    arrow([(0.755, 0.768), (0.794, 0.768)])
    # One unfilled handset outline. All numbers are offline held-out estimates.
    # The screen shows how a reader might see the two outputs together.
    canvas.add_patch(
        FancyBboxPatch(
            (0.801, 0.211),
            0.186,
            0.610,
            boxstyle="round,pad=0,rounding_size=.020",
            linewidth=1.35,
            edgecolor=ink,
            facecolor="white",
        )
    )
    canvas.plot(
        [0.870, 0.916], [0.800, 0.800], color=ink, lw=2.6, solid_capstyle="round"
    )
    canvas.plot(
        [0.988, 0.988], [0.608, 0.666], color=ink, lw=1.65, solid_capstyle="round"
    )
    canvas.plot([0.815, 0.973], [0.550, 0.550], color="#c6bfc8", lw=0.65)
    canvas.plot(
        [0.865, 0.925], [0.232, 0.232], color=ink, lw=1.65, solid_capstyle="round"
    )
    label(0.814, 0.756, "Respiratory rate", 8.6, copper, True)
    label(0.814, 0.683, f"{example.ridge_corrected:.1f}", 21, ink, True)
    label(0.815, 0.628, "breaths/min", 8.1, grey)
    label(0.815, 0.583, f"Expert count: {example.actual_rr:g}", 7.7, grey)
    label(0.814, 0.507, "Difficult breathing", 8.4, indigo, True)
    label(0.814, 0.442, f"{case.direct_video:.2f}", 20, ink, True)
    label(0.815, 0.396, "Raw video score", 7.9, grey)
    label(0.815, 0.338, f"Development cut-off: {case.threshold:.2f}", 7.6, ink)
    recorded = "yes" if int(child.wob_binary) else "no"
    label(0.815, 0.293, f"Provider recorded: {recorded}", 7.5, grey)
    label(0.894, 0.179, "Illustrative phone display", 7.6, grey, ha="center")

    # Paths only use the gap between the evidence and the schematic below.
    arrow([(0.107, 0.563), (0.107, 0.455)])
    arrow([(0.348, 0.551), (0.348, 0.486), (0.667, 0.486), (0.667, 0.432)])
    label(0.444, 0.507, "40 local motion features", 8.0, copper, True)
    box(0.020, 0.099, 0.468, 0.343, "#f3f1f7", "#c7c1d4")
    label(0.033, 0.408, "D", 13, indigo, True)
    label(0.062, 0.408, "Video encoder", 10.3, ink, True)
    label(0.034, 0.366, "R3D-18 with fixed weights, 16-frame clips", 8.4, grey)

    # Isometric glyphs depict the four successive residual stages of R3D-18.
    for j, (width, height, channels) in enumerate(
        [
            (0.039, 0.089, 64),
            (0.045, 0.079, 128),
            (0.050, 0.070, 256),
            (0.054, 0.059, 512),
        ]
    ):
        x = 0.048 + j * 0.102
        y = 0.273 - height / 2
        dx = 0.015
        dy = 0.015
        base = ["#9588b4", "#8174a6", "#6c6095", "#594d80"][j]
        for vertices, fill in [
            (
                [
                    (x, y + height),
                    (x + dx, y + height + dy),
                    (x + dx + width, y + height + dy),
                    (x + width, y + height),
                ],
                "#d9d4e7",
            ),
            (
                [
                    (x + width, y),
                    (x + dx + width, y + dy),
                    (x + dx + width, y + height + dy),
                    (x + width, y + height),
                ],
                "#49405f",
            ),
            ([(x, y), (x + width, y), (x + width, y + height), (x, y + height)], base),
        ]:
            canvas.add_patch(
                Polygon(
                    vertices, closed=True, facecolor=fill, edgecolor="#50465f", lw=0.48
                )
            )
        # Separate the two residual blocks drawn within each stage.
        seam = x + width * 0.5
        canvas.plot(
            [seam, seam, seam + dx],
            [y, y + height, y + height + dy],
            color="#f2eef8",
            lw=0.82,
        )
        label(
            x + width / 2 + dx * 0.25,
            0.198,
            str(channels),
            8.0,
            indigo,
            True,
            ha="center",
        )
        if j < 3:
            arrow([(x + width + dx + 0.006, 0.274), (x + 0.096, 0.274)])
    label(0.034, 0.166, "Channels per stage", 7.8, grey)
    label(0.034, 0.126, "512 values per clip", 8.1, ink, True)
    act = axes(fig, [0.259, 0.152, 0.211, 0.031])
    lim = np.quantile(np.abs(latent), 0.99)
    act.pcolormesh(
        time,
        np.arange(1, 65),
        latent.T,
        shading="nearest",
        cmap="PuOr_r",
        vmin=-lim,
        vmax=lim,
        rasterized=True,
    )
    act.axis("off")
    label(0.260, 0.126, "64 projected features by clip", 7.55, grey)

    arrow([(0.492, 0.270), (0.510, 0.270)])
    box(0.516, 0.086, 0.244, 0.337, "#ffffff", "#d2cdd4")
    label(0.527, 0.393, "E", 12, indigo, True)
    label(0.550, 0.393, "Difficult-breathing classifier", 8.6, ink, True)
    label(0.528, 0.352, "Terms in this child's log odds", 7.9, grey)
    # Signed group sums are on an additive scale. Thin connectors carry each
    # cumulative logit forward, and all bar lengths use the same horizontal scale.
    cumulative = np.r_[0, np.cumsum(terms)]
    left, right = 0.528, 0.745

    def term_x(value):
        low = min(0, cumulative.min())
        high = max(0, cumulative.max())
        return left + (value - low) / max(high - low, 0.001) * (right - left)

    for j, (name, amount, color) in enumerate(
        zip(
            ["Intercept", "128 clip features", "40 motion features"],
            terms,
            [grey, indigo, copper],
        )
    ):
        y = 0.320 - j * 0.063
        label(left, y, name, 7.9, ink)
        label(right, y, f"{amount:.3f}", 8.1, color, True, ha="right")
        x0, x1 = term_x(cumulative[j]), term_x(cumulative[j + 1])
        canvas.plot(
            [x0, x1], [y - 0.022, y - 0.022], color=color, lw=3.1, solid_capstyle="butt"
        )
        if j < 2:
            canvas.plot([x1, x1], [y - 0.024, y - 0.042], color="#9c969f", lw=0.55)
    label(left, 0.142, "Total log odds", 8.2, ink, True)
    label(right, 0.142, f"{sum(terms):.3f}", 8.2, ink, True, ha="right")
    label(left, 0.105, "Logistic transform gives the score", 7.35, grey)
    arrow([(0.764, 0.270), (0.781, 0.270), (0.781, 0.442), (0.796, 0.442)])

    label(
        0.985,
        0.045,
        "Same child, facility held out during fitting.",
        8.1,
        grey,
        ha="right",
    )
    export(fig, out, "figure1")
    return {
        "pipeline_sampling": "middle child after sorting study IDs; fixed time 12 s",
        "upper_band_16s_path_matches_cache": True,
    }


def draw_rr(out, c, rr):
    frame = rr.join(c[["facility_code", "age"]], validate="one_to_one")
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

    fig = plt.figure(figsize=(7.0, 6.65))
    header(fig, 0.028, 0.961, "A", "Predicted and reference rates")
    header(fig, 0.519, 0.961, "B", "Bland–Altman agreement")
    agreement = axes(fig, [0.095, 0.650, 0.366, 0.236])
    bland_altman = axes(fig, [0.585, 0.650, 0.374, 0.236])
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
        bbox_to_anchor=(0.5, 0.942),
        ncol=3,
        handletextpad=0.0,
        columnspacing=1.8,
    )
    header(fig, 0.028, 0.526, "C", "Mean absolute error")
    header(fig, 0.519, 0.526, "D", "Paired change in absolute error")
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
    group_axes = axes(fig, [0.134, 0.263, 0.325, 0.214])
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
            color=INDIGO,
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

    distribution = axes(fig, [0.585, 0.263, 0.374, 0.214])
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
        violin.set(facecolor="#c4c5e0", edgecolor=INDIGO, linewidth=0.8, alpha=0.92)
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
    header(
        fig,
        0.028,
        0.158,
        "E",
        "Paired classifications at the age-specific fast-breathing threshold",
    )
    cutoff = np.select([frame.age < 2, frame.age < 12], [60, 50], default=40)
    actual_fast = reference >= cutoff
    tracker_correct = (predicted >= cutoff) == actual_fast
    forest_correct = (frame.paper_forest.to_numpy() >= cutoff) == actual_fast
    columns = [
        ("Both correct", 0.39, tracker_correct & forest_correct, INK),
        ("Forest error corrected", 0.576, tracker_correct & ~forest_correct, INDIGO),
        ("New tracker error", 0.759, ~tracker_correct & forest_correct, RUST),
        ("Both incorrect", 0.92, ~tracker_correct & ~forest_correct, INK),
    ]
    fig.text(0.03, 0.118, "Expert reference", weight="bold", va="center", size=8.2)
    for title, x, _, color in columns:
        fig.text(
            x,
            0.118,
            title,
            ha="center",
            va="center",
            color=color,
            weight="bold",
            size=8.2,
        )
    for y, label, selected in [
        (0.078, "At or above threshold", actual_fast),
        (0.035, "Below threshold", ~actual_fast),
    ]:
        fig.text(0.03, y, f"{label} (n={selected.sum()})", va="center", size=8.5)
        for _, x, group, color in columns:
            fig.text(
                x,
                y,
                str(np.count_nonzero(selected & group)),
                ha="center",
                va="center",
                weight="bold",
                size=10.2,
                color=color,
            )
    for y in (0.099, 0.057):
        fig.add_artist(
            Line2D(
                [0.03, 0.974], [y, y], transform=fig.transFigure, color=RULE, lw=0.65
            )
        )
    export(fig, out, "figure2")


def roc_panel(ax, block):
    grid = np.linspace(0, 1, 401)
    for col, name, color, style in [
        ("direct_video", "Video only", INDIGO, "-"),
        ("paper_rr_guided", "Temporal reference", MUTED, "--"),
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


def draw_wob(out, predictions, auc, child_ids):
    from paired import ece
    from matplotlib.transforms import blended_transform_factory
    from sklearn.metrics import average_precision_score, precision_recall_curve

    fig = plt.figure(figsize=(7.0, 6.42))
    header(fig, 0.032, 0.967, "A", "Held-out children")
    header(fig, 0.525, 0.967, "B", "Held-out facility groups")
    for x, d in [(0.108, "child"), (0.601, "held_site")]:
        roc_panel(
            axes(fig, [x, 0.671, 0.355, 0.246]), predictions[predictions.protocol == d]
        )
    header(fig, 0.032, 0.575, "C", "Calibration in held-out children")
    header(fig, 0.525, 0.575, "D", "Precision–recall in held-out children")
    a = axes(fig, [0.108, 0.332, 0.355, 0.203])
    child = predictions[predictions.protocol == "child"]
    colors = [MUTED, INDIGO]
    for col, label, style, color in zip(
        ("direct_video", "direct_calibrated"),
        ("Raw score", "Calibrated probability"),
        ("--", "-"),
        colors,
    ):
        pts = []
        for _, g in child.groupby("repeat"):
            # Use the same child order and rank bins as the reported ECE, including ties.
            ordered = g.set_index("child_id").loc[child_ids]
            _, bins = ece(ordered.actual_wob.to_numpy(), ordered[col].to_numpy())
            pts.append(bins[["predicted", "observed"]].to_numpy())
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
    pr = axes(fig, [0.601, 0.332, 0.355, 0.203])
    outcomes = child.drop_duplicates("child_id").actual_wob
    positives = int(outcomes.sum())
    counts = np.arange(1, positives + 1)
    recall_edges = np.arange(positives + 1) / positives
    for col, name, color, style in [
        ("direct_video", "Video only", INDIGO, "-"),
        ("paper_rr_guided", "Temporal reference", MUTED, "--"),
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
    header(
        fig,
        0.032,
        0.218,
        "E",
        "Paired change in ROC AUC, video-only minus temporal reference",
    )
    contrast = axes(fig, [0.450, 0.075, 0.262, 0.119])
    contrast.axvline(0, color=MUTED, ls=(0, (3, 3)), lw=0.85)
    results = auc.loc[auc.model == "direct_video"].set_index(["protocol", "comparison"])
    comparisons = [
        ("Held-out children, all pairs", "child", "pooled"),
        ("Held-out facilities, within and across groups", "held_site", "pooled"),
        ("Held-out facilities, same group only", "held_site", "within_facility_pairs"),
    ]
    label_positions = blended_transform_factory(fig.transFigure, contrast.transData)
    for row, (design, protocol, comparison) in enumerate(comparisons):
        stats = results.loc[(protocol, comparison)]
        estimate, lo, hi = stats[["paired_difference", "diff_low", "diff_high"]]
        contrast.errorbar(
            estimate,
            row,
            xerr=[[estimate - lo], [hi - estimate]],
            marker="o",
            ms=4.2,
            capsize=2.2,
            lw=1.3,
            color=INDIGO,
        )
        contrast.text(
            0.034,
            row,
            design,
            ha="left",
            va="center",
            transform=label_positions,
            size=8.35,
        )
        interval = f"{estimate:+.3f} ({lo:+.3f} to {hi:+.3f})".replace("-", "−")
        contrast.text(
            0.739,
            row,
            interval,
            ha="left",
            va="center",
            transform=label_positions,
            size=8.35,
        )
    contrast.set(
        ylim=(2.50, -0.50),
        xlim=(-0.105, 0.365),
        xticks=[-0.1, 0, 0.1, 0.2, 0.3],
        yticks=[],
        xlabel="Difference in ROC AUC",
    )
    contrast.spines["left"].set_visible(False)
    fig.text(0.739, 0.196, "Difference (95% CI)", ha="left", size=8, color=MUTED)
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
        ax.plot(time, upper, color=INDIGO, linewidth=0.85)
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
    draw_wob(args.out, preds, read(work / "aggregates/wob_auc.csv"), c.index)
    draw_groups(args.out, c, preds)
    report["illustrative_cases"] = draw_cases(args.study, work, args.out, c, preds)
    (args.out / "figure_checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    main()
