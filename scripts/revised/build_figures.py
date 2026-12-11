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
    example = rr.loc[child.name]
    fig = plt.figure(figsize=(7.0, 5.55))
    x1, x2 = 0.032, 0.530
    header(fig, x1, 0.964, "A", "Study recording")
    header(fig, x2, 0.964, "B", "Camera-corrected movement")
    a = axes(fig, [0.033, 0.676, 0.456, 0.251])
    frame = crop_frame(study, child)
    a.imshow(frame)
    a.axis("off")
    # The upper/lower profiles are rectangular bands in the full, uncropped frame.
    # Their shared boundary falls at 52% of full-frame height.
    boundary = (0.52 - 0.26) / (0.75 - 0.26)
    a.axhline(
        boundary * frame.shape[0], color="white", ls=(0, (4, 3)), lw=0.9, alpha=0.9
    )
    for label, height in [("Upper", 1 - boundary / 2), ("Lower", (1 - boundary) / 2)]:
        a.text(
            0.966,
            height,
            label,
            color="white",
            ha="right",
            va="center",
            transform=a.transAxes,
            bbox=dict(facecolor="#152023", alpha=0.63, edgecolor="none", pad=1.5),
            size=8.5,
        )
    a.text(
        0.03,
        0.06,
        "12 s",
        color="white",
        va="bottom",
        transform=a.transAxes,
        weight="bold",
        fontsize=9,
        bbox=dict(facecolor="#152023", alpha=0.72, edgecolor="none", pad=2.2),
    )
    b = axes(fig, [0.601, 0.702, 0.366, 0.182])
    t = (np.arange(len(crop)) + 1) / fs
    select = (t >= 8) & (t <= 24)
    for i, color, label in [(0, TEAL, "Upper band"), (2, RUST, "Lower band")]:
        b.plot(t[select], crop[select, i, 1], lw=0.95, color=color, label=label)
    b.axvline(12, ls=":", lw=0.8, color=MUTED, zorder=0)
    b.axhline(0, color=RULE, lw=0.6, zorder=0)
    b.set(
        xlim=(8, 24),
        xticks=[8, 12, 16, 20, 24],
        xlabel="Time (s)",
        ylabel="Vertical motion (px)",
    )
    b.legend(
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.00),
        ncol=2,
        handlelength=1.35,
        columnspacing=1,
        borderaxespad=0,
    )
    fig.text(
        x1, 0.609, "Torso crop with upper and lower motion bands", size=8.5, color=MUTED
    )
    fig.text(
        x2, 0.609, "Whole-frame median displacement removed", size=8.5, color=MUTED
    )
    fig.add_artist(
        Line2D(
            [x1, 0.971], [0.574, 0.574], transform=fig.transFigure, lw=0.8, color=RULE
        )
    )
    header(fig, x1, 0.529, "C", "Respiratory rate")
    header(fig, x2, 0.529, "D", "Recorded difficult breathing")
    f = axes(fig, [0.101, 0.261, 0.382, 0.202])
    speclim = (-2, 2.7)
    heat = f.pcolormesh(
        tp,
        tracker.GRID,
        spectrum.T,
        shading="nearest",
        cmap="viridis",
        vmin=speclim[0],
        vmax=speclim[1],
        rasterized=True,
    )
    f.plot(tp, path, color="white", lw=2.1)
    f.plot(tp, path, color="#17232b", lw=0.7)
    f.set(
        ylabel="Cadence (breaths/min)",
        xlabel="Window centre (s)",
        xlim=(tp.min(), tp.max()),
        ylim=(10, 120),
        yticks=[20, 50, 80, 110],
        xticks=[10, 20, 30, 40, 50],
    )
    fig.text(
        0.102, 0.480, "Upper-band spectrum and tracked cadence", size=8.2, color=MUTED
    )
    d = axes(fig, [0.600, 0.261, 0.367, 0.202])
    lim = np.quantile(np.abs(latent), 0.99)
    emb = d.pcolormesh(
        time,
        np.arange(1, 65),
        latent.T,
        cmap="PuOr_r",
        shading="nearest",
        vmin=-lim,
        vmax=lim,
        rasterized=True,
    )
    d.set(
        ylabel="Projected feature",
        xlabel="Clip centre (s)",
        xlim=(time.min(), time.max()),
        ylim=(0.5, 64.5),
        yticks=[1, 32, 64],
        xticks=[10, 20, 30, 40, 50],
    )
    fig.text(
        0.600,
        0.480,
        "Frozen R3D-18 features from consecutive clips",
        size=8.2,
        color=MUTED,
    )
    for artist, x, label, vmin, vmax in [
        (heat, 0.102, "Log spectral evidence", speclim[0], speclim[1]),
        (emb, 0.600, "Projected activation", -lim, lim),
    ]:
        bar = fig.colorbar(
            artist,
            cax=axes(fig, [x, 0.170, 0.123, 0.012]),
            orientation="horizontal",
            ticks=[vmin, vmax],
        )
        bar.ax.set_xticklabels([f"{vmin:.1f}", f"{vmax:.1f}"], fontsize=6.8)
        bar.ax.tick_params(length=1.2, pad=0.4)
        fig.text(x + 0.147, 0.172, label, va="center", fontsize=7.7, color=MUTED)
    fig.text(
        x1,
        0.105,
        "12 cadence tracks with correction",
        size=9.1,
        weight="bold",
        color=TEAL,
    )
    fig.text(
        x1,
        0.067,
        f"Held-out estimate   {example.ridge_corrected:.1f} breaths/min",
        size=9.2,
    )
    fig.text(
        x1, 0.032, f"Expert reference      {example.actual_rr:g} breaths/min", size=9.2
    )
    fig.text(
        x2,
        0.105,
        "Video features and regional motion",
        size=9.1,
        weight="bold",
        color=PURPLE,
    )
    fig.text(x2, 0.067, "Regional motion measured in 14 windows × 6 regions", size=8.5)
    case = predictions[
        (predictions.child_id == child.name) & (predictions.protocol == "held_site")
    ].iloc[0]
    fig.text(
        x2, 0.032, f"Held-out video-only score   {case.direct_video:.2f}", size=9.2
    )
    export(fig, out, "figure1")
    return {
        "pipeline_sampling": "middle child after sorting study IDs; fixed time 12 s",
        "upper_band_16s_path_matches_cache": True,
    }


def draw_rr(out, c, rr):
    frame = rr.join(c[["facility_code"]])
    y = frame.actual_rr.to_numpy()
    p = frame.ridge_corrected.to_numpy()
    err = p - y
    avg = (p + y) / 2
    bias = err.mean()
    spread = 1.96 * err.std(ddof=1)
    fig = plt.figure(figsize=(7.0, 5.4))
    header(fig, 0.032, 0.955, "A", "Predicted and reference rates")
    header(fig, 0.525, 0.955, "B", "Agreement")
    a = axes(fig, [0.105, 0.536, 0.352, 0.335])
    b = axes(fig, [0.603, 0.536, 0.357, 0.335])
    for site, (label, color, marker) in SITE.items():
        ok = (frame.facility_code == site).to_numpy()
        a.scatter(
            y[ok],
            p[ok],
            s=9,
            c=color,
            marker=marker,
            alpha=0.62,
            linewidths=0,
            label=label,
        )
        b.scatter(
            avg[ok], err[ok], s=8, c=color, marker=marker, alpha=0.54, linewidths=0
        )
    limits = (
        int(np.floor(min(y.min(), p.min()) / 10)) * 10,
        int(np.ceil(max(y.max(), p.max()) / 10)) * 10,
    )
    a.plot(limits, limits, ls=(0, (4, 3)), lw=0.9, color=MUTED, zorder=0)
    a.set(
        xlim=limits,
        ylim=limits,
        xlabel="Expert reference (breaths/min)",
        ylabel="Predicted (breaths/min)",
    )
    b.set(
        xlabel="Mean of reference and prediction (breaths/min)",
        ylabel="Prediction minus reference (breaths/min)",
    )
    for line in [bias - spread, bias, bias + spread]:
        b.axhline(
            line, ls="-" if line == bias else (0, (4, 3)), lw=0.85, color=INK, zorder=0
        )
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.52, 0.939),
        ncol=3,
        handletextpad=0.0,
        columnspacing=1.75,
    )
    header(fig, 0.032, 0.399, "C", "Absolute error by facility and reference rate")
    grps = (
        [("All", np.ones(len(y), bool))]
        + [(s[0], (frame.facility_code == i).to_numpy()) for i, s in SITE.items()]
        + [("<40", y < 40), ("40–59", (y >= 40) & (y < 60)), ("≥60", y >= 60)]
    )
    old = abs(frame.paper_forest.to_numpy() - y)
    new = abs(err)
    ax = axes(fig, [0.107, 0.105, 0.850, 0.222])
    for i, (label, sel) in enumerate(grps):
        x1, x2 = i - 0.08, i + 0.08
        p0, p1 = old[sel].mean(), new[sel].mean()
        ax.plot([x1, x2], [p0, p1], color=RULE, lw=1)
        ax.plot(
            x1,
            p0,
            "o",
            mec=MUTED,
            mfc="white",
            mew=1.15,
            label="Previous forest" if not i else None,
        )
        ax.plot(x2, p1, "D", color=TEAL, label="Cadence tracker" if not i else None)
    ax.set(
        ylabel="MAE (breaths/min)",
        xticks=np.arange(7),
        xticklabels=[f"{name}\n(n = {sel.sum()})" for name, sel in grps],
        xlim=(-0.48, 6.45),
        ylim=(0, 17.5),
        yticks=[0, 5, 10, 15],
    )
    ax.axvline(3.5, color=RULE, lw=0.7)
    ax.legend(loc="upper left", ncol=2, handletextpad=0.2, borderaxespad=0.05)
    fig.text(
        0.746, 0.015, "Reference rate (breaths/min)", ha="center", color=MUTED, size=8.1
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
    fig = plt.figure(figsize=(7.0, 4.85))
    header(fig, 0.032, 0.956, "A", "Held-out children")
    header(fig, 0.525, 0.956, "B", "Held-out facility groups")
    for x, d in [(0.108, "child"), (0.601, "held_site")]:
        roc_panel(
            axes(fig, [x, 0.564, 0.355, 0.326]), predictions[predictions.protocol == d]
        )
    header(fig, 0.033, 0.416, "C", "Calibration in held-out children")
    a = axes(fig, [0.109, 0.112, 0.468, 0.230])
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
    handles, labels = a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.615, 0.22),
        borderaxespad=0,
    )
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
    g = predictions.query("protocol == 'child' and actual_wob == 1")
    summary = g.groupby("child_id").agg(
        score=("direct_video", "mean"),
        decisions=("predicted_wob", "sum"),
        repeats=("repeat", "nunique"),
    )
    chosen = []
    for typical in (True, False):
        subset = summary[(summary.decisions > summary.repeats / 2) == typical]
        # Stable child order breaks ties; median score is computed separately in each outcome group.
        chosen.append(
            (subset.score - subset.score.median())
            .abs()
            .sort_values(kind="stable")
            .index[0]
        )
    fig = plt.figure(figsize=(7.0, 3.85))
    rows = []
    for i, index in enumerate(chosen):
        child = c.loc[index]
        ex = g[g.child_id == index].sort_values("repeat")
        positive = int(ex.predicted_wob.sum())
        ybase = 0.57 - i * 0.46
        header(
            fig,
            0.034,
            ybase + 0.357,
            ("A", "B")[i],
            f"Provider-positive child, detected in {positive} of {len(ex)} test repeats",
        )
        a = axes(fig, [0.034, ybase + 0.056, 0.260, 0.219])
        photo = crop_frame(study, child)
        a.imshow(photo[:, int(0.17 * photo.shape[1]) : int(0.91 * photo.shape[1])])
        a.axis("off")
        a.set_title("Torso at 12 s", fontsize=8.5, pad=2)
        with np.load(work / "traces" / (index + ".npz")) as data:
            crop, fs = data["crop"], float(data["fs"])
        time = (np.arange(len(crop)) + 1) / fs
        sel = (time >= 8) & (time <= 20)
        b = axes(fig, [0.370, ybase + 0.058, 0.239, 0.205])
        b.plot(time[sel], crop[sel, 0, 1], lw=0.8, color=TEAL)
        b.axvline(12, color=MUTED, ls=":", lw=0.7)
        b.set(
            title="Upper-band movement",
            xlabel="Time (s)",
            ylabel="Motion (px)",
            xticks=[8, 12, 16, 20],
            xlim=(8, 20),
        )
        b.title.set_fontsize(8.5)
        d = axes(fig, [0.729, ybase + 0.058, 0.232, 0.205])
        x = np.arange(1, len(ex) + 1)
        d.plot(
            x, ex.direct_video, "o-", markersize=2.7, color=PURPLE, label="Video score"
        )
        d.plot(x, ex.threshold, ls="--", lw=1.0, color=MUTED, label="Threshold")
        d.set(
            title="Held-out decisions",
            xlabel="Repeat",
            ylabel="Raw score",
            xticks=[1, 5, 10],
            ylim=(0, max(0.5, ex.direct_video.max() + 0.05, ex.threshold.max() + 0.05)),
        )
        d.title.set_fontsize(8.5)
        rows.append(
            dict(
                panel="AB"[i],
                repeats=len(ex),
                positive=positive,
                mean_score=ex.direct_video.mean(),
                mean_calibrated=ex.direct_calibrated.mean(),
            )
        )
    handles, labels = d.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.825, 0.008),
        ncol=2,
        fontsize=7.5,
        handlelength=1,
        columnspacing=0.7,
        handletextpad=0.3,
    )
    fig.add_artist(
        Line2D(
            [0.035, 0.967],
            [0.503, 0.503],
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
