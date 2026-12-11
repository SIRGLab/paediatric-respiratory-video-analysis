#!/usr/bin/env python3
"""Build publication figures and auditable secondary tables for the LaTeX paper.

Most panels are generated from held-out predictions or aggregate metadata.
Figure 1 may embed explicitly prepared face-excluded, identifier-free study
frame crops; no source filename, child identifier, or free-text annotation is
written to the manuscript directory.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
PAPER = ROOT / "outputs" / "manuscript"
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"
SEED = 20260829
BOOTSTRAPS = 2000

BLUE = "#1368AA"
CYAN = "#2AA6B8"
ORANGE = "#E87524"
GREEN = "#278A5B"
RED = "#BB3E3E"
PURPLE = "#7256A4"
INK = "#17232D"
GREY = "#687680"
LIGHT = "#EEF3F5"
GOLD = "#C59A2D"


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save(fig: plt.Figure, stem: str, *, svg: bool = False) -> None:
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, bbox_inches="tight")
    if svg:
        fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def arrow(axis, start, end, color=GREY, width=1.6, style="-|>"):
    axis.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": style, "color": color, "lw": width, "shrinkA": 2, "shrinkB": 2},
    )


def box(
    axis, xy, width, height, title, lines=(), edge=BLUE, face="white",
    title_color=None, linestyle="-", title_size=9, body_size=7.5,
    body_position=0.43,
):
    x, y = xy
    shape = patches.FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        linewidth=1.6,
        edgecolor=edge,
        facecolor=face,
        linestyle=linestyle,
    )
    axis.add_patch(shape)
    axis.text(
        x + width / 2, y + height - 0.032, title,
        ha="center", va="top", weight="bold", color=title_color or edge,
        fontsize=title_size,
    )
    if lines:
        axis.text(
            x + width / 2, y + height * body_position, "\n".join(lines),
            ha="center", va="center", fontsize=body_size, linespacing=1.35,
        )
    return shape


def draw_video_strip(axis, x, y, frame_width, frame_height):
    """Show two face-excluded study frames separated by an ellipsis."""
    draw_clinical_frame(axis, "figure1_study_frame_1.png", x, y, frame_width, frame_height)
    axis.text(x + frame_width + 0.012, y + 0.50 * frame_height, "...", ha="center", va="center", fontsize=12, color=GREY, weight="bold")
    draw_clinical_frame(axis, "figure1_study_frame_2.png", x + frame_width + 0.027, y, frame_width, frame_height)


def draw_clinical_frame(axis, filename, x, y, width, height):
    """Place a prepared clinical crop without distorting its aspect ratio."""
    path = FIGURES / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {filename}; run scripts/build_figure1_clinical_frames.py first."
        )
    image = plt.imread(path)
    image_ratio = image.shape[1] / image.shape[0]
    position = axis.get_position()
    x_scale = position.width * axis.figure.get_figwidth()
    y_scale = position.height * axis.figure.get_figheight()
    box_ratio = (width * x_scale) / (height * y_scale)
    if box_ratio > image_ratio:
        image_height = height
        image_width = image_ratio * image_height * y_scale / x_scale
        image_x = x + (width - image_width) / 2
        image_y = y
    else:
        image_width = width
        image_height = image_width * x_scale / (image_ratio * y_scale)
        image_x = x
        image_y = y + (height - image_height) / 2
    axis.add_patch(
        patches.FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.004",
            fc="#E8EEF0", ec=INK, lw=1.0, zorder=1,
        )
    )
    axis.imshow(
        image,
        extent=(image_x, image_x + image_width, image_y, image_y + image_height),
        interpolation="lanczos", aspect="auto", zorder=2,
    )
    axis.add_patch(
        patches.FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.004",
            fc="none", ec=INK, lw=1.0, zorder=3,
        )
    )


def make_pipeline_figure() -> None:
    """Build the clinically oriented two-stream workflow for publication."""
    fig, axis = plt.subplots(figsize=(14.2, 6.2))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")

    axis.add_patch(
        patches.FancyBboxPatch(
            (0.012, 0.315), 0.976, 0.655,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor="#FBFCFD", edgecolor="#D7E0E4", linewidth=1.1,
        )
    )
    axis.text(0.025, 0.95, "a", fontsize=14, weight="bold", va="top")
    axis.text(0.060, 0.95, "Selected video model", fontsize=14, weight="bold", va="top")
    axis.text(
        0.060, 0.905,
        "Two complementary representations share a compact prediction head",
        fontsize=10, color=GREY, va="top",
    )

    draw_video_strip(axis, 0.027, 0.565, 0.059, 0.165)
    axis.text(0.100, 0.535, "Example study frames", ha="center", fontsize=10.0, weight="bold")
    axis.text(0.100, 0.504, "60 s | n=332 | 25 frames/s", ha="center", fontsize=8.7, color=GREY)

    box(
        axis, (0.195, 0.655), 0.205, 0.17, "Optical physiology",
        ["fixed upper/lower image bands", "spectra and synchrony", "34 prespecified features"],
        edge=CYAN, face="#F2FAFC", title_size=11.5, body_size=9.4,
        body_position=0.34,
    )
    box(
        axis, (0.195, 0.405), 0.205, 0.17, "Frozen video encoder",
        ["12 clips per recording", "Kinetics-pretrained R3D-18", "512-D vector per clip"],
        edge=ORANGE, face="#FFF7F0", title_size=11.5, body_size=9.4,
        body_position=0.34,
    )
    arrow(axis, (0.172, 0.67), (0.195, 0.74), color=CYAN, width=2.0)
    arrow(axis, (0.172, 0.62), (0.195, 0.49), color=ORANGE, width=2.0)

    box(
        axis, (0.485, 0.51), 0.19, 0.205, "Temporal fusion",
        ["one-layer transformer", "64-D video + 24-D physiology", "shared 48-D adapter"],
        edge=PURPLE, face="#F7F3FB", title_size=11.5, body_size=9.4,
        body_position=0.34,
    )
    arrow(axis, (0.40, 0.74), (0.485, 0.66), color=CYAN, width=2.0)
    arrow(axis, (0.40, 0.49), (0.485, 0.56), color=ORANGE, width=2.0)
    axis.text(
        0.58, 0.475,
        "class-weighted binary loss + 0.5 x standardised RR loss",
        ha="center", fontsize=9.2, color=GREY,
    )

    box(
        axis, (0.765, 0.655), 0.195, 0.155,
        "Recorded outcome",
        ["Platt-calibrated probability", "inner-fold threshold"],
        edge=BLUE, face="#F0F6FA", title_size=11.5, body_size=9.4,
        body_position=0.31,
    )
    box(
        axis, (0.765, 0.405), 0.195, 0.155, "Auxiliary RR head",
        ["training signal only", "not the reported RR estimator"],
        edge=GOLD, face="#FCF8ED", title_size=11.5, body_size=9.4,
        body_position=0.31,
    )
    arrow(axis, (0.675, 0.64), (0.765, 0.73), color=BLUE, width=2.0)
    arrow(axis, (0.675, 0.575), (0.765, 0.485), color=GOLD, width=2.0)

    for x, width, label in (
        (0.195, 0.205, "Classifier: repeated nested CV"),
        (0.765, 0.195, "Reported RR: optical random forest"),
    ):
        axis.add_patch(
            patches.FancyBboxPatch(
                (x, 0.335), width, 0.048, boxstyle="round,pad=0.006",
                fc="#F3F6F7", ec="#C6D0D5", lw=0.8,
            )
        )
        axis.text(x + width / 2, 0.359, label, ha="center", va="center", fontsize=9.0, color=GREY, weight="bold")

    axis.text(0.025, 0.275, "b", fontsize=14, weight="bold", va="top")
    axis.text(0.060, 0.275, "Regional-motion negative control", fontsize=11.5, weight="bold", va="top")
    axis.text(0.060, 0.232, "Evaluated separately; not part of the selected model", fontsize=9.2, color=GREY, va="top")
    draw_clinical_frame(axis, "figure1_study_frame_reference.png", 0.055, 0.035, 0.10, 0.16)
    draw_clinical_frame(axis, "figure1_study_frame_mask.png", 0.225, 0.035, 0.10, 0.16)
    draw_clinical_frame(axis, "figure1_study_frame_zones.png", 0.395, 0.035, 0.10, 0.16)
    arrow(axis, (0.155, 0.115), (0.225, 0.115), color=GREEN, width=1.8)
    arrow(axis, (0.325, 0.115), (0.395, 0.115), color=GREEN, width=1.8)
    axis.text(0.105, 0.012, "input", ha="center", fontsize=9, color=GREY)
    axis.text(0.275, 0.012, "foreground mask", ha="center", fontsize=9, color=GREY)
    axis.text(0.445, 0.012, "upper/lower image zones", ha="center", fontsize=9, color=GREY)
    box(
        axis, (0.565, 0.045), 0.17, 0.13, "188 regional features",
        ["motion, spectra, synchrony", "mask coverage and stability"],
        edge=GREEN, face="#F1F8F4", title_size=10.5, body_size=8.8,
        body_position=0.28,
    )
    arrow(axis, (0.495, 0.115), (0.565, 0.11), color=GREEN, width=1.8)
    box(
        axis, (0.80, 0.045), 0.16, 0.13, "Negative control",
        ["zones AUC 0.524", "+ optical AUC 0.554"],
        edge=RED, face="#FBF1F1", title_size=10.5, body_size=8.8,
        body_position=0.28,
    )
    arrow(axis, (0.735, 0.11), (0.80, 0.11), color=RED, width=1.8)
    save(fig, "figure1_pipeline", svg=True)


def make_rr_figure() -> None:
    rr = pd.read_csv(ROOT / "outputs/optical_flow_baseline/rr_predictions.csv", dtype={"child_id": str})
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    rr = rr.merge(cohort[["child_id", "facility_code"]], on="child_id", validate="one_to_one")
    error = rr.predicted_rr - rr.actual_rr
    mean = (rr.predicted_rr + rr.actual_rr) / 2
    bias = float(error.mean())
    sd = float(error.std(ddof=1))

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    ax = axes[0]
    colours = rr.facility_code.map({1: BLUE, 2: ORANGE, 3: GREEN})
    ax.scatter(rr.actual_rr, rr.predicted_rr, c=colours, s=19, alpha=0.62, linewidth=0)
    limits = [14, 100]
    ax.plot(limits, limits, ls="--", color=GREY, lw=1.2)
    ax.set(xlim=limits, ylim=limits, xlabel="Reference RR (breaths/min)", ylabel="Predicted RR (breaths/min)", title="a  Leave-one-facility-out predictions")
    correlation = rr.actual_rr.corr(rr.predicted_rr)
    ax.text(0.04, 0.96, f"MAE {error.abs().mean():.2f}/min\nPearson r={correlation:.3f}", transform=ax.transAxes, va="top", fontsize=8.5, bbox={"fc": "white", "ec": "none", "alpha": 0.8})

    ax = axes[1]
    ax.scatter(mean, error, c=colours, s=19, alpha=0.62, linewidth=0)
    ax.axhline(bias, color=INK, lw=1.3)
    ax.axhline(bias + 1.96 * sd, color=RED, lw=1.2, ls="--")
    ax.axhline(bias - 1.96 * sd, color=RED, lw=1.2, ls="--")
    ax.text(96, bias + 0.8, f"bias {bias:.2f}", ha="right", fontsize=7.5)
    ax.text(96, bias + 1.96 * sd + 0.8, f"upper {bias + 1.96 * sd:.2f}", ha="right", fontsize=7.5, color=RED)
    ax.text(96, bias - 1.96 * sd + 0.8, f"lower {bias - 1.96 * sd:.2f}", ha="right", fontsize=7.5, color=RED)
    ax.set(xlabel="Mean of reference and predicted RR", ylabel="Predicted minus reference RR", title="b  Bland-Altman agreement")

    subgroup = pd.read_csv(ROOT / "outputs/paper/tables/rr_subgroups.csv")
    wanted = pd.concat(
        [
            pd.DataFrame([{"level": "Overall", "mae": np.mean(np.abs(error))}]),
            subgroup[subgroup.variable == "facility_label"][["level", "mae"]],
            subgroup[subgroup.variable == "rr_group"][["level", "mae"]],
        ],
        ignore_index=True,
    )
    wanted["label"] = wanted.level.replace({"Community": "Community clinics", "Upazila": "Subdistrict hospital", "ICMH": "Referral hospital"})
    wanted = wanted.iloc[::-1].reset_index(drop=True)
    bar_colours = [RED if label == "greater than or equal to 60" else BLUE for label in wanted.label]
    # CSV retains a unicode greater-than-or-equal sign.
    bar_colours = [RED if "60" in str(label) and "40-59" not in str(label) else BLUE for label in wanted.label]
    ax = axes[2]
    ax.barh(np.arange(len(wanted)), wanted.mae, color=bar_colours, alpha=0.9)
    ax.set_yticks(np.arange(len(wanted)), wanted.label)
    for i, value in enumerate(wanted.mae):
        ax.text(value + 0.3, i, f"{value:.1f}", va="center", fontsize=7.5)
    ax.set(xlabel="Mean absolute error (breaths/min)", title="c  Prespecified stress tests", xlim=(0, 18))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#D9E0E3", lw=0.7)
    handles = [patches.Patch(color=value, label=label) for value, label in [(BLUE, "ICMH"), (ORANGE, "Upazila"), (GREEN, "Community")]]
    axes[0].legend(handles=handles, loc="lower right", fontsize=7.2)
    fig.tight_layout(w_pad=2.1)
    save(fig, "figure2_rr_results")


def load_core_models():
    specs = {
        "Optical flow RF": ("outputs/optical_flow_baseline/wob_tuned_predictions.csv", None),
        "Frozen R3D linear": ("outputs/frozen_r3d18_baseline/wob_predictions.csv", None),
        "Temporal WoB-only": ("outputs/temporal_adapter/predictions.csv", "temporal_wob_only"),
        "Temporal RR-guided": ("outputs/temporal_adapter/predictions.csv", "temporal_rr_guided"),
    }
    result = {}
    for name, (path, condition) in specs.items():
        frame = pd.read_csv(ROOT / path, dtype={"child_id": str})
        if condition:
            frame = frame[frame.condition == condition].copy()
        result[name] = frame
    return result


def repeated_roc(frame):
    grid = np.linspace(0, 1, 201)
    curves = []
    aucs = []
    for repeat, group in frame.groupby("repeat"):
        fpr, tpr, _ = roc_curve(group.actual_wob, group.probability_wob)
        curves.append(np.interp(grid, fpr, tpr))
        aucs.append(roc_auc_score(group.actual_wob, group.probability_wob))
    values = np.asarray(curves)
    return grid, values.mean(axis=0), np.quantile(values, [0.1, 0.9], axis=0), float(np.mean(aucs))


def calibration_points(frame, column, bins=10):
    rows = []
    for repeat, group in frame.groupby("repeat"):
        ordered = group.sort_values(column).copy()
        ordered["bin"] = pd.qcut(np.arange(len(ordered)), bins, labels=False)
        values = ordered.groupby("bin").agg(predicted=(column, "mean"), observed=("actual_wob", "mean"))
        values["repeat"] = repeat
        rows.append(values.reset_index())
    merged = pd.concat(rows)
    return merged.groupby("bin").agg(predicted=("predicted", "mean"), observed=("observed", "mean")).reset_index()


def make_wob_figure() -> None:
    models = load_core_models()
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), gridspec_kw={"width_ratios": [1, 1.2, 1]})
    colours = {"Optical flow RF": CYAN, "Frozen R3D linear": ORANGE, "Temporal WoB-only": PURPLE, "Temporal RR-guided": BLUE}
    ax = axes[0]
    for name in ("Optical flow RF", "Frozen R3D linear", "Temporal RR-guided"):
        grid, mean, bounds, auc = repeated_roc(models[name])
        ax.plot(grid, mean, color=colours[name], lw=2, label=f"{name} ({auc:.3f})")
        ax.fill_between(grid, bounds[0], bounds[1], color=colours[name], alpha=0.08, linewidth=0)
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="a  Observed-WoB discrimination", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7.1, loc="lower right")

    core = pd.read_csv(ROOT / "outputs/paper/tables/model_comparison.csv")
    core = core[["model", "roc_auc", "roc_auc_ci"]].rename(columns={"roc_auc": "estimate", "roc_auc_ci": "ci"})
    extended = pd.read_csv(ROOT / "outputs/paper/tables/extended_video_results.csv")
    extended = extended[["model", "roc_auc_estimate", "roc_auc_ci_low", "roc_auc_ci_high"]]
    extended["estimate"] = extended.roc_auc_estimate
    extended["ci"] = extended.apply(lambda r: f"{r.roc_auc_ci_low:.3f}-{r.roc_auc_ci_high:.3f}", axis=1)
    dense = json.load(open(ROOT / "outputs/dense_whole_video_mil/metrics.json"))
    # The dense metrics file stores repeated-CV point estimates; bootstrap CI is in comparison.json only for differences.
    dense_row = pd.DataFrame([{"model": "Gap-free dense MIL", "estimate": dense["full_cohort"]["roc_auc"]["mean"], "ci": ""}])
    display = pd.concat(
        [
            core[core.model.isin(["Optical flow RF", "Frozen R3D linear", "Pooled fusion adapter", "Temporal fusion", "Temporal RR-guided"])],
            extended[extended.model.isin(["Frozen VideoMAE-base", "Sign-guided quality-aware MIL", "Anatomy-normalized zones"])][["model", "estimate", "ci"]],
            dense_row,
        ],
        ignore_index=True,
    )
    display["model"] = display.model.replace({"Temporal fusion": "Temporal WoB-only", "Locked temporal RR-guided": "Temporal RR-guided"})
    display = display.drop_duplicates("model", keep="first")
    lows, highs = [], []
    for _, row in display.iterrows():
        match = re.findall(r"[0-9.]+", str(row.ci))
        lows.append(float(match[0]) if len(match) >= 2 else np.nan)
        highs.append(float(match[1]) if len(match) >= 2 else np.nan)
    display["low"], display["high"] = lows, highs
    display = display.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(display))
    point_colours = [BLUE if x == "Temporal RR-guided" else (RED if "zones" in x else GREY) for x in display.model]
    ax = axes[1]
    for i, row in display.iterrows():
        if np.isfinite(row.low):
            ax.plot([row.low, row.high], [i, i], color=point_colours[i], lw=1.4)
        ax.scatter(row.estimate, i, s=36, color=point_colours[i], zorder=3)
        ax.text(0.735, i, f"{row.estimate:.3f}", va="center", fontsize=7.1)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_yticks(y, display.model)
    ax.set(xlim=(0.43, 0.76), xlabel="Mean repeated-CV ROC AUC (95% CI)", title="b  Video-only comparisons")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#D9E0E3", lw=0.7)

    ax = axes[2]
    frame = models["Temporal RR-guided"]
    raw = calibration_points(frame, "raw_probability_wob")
    calibrated = calibration_points(frame, "probability_wob")
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1, label="Ideal")
    ece = pd.read_csv(ROOT / "outputs/paper/tables/calibration_ablation.csv").set_index("calibration").ece_mean
    ax.plot(raw.predicted, raw.observed, "o-", color=ORANGE, lw=1.7, ms=4, label=f"Raw; ECE {ece['Raw']:.3f}")
    ax.plot(calibrated.predicted, calibrated.observed, "o-", color=BLUE, lw=1.7, ms=4, label=f"Platt; ECE {ece['Inner-fold Platt']:.3f}")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed proportion", title="c  Inner-fold calibration", xlim=(0, 0.65), ylim=(0, 0.65))
    ax.legend(fontsize=7.2, loc="upper left")
    fig.tight_layout(w_pad=2.2)
    save(fig, "figure3_wob_results")


def bootstrap_repeated_auc(frame, endpoint, probability, n=BOOTSTRAPS):
    repeats = sorted(frame.repeat.unique())
    children = frame[frame.repeat == repeats[0]][["child_id", endpoint]].sort_values("child_id").reset_index(drop=True)
    y = children[endpoint].to_numpy(int)
    matrix = {}
    for repeat in repeats:
        group = frame[frame.repeat == repeat].sort_values("child_id").reset_index(drop=True)
        if not np.array_equal(group.child_id, children.child_id):
            raise AssertionError("Repeated granular predictions contain different children")
        matrix[repeat] = group[probability].to_numpy(float)
    point = float(np.mean([roc_auc_score(y, matrix[r]) for r in repeats]))
    rng = np.random.default_rng(SEED + 7)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(n):
        index = np.r_[rng.choice(positive, len(positive), replace=True), rng.choice(negative, len(negative), replace=True)]
        values.append(np.mean([roc_auc_score(y[index], matrix[r][index]) for r in repeats]))
    return point, float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def expert_vs_wob_table() -> pd.DataFrame:
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_interrater_reliability as reliability

    rows = []
    for row_number, row in reliability.worksheet_rows(reliability.source_bytes(), "scoring paed").items():
        raw_id = row.get("A", "")
        if row_number < 3 or not raw_id.startswith("100-"):
            continue
        child_match = re.search(r"ID-?\s*(\d+)", raw_id, re.I)
        if not child_match:
            raise ValueError(f"Missing child ID in annotation row {row_number}")
        record = {"child_id": child_match.group(1)}
        for name, column in (("recession", "B"), ("breathing_pattern", "H")):
            first = reliability.numeric_prefix(row.get(column, ""))
            second = reliability.iona_value(row.get(column, ""))
            record[f"{name}_doctor1"] = first
            record[f"{name}_doctor2"] = first if second is None else second
        rows.append(record)
    paired = pd.DataFrame(rows)
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})[["child_id", "wob_binary"]]
    granular = pd.read_csv(DERIVED / "granular_annotations.csv", dtype={"child_id": str})[["child_id", "granular_binary_concern"]]
    paired = paired.merge(cohort, on="child_id", validate="one_to_one").merge(granular, on="child_id", validate="one_to_one")
    endpoints = {
        "Derived expert recession concern": paired.granular_binary_concern.astype(int),
        "Doctor 1 significant recession": (paired.recession_doctor1 == 3).astype(int),
        "Doctor 2 significant recession": (paired.recession_doctor2 == 3).astype(int),
        "Doctor 1 significant breathing pattern": (paired.breathing_pattern_doctor1 == 3).astype(int),
        "Doctor 2 significant breathing pattern": (paired.breathing_pattern_doctor2 == 3).astype(int),
    }
    y = paired.wob_binary.to_numpy(int)
    output = []
    for name, prediction in endpoints.items():
        prediction = np.asarray(prediction, int)
        tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
        output.append(
            {
                "endpoint": name,
                "n": len(y),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "accuracy": float((tp + tn) / len(y)),
                "sensitivity": float(tp / (tp + fn)),
                "specificity": float(tn / (tn + fp)),
                "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
                "mcc_phi": float(matthews_corrcoef(y, prediction)),
                "cohen_kappa": float(cohen_kappa_score(y, prediction)),
                "spearman_r": float(spearmanr(y, prediction).statistic),
            }
        )
    result = pd.DataFrame(output)
    result.to_csv(TABLES / "expert_vs_original_wob.csv", index=False)
    return result


def subgroup_auc_intervals(frame):
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv", dtype={"child_id": str})
    cohort["age_group"] = pd.cut(cohort.age, [-1, 1, 11, 59], labels=["0-1 months", "2-11 months", "12-59 months"])
    cohort["rr_group"] = pd.cut(cohort.respiratory_rate, [-np.inf, 39.999, 59.999, np.inf], labels=["RR <40", "RR 40-59", "RR >=60"])
    cohort["sex_group"] = cohort.sex.map({1: "Male", 2: "Female"})
    cohort["facility_group"] = cohort.facility_code.map({1: "Referral hospital", 2: "Subdistrict hospital", 3: "Community clinics"})
    merged = frame.merge(cohort[["child_id", "age_group", "rr_group", "sex_group", "facility_group"]], on="child_id", validate="many_to_one")
    rng = np.random.default_rng(SEED + 11)
    rows = []
    for variable in ("age_group", "sex_group", "facility_group", "rr_group"):
        for level in merged[variable].drop_duplicates():
            group = merged[merged[variable] == level]
            repeats = sorted(group.repeat.unique())
            base = group[group.repeat == repeats[0]].sort_values("child_id")
            y = base.actual_wob.to_numpy(int)
            if len(np.unique(y)) < 2:
                continue
            matrices = {r: group[group.repeat == r].sort_values("child_id").probability_wob.to_numpy(float) for r in repeats}
            point = np.mean([roc_auc_score(y, matrices[r]) for r in repeats])
            positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            samples = []
            for _ in range(BOOTSTRAPS):
                ix = np.r_[rng.choice(positive, len(positive), replace=True), rng.choice(negative, len(negative), replace=True)]
                samples.append(np.mean([roc_auc_score(y[ix], matrices[r][ix]) for r in repeats]))
            rows.append(
                {
                    "variable": variable,
                    "level": str(level),
                    "n": len(y),
                    "positives": int(y.sum()),
                    "auc": float(point),
                    "ci_low": float(np.percentile(samples, 2.5)),
                    "ci_high": float(np.percentile(samples, 97.5)),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / "wob_subgroup_auc_intervals.csv", index=False)
    return result


def make_interpretation_figure(expert_table: pd.DataFrame) -> None:
    granular = pd.read_csv(ROOT / "outputs/granular_baselines/predictions.csv", dtype={"child_id": str})
    estimates = []
    labels = {
        "granular_binary_concern": "Derived recession concern",
        "recession_significant": "Significant recession",
        "breathing_pattern_significant": "Significant breathing pattern",
    }
    for endpoint, label in labels.items():
        group = granular[(granular.endpoint == endpoint) & (granular.features == "fusion")]
        point, low, high = bootstrap_repeated_auc(group, "target", "probability")
        estimates.append({"endpoint": label, "auc": point, "low": low, "high": high})
    estimates = pd.DataFrame(estimates)

    temporal = pd.read_csv(ROOT / "outputs/temporal_adapter/predictions.csv", dtype={"child_id": str})
    temporal = temporal[temporal.condition == "temporal_rr_guided"].copy()
    subgroups = subgroup_auc_intervals(temporal)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), gridspec_kw={"width_ratios": [0.9, 1.0, 1.3]})
    derived = expert_table[expert_table.endpoint == "Derived expert recession concern"].iloc[0]
    matrix = np.array([[derived.tn, derived.fp], [derived.fn, derived.tp]])
    cmap = LinearSegmentedColormap.from_list("breath", ["#F4F7F8", "#8BC1D5", BLUE])
    ax = axes[0]
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", fontsize=17, weight="bold", color="white" if matrix[i, j] > 15 else INK)
    ax.set_xticks([0, 1], ["No concern", "Concern"])
    ax.set_yticks([0, 1], ["WoB absent", "WoB present"])
    ax.set_xlabel("Derived expert recession endpoint")
    ax.set_title("a  Related outcomes, weak concordance")
    ax.text(0.5, -0.28, f"Balanced accuracy {derived.balanced_accuracy:.3f}; MCC {derived.mcc_phi:.3f}\nDifferent constructs—not a human ceiling", transform=ax.transAxes, ha="center", fontsize=8, color=GREY)
    ax.tick_params(length=0)

    ax = axes[1]
    display = estimates.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(display))
    for i, row in display.iterrows():
        ax.plot([row.low, row.high], [i, i], color=BLUE if row.auc > 0.7 else GREY, lw=1.6)
        ax.scatter(row.auc, i, s=44, color=BLUE if row.auc > 0.7 else GREY, zorder=3)
        ax.text(min(0.99, row.high + 0.02), i, f"{row.auc:.3f}", va="center", fontsize=7.5)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_yticks(y, display.endpoint)
    ax.set(xlim=(0.35, 1.02), xlabel="Nested-CV ROC AUC (95% CI)", title="b  Learnability of expert signs")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#D9E0E3", lw=0.7)

    ax = axes[2]
    order = [
        "0-1 months", "2-11 months", "12-59 months", "Female", "Male",
        "Referral hospital", "Subdistrict hospital", "Community clinics", "RR <40", "RR 40-59", "RR >=60",
    ]
    display = subgroups.set_index("level").loc[order].reset_index().iloc[::-1].reset_index(drop=True)
    y = np.arange(len(display))
    for i, row in display.iterrows():
        colour = RED if row.level == "Subdistrict hospital" else BLUE
        ax.plot([row.ci_low, row.ci_high], [i, i], color=colour, lw=1.3)
        ax.scatter(row.auc, i, s=32, color=colour, zorder=3)
        ax.text(0.99, i, f"{row.auc:.2f} ({int(row.positives)}/{int(row.n)})", ha="right", va="center", fontsize=6.8)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_yticks(y, display.level)
    ax.set(xlim=(0.25, 1.0), xlabel="Mean repeated-CV ROC AUC (95% CI)", title="c  Subgroup stress tests")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#D9E0E3", lw=0.7)
    ax.text(0.99, -0.15, "labels show positives / total", transform=ax.transAxes, ha="right", fontsize=7, color=GREY)
    fig.tight_layout(w_pad=2.1)
    save(fig, "figure4_interpretation")


def make_cohort_table() -> None:
    cohort = pd.read_csv(DERIVED / "cohort_manifest.csv")
    rows = []
    for label, group in (("All children", cohort), ("Observed WoB absent", cohort[cohort.wob_binary == 0]), ("Observed WoB present", cohort[cohort.wob_binary == 1])):
        rows.append(
            {
                "group": label,
                "n": len(group),
                "age_median": float(group.age.median()),
                "age_q1": float(group.age.quantile(0.25)),
                "age_q3": float(group.age.quantile(0.75)),
                "male_n": int((group.sex == 1).sum()),
                "male_pct": 100 * float((group.sex == 1).mean()),
                "rr_median": float(group.respiratory_rate.median()),
                "rr_q1": float(group.respiratory_rate.quantile(0.25)),
                "rr_q3": float(group.respiratory_rate.quantile(0.75)),
                "facility_1_n": int((group.facility_code == 1).sum()),
                "facility_2_n": int((group.facility_code == 2).sum()),
                "facility_3_n": int((group.facility_code == 3).sum()),
            }
        )
    pd.DataFrame(rows).to_csv(TABLES / "cohort_summary.csv", index=False)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    set_style()
    make_cohort_table()
    expert_table = expert_vs_wob_table()
    make_pipeline_figure()
    make_rr_figure()
    make_wob_figure()
    make_interpretation_figure(expert_table)
    manifest = {
        "privacy": "Figure 1 contains face-excluded study crops when supplied. Figures 2 through 4 summarise model results.",
        "figures": sorted(path.name for path in FIGURES.glob("figure*.pdf")),
        "tables": sorted(path.name for path in TABLES.glob("*.csv")),
        "bootstrap_replicates": BOOTSTRAPS,
        "seed": SEED,
    }
    (PAPER / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
