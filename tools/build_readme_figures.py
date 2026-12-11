#!/usr/bin/env python3
"""Render documentation graphics using aggregate results only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "docs" / "images"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "breathing-v0.1.0"})
BLUE, TEAL, RED, INK = "#176B9B", "#187E74", "#AF493F", "#233847"


def workflow():
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set(xlim=(0, 12), ylim=(0, 5.4))
    ax.axis("off")
    fig.patch.set_facecolor("#F7FAFC")
    ax.text(0.2, 5.05, "One recording, two distinct tasks", size=19, weight="bold", color=INK)
    ax.text(0.2, 4.6, "Respiratory-rate measurement and assessment of the recorded difficult-breathing outcome", color=INK, size=11)

    def box(x, y, width, height, title, subtitle, colour):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.10,rounding_size=0.10", fc="white", ec=colour, lw=1.6))
        ax.text(x + width / 2, y + height * 0.67, title, ha="center", va="center", color=colour, weight="bold", size=12)
        ax.text(x + width / 2, y + height * 0.27, subtitle, ha="center", va="center", color=INK, size=10)

    def arrow(start, end, colour=INK, curved=0):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=colour, lw=1.5, connectionstyle=f"arc3,rad={curved}"))

    box(0.2, 2.10, 2.1, 1.15, "Clinical video", "Processed locally", INK)
    box(3.2, 3.10, 3.0, 1.0, "Breathing movement", "Optical-flow measurements", BLUE)
    box(3.2, 1.10, 3.0, 1.0, "Video features", "Frozen R3D-18 video model", TEAL)
    box(8.3, 3.10, 3.25, 1.0, "Respiratory rate", "Separate random-forest estimator", BLUE)
    box(8.3, 1.10, 3.25, 1.0, "Recorded outcome", "Small temporal fusion model", TEAL)
    arrow((2.4, 2.9), (3.08, 3.55), BLUE)
    arrow((2.4, 2.35), (3.08, 1.65), TEAL)
    arrow((6.3, 3.62), (8.16, 3.62), BLUE)
    arrow((6.3, 1.60), (8.16, 1.60), TEAL)
    arrow((6.3, 3.28), (8.16, 1.88), TEAL)
    ax.text(9.90, 0.65, "Additional RR task during training", ha="center", color=TEAL, size=10)
    ax.text(0.2, 0.10, "Evaluation separates children used for model development from those used for testing.", color=INK, size=11)
    fig.savefig(DESTINATION / "workflow.svg", bbox_inches="tight", metadata={"Date": None, "Creator": "SIRGLab"})
    plt.close(fig)


def performance(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.patch.set_facecolor("white")
    rr, classification = summary["rr"], summary["recorded_outcome"]
    left, right = axes
    left.barh([1, 0], [rr["mae"], rr["mae_reference_ge60"]], color=[BLUE, RED], height=0.38)
    left.errorbar(rr["mae"], 1, xerr=[[rr["mae"] - rr["mae_ci95"][0]], [rr["mae_ci95"][1] - rr["mae"]]], fmt="none", color=INK, capsize=4)
    for y, value in [(1, rr["mae"]), (0, rr["mae_reference_ge60"])]:
        label_x = (rr["mae_ci95"][1] if y == 1 else value) + 0.8
        left.text(label_x, y - 0.025, f"{value:.2f}", va="center", weight="bold", color=INK)
    left.set(yticks=[1, 0], yticklabels=["All children", "Reference RR >=60"], xlim=(0, 19), ylim=(-0.7, 1.7), xlabel="Mean absolute error (breaths/min)")
    left.set_title("RR error increases at high rates", loc="left", weight="bold", pad=16, color=INK)
    value, (lower, upper) = classification["auc"], classification["auc_ci95"]
    right.axvline(0.5, color="#9AA7B0", lw=1.1, ls="--")
    right.errorbar(value, 0, xerr=[[value - lower], [upper - value]], fmt="o", color=TEAL, markersize=9, capsize=5, lw=2)
    right.text(value, 0.22, f"{value:.3f}", ha="center", color=TEAL, weight="bold", size=18)
    right.text(value, -0.23, f"95% CI {lower:.3f} to {upper:.3f}", ha="center", color=INK)
    right.set(xlim=(0.45, 1), ylim=(-0.7, 0.7), yticks=[], xlabel="ROC AUC", xticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1])
    right.set_title("Recorded-outcome discrimination", loc="left", weight="bold", pad=16, color=INK)
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#D4DCE1")
        ax.tick_params(axis="y", length=0)
        ax.tick_params(colors=INK)
    fig.text(0.02, 0.02, "Aggregate manuscript estimates. RR error bar: overall 95% CI. No subgroup CI is plotted. Research use only.", size=9, color=INK)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=3)
    fig.savefig(DESTINATION / "performance.svg", bbox_inches="tight", metadata={"Date": None, "Creator": "SIRGLab"})
    plt.close(fig)


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / "results/manuscript_summary.json").read_text(encoding="utf-8"))
    workflow()
    performance(summary)
    for path in DESTINATION.glob("*.svg"):
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    print("Created two aggregate-only documentation figures.")


if __name__ == "__main__":
    main()
