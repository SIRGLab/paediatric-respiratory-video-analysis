#!/usr/bin/env python3
"""Run study stages locally; never download or upload participant data."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "demo": ["demo.py"],
    "rr": [
        "build_manifests.py", "validate_dataset.py", "extract_optical_flow_features.py",
        "report_rr.py", "publication_tables.py",
    ],
    "recorded-outcome": [
        "build_manifests.py", "validate_dataset.py", "make_splits.py",
        "extract_optical_flow_features.py", "extract_frozen_video_embeddings.py",
        "train_temporal_adapter.py", "report_temporal.py",
    ],
    "prepare": [
        "build_manifests.py", "validate_dataset.py", "make_splits.py",
    ],
    "primary": [
        "extract_optical_flow_features.py", "run_optical_flow_baselines.py",
        "tune_optical_flow_thresholds.py", "extract_frozen_video_embeddings.py",
        "run_frozen_encoder_baselines.py", "train_multitask_adapter.py",
        "train_temporal_adapter.py",
        "analyze_and_report.py", "analyze_imci_rr.py", "publication_tables.py",
    ],
    "age-sensitivity": ["run_age_sensitivity.py", "report_age_paired.py"],
    "age-comparators": ["report_age_comparators.py"],
    "revised": ["revised/reproduce.py"],
    "revised-refit": ["revised/reproduce.py"],
    "revised-figures": ["revised/build_figures.py"],
    "agreement": ["build_manifests.py", "recession_agreement.py"],
    "extended": [
        "build_manifests.py",
        "extract_anatomical_motion_features.py", "run_torso_zone_ablations.py",
        "extract_videomae_embeddings.py", "run_videomae_baselines.py",
        "train_sign_guided_mil.py", "build_event_evidence_outputs.py", "analyze_extended_video_models.py",
        "extract_dense_r3d18_embeddings.py", "run_dense_whole_video_mil.py",
        "analyze_dense_whole_video.py", "run_context_fusion.py", "analyze_context_fusion.py",
    ],
    "subgroups": ["build_lancet_paper_assets.py"],
    "figures": ["build_figure1_clinical_frames.py", "build_lancet_paper_assets.py"],
    "cases": ["match_case_panels.py", "build_case_interpretability_figures.py"],
}


STAGES["figures-public"] = STAGES["figures"]

# All extended comparisons except the sign-guided model use the public cohort.
STAGES["extended-public"] = [
    script for script in STAGES["extended"]
    if script not in ("build_manifests.py", "train_sign_guided_mil.py", "build_event_evidence_outputs.py")
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reference-archive", type=Path, help="Manuscript ZIP containing the original figure PDFs")
    parser.add_argument("--paper-docx", "--manuscript", type=Path, help="Use Figure 1 embedded in a local DOCX or ODT manuscript")
    parser.add_argument("--save-checkpoints", action="store_true", help="Save the fitted primary RR and temporal fold models locally")
    parser.add_argument("--font-dir", type=Path, help="Local Calibri directory for revised manuscript figures")
    args = parser.parse_args()
    if args.font_dir and args.stage != "revised-figures":
        parser.error("--font-dir applies to revised-figures")
    if args.save_checkpoints and args.stage not in ("rr", "primary", "recorded-outcome"):
        parser.error("--save-checkpoints is available for rr, primary, and recorded-outcome")
    if args.paper_docx and (args.stage not in ("figures", "figures-public") or args.reference_archive):
        parser.error("--paper-docx is for the figures stage and selects the manuscript source")
    saved_cases = ROOT / "private/figure_cases.json"
    if args.stage == "cases" and not (args.reference_archive or args.dry_run or saved_cases.is_file()):
        parser.error("Restore private/figure_cases.json or supply --reference-archive to recover the four selections")
    for script in STAGES[args.stage]:
        if script == "match_case_panels.py" and not args.reference_archive and saved_cases.is_file():
            continue
        if args.paper_docx and script == "build_figure1_clinical_frames.py":
            continue
        path = ROOT / "scripts" / script
        if not path.is_file():
            raise FileNotFoundError(path)
        extra = []
        if args.stage in ("rr", "recorded-outcome", "prepare") and script in ("build_manifests.py", "validate_dataset.py"):
            extra = ["--cohort-only"]
        if args.stage == "revised-figures":
            extra = ["--study", str(ROOT), "--out", str(ROOT / "outputs/revised/figures")]
            if args.font_dir:
                extra += ["--font-dir", str(args.font_dir.resolve())]
        if args.stage == "revised-refit":
            extra = ["--prepared"]
        if args.stage in ("revised","revised-refit") and args.dry_run:
            subprocess.run([sys.executable, str(path), *extra, "--dry-run"], cwd=ROOT, check=True)
            continue
        if args.stage == "subgroups":
            extra = ["--subgroups-only"]
        if args.stage == "extended-public" and script == "analyze_extended_video_models.py":
            extra = ["--public-only"]
        if args.paper_docx and script == "build_lancet_paper_assets.py":
            extra = ["--paper-docx", str(args.paper_docx.resolve())]
        if args.stage == "figures-public" and script == "build_lancet_paper_assets.py":
            extra.append("--use-published-sign-auc")
        if args.reference_archive and script == "match_case_panels.py":
            extra = [str(args.reference_archive.resolve())]
        if args.reference_archive and script == "build_figure1_clinical_frames.py":
            extra = ["--reference-archive", str(args.reference_archive.resolve())]
        if args.save_checkpoints and script in ("report_rr.py", "run_optical_flow_baselines.py", "train_temporal_adapter.py"):
            extra.append("--save-checkpoints")
        print("Running python scripts/" + script, *extra, flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, str(path), *extra], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
