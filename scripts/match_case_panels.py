"""Recover the four figure selections by comparing the archived torso panels locally."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd

from build_case_interpretability_figures import ROOT, fitted_image, read_frame, torso_crop
from extract_anatomical_motion_features import torso_mask

# Window starts in the supplied PDF, in the order the four panels appear.
CASES = [("A", "True positive", 15.9), ("B", "False negative", 47.6),
         ("C", "False positive", 53.0), ("D", "True negative", 10.6)]


def references(archive_path):
    result = []
    with tempfile.TemporaryDirectory() as directory, ZipFile(archive_path) as archive:
        folder = Path(directory)
        for stem in ["figure5_case_interpretability", "figure_s1_case_interpretability"]:
            pdf = folder / (stem+".pdf")
            pdf.write_bytes(archive.read("figures/"+pdf.name))
            subprocess.run(["pdfimages", "-png", str(pdf), str(folder/stem)], check=True)
            for i in [0, 3]:
                result.append(cv2.imread(str(folder/(stem+f"-{i:03d}.png"))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    refs = references(parser.parse_args().archive)
    cohort = pd.read_csv(ROOT/"data/derived/cohort_manifest.csv", dtype={"child_id":str}).set_index("child_id")
    expert = pd.read_csv(ROOT/"data/derived/granular_annotations.csv", dtype={"child_id":str})
    features = pd.read_csv(ROOT/"data/derived/optical_flow_features.csv", dtype={"child_id":str}).set_index("child_id")
    matches = [[] for _ in refs]
    for child in expert.child_id:
        capture = cv2.VideoCapture(str(ROOT/cohort.loc[child,"video_path"]))
        try:
            frames, fps = features.loc[child, ["expected_frames","source_fps"]]
            span = 61/fps
            starts = np.linspace(0, (frames-61)/fps, 12)
            for i, (_, _, reported_start) in enumerate(CASES):
                start = min(starts, key=lambda t:abs(t-reported_start))
                if abs(start-reported_start) > 0.055:
                    continue
                frame = read_frame(capture, start+span/2)
                height = round(480*frame.shape[0]/frame.shape[1])
                resized = cv2.resize(frame, (480,height), interpolation=cv2.INTER_AREA)
                _, box = torso_mask(resized)
                base, _ = fitted_image(resized[torso_crop(480,height,box)], (360,360))
                ref = refs[i]
                candidate = cv2.resize(base, (ref.shape[1],ref.shape[0]), interpolation=cv2.INTER_AREA)
                diff = np.abs(candidate.astype(float)-ref)
                matches[i].append((float(diff.mean()),child))
        finally:
            capture.release()
    selected, diagnostics = [], []
    for (label, result, _), scores in zip(CASES, matches):
        (closest, child), (next_best, _) = sorted(scores)[:2]
        diagnostics.append(dict(case=label, mean_pixel_difference=closest, next_best=next_best))
        if closest > 8 or next_best-closest < 4:
            raise ValueError(f"Ambiguous source panel {label}: differences {closest:.2f}, {next_best:.2f}")
        selected.append([label,child,result,""])
    if len({row[1] for row in selected}) != 4:
        raise ValueError("Expected four distinct source videos")
    private = ROOT/"private"
    private.mkdir(exist_ok=True)
    (private/"figure_cases.json").write_text(json.dumps({"main":selected[:2],"supplement":selected[2:]},indent=2))
    (ROOT/"outputs/manuscript").mkdir(parents=True, exist_ok=True)
    (ROOT/"outputs/manuscript/case_panel_match.json").write_text(json.dumps(diagnostics,indent=2))
    print(json.dumps(diagnostics,indent=2))


if __name__ == "__main__":
    main()
