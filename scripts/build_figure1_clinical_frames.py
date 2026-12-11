#!/usr/bin/env python3
"""Reuse identifier-free, face-excluded study frames in Figure 1.

The source is the already generated publication-candidate Figure 5 PDF. Its
embedded raster panels contain no child identifier, source filename, or face.
This avoids reopening or exporting raw clinical videos for the pipeline figure.
"""

from pathlib import Path
import argparse
import subprocess
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs" / "manuscript" / "figures"


def save_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not write {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-archive", type=Path)
    archive = parser.parse_args().reference_archive
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        source = FIGURES / "figure5_case_interpretability.pdf"
        if archive:
            source = folder / source.name
            with ZipFile(archive) as z:
                source.write_bytes(z.read("figures/" + source.name))
        subprocess.run(["pdfimages", "-png", str(source), str(folder/"panel")], check=True)
        panels = sorted(folder.glob("panel-*.png"))
        if len(panels) < 5:
            raise RuntimeError("Expected the six embedded manuscript case panels in Figure 5")
        images = [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB) for path in panels]
    original = images[0]
    segmented = images[1]
    second_example = images[3]

    save_rgb(FIGURES / "figure1_study_frame_1.png", original)
    save_rgb(FIGURES / "figure1_study_frame_2.png", second_example)
    save_rgb(FIGURES / "figure1_study_frame_reference.png", original)
    save_rgb(FIGURES / "figure1_study_frame_mask.png", segmented)

    zones = original.copy()
    overlay = zones.copy()
    height, width = zones.shape[:2]
    x0, x1 = round(0.18 * width), round(0.82 * width)
    y0, y_mid, y1 = round(0.18 * height), round(0.50 * height), round(0.82 * height)
    overlay[y0:y_mid, x0:x1] = np.array([42, 166, 184], dtype=np.uint8)
    overlay[y_mid:y1, x0:x1] = np.array([232, 117, 36], dtype=np.uint8)
    zones = cv2.addWeighted(zones, 0.68, overlay, 0.32, 0)
    cv2.rectangle(zones, (x0, y0), (x1, y_mid), (42, 166, 184), 3)
    cv2.rectangle(zones, (x0, y_mid), (x1, y1), (232, 117, 36), 3)
    save_rgb(FIGURES / "figure1_study_frame_zones.png", zones)

    print("Reused five face-excluded, identifier-free Figure 1 frame assets.")


if __name__ == "__main__":
    main()
