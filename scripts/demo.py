"""Exercise the video-to-motion pipeline with a reproducible synthetic recording."""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from extract_optical_flow_features import extract_one


def run_demo():
    fps, seconds, target = 25, 32, 30.0
    rng = np.random.default_rng(20260829)
    patch = rng.integers(35, 221, (48, 84, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        path = folder / "motion.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 112))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not open the Motion JPEG video writer")
        try:
            for index in range(fps * seconds):
                offset = round(3 * np.sin(2*np.pi * target/60 * index/fps))
                frame = np.full((112, 160, 3), 48, dtype=np.uint8)
                frame[32+offset:80+offset, 38:122] = patch
                writer.write(frame)
        finally:
            writer.release()
        _, _, feature_path = extract_one(("synthetic", str(path), str(folder/"features"), 160, 2))
        features = json.loads(Path(feature_path).read_text())
        measured = features["chest_vertical_peak_bpm"]
        if features["decoded_frames"] != seconds*fps or not np.isclose(measured, target, atol=2):
            raise RuntimeError(f"Expected 800 frames and a spectral peak near {target}, got {features['decoded_frames']} and {measured}")
        return {"input": "synthetic periodic motion", "decoded_frames": features["decoded_frames"],
                "input_cycles_per_minute": target, "observed_cycles_per_minute": measured}


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
