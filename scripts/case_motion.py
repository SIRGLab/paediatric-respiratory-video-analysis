"""Vertical motion traces for the four manuscript case panels."""
import cv2
import numpy as np
from extract_anatomical_motion_features import region_masks, torso_mask


def extract_signals(video_path, stride=2, target_width=192):
    capture = cv2.VideoCapture(str(video_path))
    fps = float(capture.get(cv2.CAP_PROP_FPS)); previous_gray = previous_mask = None
    times, top, bottom, camera, coverage = [], [], [], [], []
    frame_index = -1
    while True:
        ok, frame = capture.read()
        if not ok: break
        frame_index += 1
        if frame_index % stride: continue
        height, width = frame.shape[:2]
        resized = cv2.resize(frame, (target_width, round(height * target_width / width)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY); mask, box = torso_mask(resized)
        top_value = bottom_value = camera_value = 0.0
        if previous_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(previous_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            global_flow = np.median(flow.reshape(-1, 2), axis=0); residual = flow - global_flow
            intersection = ((mask > 0) & (previous_mask > 0)).astype(np.uint8)
            if box is not None and intersection.sum() > 25:
                zones = region_masks(intersection, box)
                if zones["top"].sum() > 10: top_value = float(residual[..., 1][zones["top"]].mean())
                if zones["bottom"].sum() > 10: bottom_value = float(residual[..., 1][zones["bottom"]].mean())
            camera_value = float(np.linalg.norm(global_flow))
        times.append(frame_index / fps); top.append(top_value); bottom.append(bottom_value)
        camera.append(camera_value); coverage.append(float(mask.mean()))
        previous_gray, previous_mask = gray, mask
    capture.release()
    values = {"time": np.asarray(times), "top": np.asarray(top), "bottom": np.asarray(bottom),
              "camera": np.asarray(camera), "coverage": np.asarray(coverage)}
    combined = np.r_[values["top"], values["bottom"]]
    scale = max(float(np.percentile(np.abs(combined), 95)), 1e-3)
    values["top"] = np.clip(values["top"] / scale, -2, 2)
    values["bottom"] = np.clip(values["bottom"] / scale, -2, 2)
    camera_scale = max(float(np.percentile(values["camera"], 95)), 1e-3)
    values["camera"] = np.clip(values["camera"] / camera_scale, 0, 2)
    return values, fps
