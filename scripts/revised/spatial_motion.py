"""Reconstruct the local optical-flow field used for the published case illustrations."""

import cv2
import numpy as np

from track import motion_image, residual_flow


def motion_crop(study, work, child):
    """Mean residual displacement magnitude, 12–14 s, in the Figure 1 torso crop."""
    with np.load(work / "traces" / (child.name + ".npz")) as traces:
        expected = traces["grid"]
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(
        str(study / child.video_path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
    )
    fields = []
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the recording for the motion map")
        fps = cap.get(cv2.CAP_PROP_FPS)
        stride = max(1, round(fps / 10))
        number = 0
        previous = None
        while number <= round(14 * fps) and cap.grab():
            if number % stride == 0 and number >= np.ceil(12 * fps) - stride:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(
                        "Missing source frame during motion reconstruction"
                    )
                image = motion_image(frame)
                if previous is not None and 12 <= number / fps <= 14:
                    residual, _ = residual_flow(previous, image)
                    # Match both vector components to the exact grid used by the fitted models.
                    grid = cv2.resize(residual, (8, 6), interpolation=cv2.INTER_AREA)
                    np.testing.assert_allclose(
                        grid, expected[number // stride - 1], rtol=1e-5, atol=1e-6
                    )
                    fields.append(np.linalg.norm(residual, axis=2))
                previous = image
            number += 1
        intervals = range(
            int(np.ceil(12 * fps / stride)), int(np.floor(14 * fps / stride)) + 1
        )
        if len(fields) != len(intervals) or not fields:
            raise ValueError("Incomplete 12–14 s motion interval")
    finally:
        cap.release()
    motion = np.mean(fields, axis=0)
    h, w = motion.shape
    return motion[int(0.26 * h) : int(0.75 * h), int(0.18 * w) : int(0.82 * w)]
