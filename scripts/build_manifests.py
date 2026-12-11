"""Prepare the source cohort and video metadata for the clinic study."""

import csv
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "respiratory_distress"
OUT = ROOT / "data/derived"


def probe_video(path: Path):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate:format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    stream = payload["streams"][0]
    numerator, denominator = (float(x) for x in stream["avg_frame_rate"].split("/"))
    return {
        "actual_duration_seconds": float(payload["format"]["duration"]),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": numerator / denominator,
        "codec": stream["codec_name"],
        "file_size_bytes": path.stat().st_size,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stata_files = list(RAW.rglob("*.dta"))
    if len(stata_files) != 1:
        raise ValueError(
            f"Expected one Stata file under {RAW}, found {len(stata_files)}"
        )
    stata_path = stata_files[0]
    cohort = pd.read_stata(stata_path, convert_categoricals=False)
    paths = list(RAW.rglob("*.mp4"))
    videos = {path.stem: path for path in paths}
    if len(paths) != len(videos) or len(paths) != len(cohort):
        raise ValueError(
            f"Found {len(paths)} videos for {len(cohort)} cohort rows. Use the complete Mendeley version 2 deposit (see docs/DATA.md)."
        )

    records = []
    for row in cohort.to_dict("records"):
        stem = str(row["filename"])
        video = videos.get(stem)
        if video is None:
            raise FileNotFoundError(f"No video for {stem}")
        record = dict(row)
        for key, value in list(record.items()):
            if hasattr(value, "item"):
                record[key] = value.item()
        source = int(record["diff_breath_observed"])
        if source not in (1, 2):
            raise ValueError(f"Unexpected difficult-breathing code: {source}")
        record["wob_binary"] = 1 if source == 1 else 0
        record["video_path"] = str(video.relative_to(ROOT))
        record.update(probe_video(video))
        records.append(record)

    cohort_fields = list(records[0])
    with (OUT / "cohort_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=cohort_fields)
        writer.writeheader()
        writer.writerows(records)

    print(f"Prepared cohort manifest for {len(records)} children")


if __name__ == "__main__":
    main()
