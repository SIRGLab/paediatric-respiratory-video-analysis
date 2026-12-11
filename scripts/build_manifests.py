#!/usr/bin/env python3
"""Build auditable cohort and granular manifests without modifying source data."""

import argparse
import csv
import io
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "respiratory_distress"
OUT = ROOT / "data" / "derived"
XLSX = Path(os.environ.get("BREATHING_ANNOTATIONS", ROOT / "private" / "annotations.xlsx"))
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def annotation_workbook(path):
    """Read the compiled study workbook from its original attachment when supplied."""
    if path.suffix.lower() != ".zip":
        return path
    with ZipFile(path) as archive:
        name = "Compiled compared video labels prior JD and Kian.xlsx"
        candidates = [item for item in archive.infolist() if Path(item.filename).name == name]
        if len(candidates) != 1:
            raise ValueError("Expected exactly one compiled study workbook in the annotation archive")
        return io.BytesIO(archive.read(candidates[0]))


def excel_sheet(path, sheet_name: str):
    """Return an Excel worksheet as {row_number: {column_letter: cached value}}."""
    with ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in item.iter(f"{{{NS}}}t")) for item in root]

        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        sheet_target = None
        for sheet in workbook.find(f"{{{NS}}}sheets"):
            if sheet.attrib["name"] == sheet_name:
                sheet_target = targets[sheet.attrib[f"{{{REL_NS}}}id"]]
                break
        if sheet_target is None:
            raise ValueError(f"Missing sheet: {sheet_name}")
        sheet_target = sheet_target.lstrip("/")
        member = sheet_target if sheet_target.startswith("xl/") else "xl/" + sheet_target
        worksheet = ET.fromstring(archive.read(member))
        rows = {}
        for cell in worksheet.iter(f"{{{NS}}}c"):
            reference = cell.attrib["r"]
            column = re.match(r"[A-Z]+", reference).group()
            row_number = int(re.search(r"\d+", reference).group())
            value_node = cell.find(f"{{{NS}}}v")
            value = "" if value_node is None else (value_node.text or "")
            if cell.attrib.get("t") == "s" and value:
                value = shared[int(value)]
            elif cell.attrib.get("t") == "inlineStr":
                value = "".join(t.text or "" for t in cell.iter(f"{{{NS}}}t"))
            rows.setdefault(row_number, {})[column] = value
        return rows


def probe_video(path: Path):
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate:format=duration",
        "-of", "json", str(path),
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


def leading_score(value):
    match = re.match(r"\s*([0-3])", str(value or ""))
    return int(match.group(1)) if match else ""


def normalize_annotation_id(raw_id):
    cleaned = raw_id.replace("//", "/").strip()
    if "/" in cleaned:
        video, child = cleaned.split("/", 1)
    else:
        match = re.match(r"(.+?)(ID-?\s*\d+)$", cleaned)
        if not match:
            return cleaned, ""
        video, child = match.groups()
    child_number = re.search(r"\d+", child)
    return video.strip(), int(child_number.group()) if child_number else ""


def main(cohort_only=False):
    if not cohort_only and not XLSX.is_file():
        raise FileNotFoundError("Set BREATHING_ANNOTATIONS to an authorised local expert-annotation workbook; see docs/DATA.md")
    OUT.mkdir(parents=True, exist_ok=True)
    stata_files = list(RAW.rglob("*.dta"))
    if len(stata_files) != 1:
        raise ValueError(f"Expected one Stata file under {RAW}, found {len(stata_files)}")
    stata_path = stata_files[0]
    cohort = pd.read_stata(stata_path, convert_categoricals=False)
    paths = list(RAW.rglob("*.mp4"))
    videos = {path.stem: path for path in paths}
    if len(paths) != len(videos) or len(paths) != len(cohort):
        raise ValueError(f"Found {len(paths)} videos for {len(cohort)} cohort rows. Use the complete Mendeley version 2 deposit (see docs/DATA.md).")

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
    with (OUT / "cohort_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cohort_fields)
        writer.writeheader()
        writer.writerows(records)

    if cohort_only:
        print(f"Prepared cohort manifest for {len(records)} children")
        return

    annotation_source = annotation_workbook(XLSX)
    scoring = excel_sheet(annotation_source, "scoring paed")
    comparison = excel_sheet(annotation_source, "comparison of prior and paed")
    comparison_by_id = {row.get("A", ""): row for number, row in comparison.items() if number >= 3 and row.get("A", "").startswith("100-")}
    granular = []
    for number, row in scoring.items():
        raw_id = row.get("A", "")
        if number < 3 or not raw_id.startswith("100-"):
            continue
        video_stem, child_id = normalize_annotation_id(raw_id)
        comp = comparison_by_id.get(raw_id, {})
        excluded = comp.get("F", "").strip() == "EXCLUDED"
        # A known annotation/video-stem discrepancy requires linkage by child ID.
        cohort_match = next((item for item in records if int(item["child_id"]) == int(child_id)), None)
        linked_stem = str(cohort_match["filename"]) if cohort_match else video_stem
        item = {
            "annotation_id_raw": raw_id,
            "annotation_video_stem": video_stem,
            "linked_video_stem": linked_stem,
            "child_id": child_id,
            "excluded": int(excluded),
            "exclusion_note": comp.get("F", ""),
            "prior_binary_raw": comp.get("G", ""),
            "granular_derived_binary_raw": comp.get("I", ""),
            "recession_raw": row.get("B", ""),
            "tracheal_tug_raw": row.get("C", ""),
            "head_bob_raw": row.get("D", ""),
            "nasal_flaring_raw": row.get("E", ""),
            "expert_rr_raw": row.get("F", ""),
            "colour_raw": row.get("G", ""),
            "breathing_pattern_raw": row.get("H", ""),
            "consciousness_raw": row.get("I", ""),
            "comment_raw": row.get("J", ""),
        }
        for name in ("recession", "tracheal_tug", "head_bob", "nasal_flaring", "colour", "breathing_pattern", "consciousness"):
            item[f"{name}_score"] = leading_score(item[f"{name}_raw"])
        # The comparison sheet explicitly collapses granular scores 1/2 to
        # binary no-concern (2) and score 3 to concern (1). Keep this derived
        # operationalization separate from the untouched raw values.
        for name in ("recession", "breathing_pattern"):
            value = item[f"{name}_score"]
            item[f"{name}_significant"] = 1 if value == 3 else (0 if value in (1, 2) else "")
        derived_binary = str(item["granular_derived_binary_raw"]).strip()
        item["granular_binary_concern"] = 1 if derived_binary == "1" else (0 if derived_binary == "2" else "")
        # The source EXCLUDED flag referred to a withdrawn comparison stream,
        # not to video quality or completeness of the granular annotations.
        # Preserve the flag for audit, but include all granularly scored rows.
        item["usable"] = 1
        granular.append(item)

    granular_fields = list(granular[0])
    with (OUT / "granular_annotations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=granular_fields)
        writer.writeheader()
        writer.writerows(granular)

    summary = {
        "cohort_rows": len(records),
        "unique_children": len({item["child_id"] for item in records}),
        "wob_counts": dict(sorted(Counter(item["wob_binary"] for item in records).items())),
        "facility_counts": dict(sorted(Counter(int(item["facility_code"]) for item in records).items())),
        "rr": {
            "min": min(item["respiratory_rate"] for item in records),
            "median": median(item["respiratory_rate"] for item in records),
            "max": max(item["respiratory_rate"] for item in records),
        },
        "granular_rows": len(granular),
        "granular_excluded": sum(item["excluded"] for item in granular),
        "granular_usable": sum(item["usable"] for item in granular),
    }
    with (OUT / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-only", action="store_true", help="Prepare the public cohort without the expert workbook")
    main(parser.parse_args().cohort_only)
