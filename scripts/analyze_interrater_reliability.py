#!/usr/bin/env python3
"""Reconstruct paired clinical ratings and produce reliability artifacts.

Detailed cells contain annotator 1's leading score and, only when different,
an embedded value such as ``Iona 0``. Per owner clarification, absence of an
Iona value means agreement. Raw cells and inference status remain auditable.
Scores from unrelated, withdrawn label streams are not used.
"""

import csv
import io
import json
import os
import re
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.metrics import cohen_kappa_score, confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
LOOSE_WORKBOOK = Path(os.environ.get("BREATHING_ANNOTATIONS", ROOT / "private" / "annotations.xlsx"))
TABLE = ROOT / "outputs" / "paper" / "tables" / "interrater_reliability.csv"
SUMMARY = ROOT / "outputs" / "paper" / "interrater_reliability.json"
WORKBOOK = ROOT / "outputs" / "paper" / "interrater_reliability_workbook.xlsx"
BOOTSTRAP_REPLICATES = 10_000
SEED = 260829

FIELDS = {
    "recession": ("B", "ordinal"),
    "tracheal_tug": ("C", "nominal"),
    "head_bob": ("D", "nominal"),
    "nasal_flaring": ("E", "nominal"),
    "respiratory_rate": ("F", "continuous"),
    "colour": ("G", "nominal"),
    "breathing_pattern": ("H", "ordinal"),
    "consciousness": ("I", "nominal"),
}


def source_bytes() -> bytes:
    if not LOOSE_WORKBOOK.is_file():
        raise FileNotFoundError("Set BREATHING_ANNOTATIONS to an authorised local expert-annotation workbook; see docs/DATA.md")
    return LOOSE_WORKBOOK.read_bytes()


def worksheet_rows(workbook: bytes, sheet_name: str):
    """Read cached XLSX values without modifying formulas or source files."""
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with ZipFile(io.BytesIO(workbook)) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [
                "".join(node.text or "" for node in item.iter(f"{{{main_ns}}}t"))
                for item in root
            ]
        book = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        target = next(
            targets[sheet.attrib[f"{{{rel_ns}}}id"]]
            for sheet in book.find(f"{{{main_ns}}}sheets")
            if sheet.attrib["name"] == sheet_name
        )
        member = target if target.startswith("xl/") else "xl/" + target.lstrip("/")
        sheet = ET.fromstring(archive.read(member))
        rows = {}
        for cell in sheet.iter(f"{{{main_ns}}}c"):
            reference = cell.attrib["r"]
            column = re.match(r"[A-Z]+", reference).group()
            row_number = int(re.search(r"\d+", reference).group())
            value_node = cell.find(f"{{{main_ns}}}v")
            value = "" if value_node is None else (value_node.text or "")
            if cell.attrib.get("t") == "s" and value:
                value = shared[int(value)]
            rows.setdefault(row_number, {})[column] = value
        return rows


def numeric_prefix(raw: str):
    match = re.match(r"\s*(-?\d+(?:\.\d+)?)", str(raw or ""))
    return float(match.group(1)) if match else None


def iona_value(raw: str):
    match = re.search(r"iona\s*[-:=,]?\s*(-?\d+(?:\.\d+)?)", str(raw or ""), re.I)
    return float(match.group(1)) if match else None


def clean_number(value):
    if value is None:
        return None
    return int(value) if float(value).is_integer() else float(value)


def bootstrap_kappa(first, second, weights):
    rng = np.random.default_rng(SEED)
    values = []
    first = np.asarray(first)
    second = np.asarray(second)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(BOOTSTRAP_REPLICATES):
            index = rng.integers(0, len(first), len(first))
            value = cohen_kappa_score(first[index], second[index], weights=weights)
            if np.isfinite(value):
                values.append(float(value))
    if not values:
        return None, None, 0
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper), len(values)


def kappa_result(endpoint, first, second, scale, source_pair):
    weights = "linear" if scale == "ordinal" else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        kappa = cohen_kappa_score(first, second, weights=weights)
    lower, upper, valid = bootstrap_kappa(first, second, weights)
    return {
        "endpoint": endpoint,
        "source_pair": source_pair,
        "scale": scale,
        "n_paired": len(first),
        "annotator_1_distribution": json.dumps(dict(sorted(Counter(first).items()))),
        "annotator_2_distribution": json.dumps(dict(sorted(Counter(second).items()))),
        "n_agree": int(np.sum(np.asarray(first) == np.asarray(second))),
        "percent_agreement": 100 * float(np.mean(np.asarray(first) == np.asarray(second))),
        "kappa_type": "linear-weighted Cohen kappa" if weights else "unweighted Cohen kappa",
        "cohen_kappa": None if not np.isfinite(kappa) else float(kappa),
        "kappa_bootstrap_95_ci_lower": lower,
        "kappa_bootstrap_95_ci_upper": upper,
        "valid_bootstrap_replicates": valid,
        "note": "Kappa not estimable when both raters use only one category." if not np.isfinite(kappa) else "",
    }


def style_sheet(sheet, freeze="A2"):
    sheet.freeze_panes = freeze
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for column in range(1, sheet.max_column + 1):
        values = [str(sheet.cell(row, column).value or "") for row in range(1, min(sheet.max_row, 200) + 1)]
        width = min(max(max(map(len, values), default=0) + 2, 11), 45)
        sheet.column_dimensions[get_column_letter(column)].width = width


def append_dicts(sheet, rows):
    if not rows:
        return
    headers = list(rows[0])
    sheet.append(headers)
    for row in rows:
        sheet.append([row.get(header) for header in headers])


def main() -> None:
    data = source_bytes()
    scoring = worksheet_rows(data, "scoring paed")
    comparison = worksheet_rows(data, "comparison of prior and paed")
    comparison_by_id = {
        row.get("A", ""): row
        for number, row in comparison.items()
        if number >= 3 and row.get("A", "").startswith("100-")
    }

    paired_rows = []
    for row_number, row in scoring.items():
        raw_id = row.get("A", "")
        if row_number < 3 or not raw_id.startswith("100-"):
            continue
        comp = comparison_by_id.get(raw_id, {})
        excluded = comp.get("F", "").strip() == "EXCLUDED"
        child_match = re.search(r"ID-?\s*(\d+)", raw_id, re.I)
        child_id = int(child_match.group(1)) if child_match else None
        for endpoint, (column, scale) in FIELDS.items():
            raw = row.get(column, "")
            first = numeric_prefix(raw)
            explicit_iona = iona_value(raw)
            second = explicit_iona if explicit_iona is not None else first
            paired_rows.append({
                "video_id": raw_id,
                "child_id": child_id,
                "excluded": int(excluded),
                "included_in_analysis": int(first is not None and second is not None),
                "endpoint": endpoint,
                "scale": scale,
                "annotator_1_score": clean_number(first),
                "iona_score": clean_number(second),
                "iona_score_source": "explicit discrepancy" if explicit_iona is not None else ("inferred agreement" if first is not None else "missing"),
                "agree": None if first is None or second is None else int(first == second),
                "raw_cell": raw,
            })

    results = []
    contingency_rows = []
    for endpoint, (_, scale) in FIELDS.items():
        endpoint_rows = [
            row for row in paired_rows
            if row["endpoint"] == endpoint and row["included_in_analysis"] == 1
        ]
        first = [row["annotator_1_score"] for row in endpoint_rows]
        second = [row["iona_score"] for row in endpoint_rows]
        if scale == "continuous":
            differences = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
            results.append({
                "endpoint": endpoint,
                "source_pair": "annotator 1 versus Iona",
                "scale": scale,
                "n_paired": len(first),
                "annotator_1_distribution": "",
                "annotator_2_distribution": "",
                "n_agree": int(np.sum(differences == 0)),
                "percent_agreement": 100 * float(np.mean(differences == 0)),
                "kappa_type": "not applicable to continuous RR",
                "cohen_kappa": None,
                "kappa_bootstrap_95_ci_lower": None,
                "kappa_bootstrap_95_ci_upper": None,
                "valid_bootstrap_replicates": None,
                "note": f"Mean absolute paired difference: {np.mean(np.abs(differences)):.3f} breaths/min.",
            })
            continue
        results.append(kappa_result(endpoint, first, second, scale, "annotator 1 versus Iona"))
        categories = sorted(set(first) | set(second))
        matrix = confusion_matrix(first, second, labels=categories)
        for i, first_category in enumerate(categories):
            for j, second_category in enumerate(categories):
                contingency_rows.append({
                    "endpoint": endpoint,
                    "annotator_1_category": first_category,
                    "iona_category": second_category,
                    "count": int(matrix[i, j]),
                })

    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    payload = {
        "coding_assumption": "An Iona value is written only for discrepancies; otherwise Iona equals annotator 1.",
        "source_rows_marked_excluded_for_withdrawn_stream": 2,
        "included_videos": 50,
        "explicit_sign_discrepancies": sum(row["iona_score_source"] == "explicit discrepancy" and row["included_in_analysis"] for row in paired_rows),
        "results": results,
    }
    with SUMMARY.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    book = Workbook()
    readme = book.active
    readme.title = "README"
    readme_rows = [
        ("Purpose", "Auditable inter-rater reliability analysis of annotator 1 versus Iona for all 50 reviewed videos."),
        ("Reconstruction rule", "Annotator 1 is the leading number in each detailed cell. When present, the number following 'Iona' is Iona's differing score. If absent, Iona's score is inferred to equal annotator 1, per data-owner clarification."),
        ("Source exclusion flag", "Two rows were marked EXCLUDED in relation to a withdrawn label stream. They contain complete granular scores and are included here. The original flag remains visible for audit."),
        ("Kappa", "Unweighted Cohen kappa is used for nominal fields; linear-weighted Cohen kappa for ordinal recession and breathing-pattern scores."),
        ("Confidence intervals", "Percentile 95% intervals from 10,000 video-level bootstrap resamples; fixed seed 260829."),
        ("RR", "Kappa is inappropriate for continuous RR. Exact agreement and mean absolute paired difference are reported."),
        ("Paired-score provenance", "The paired-ratings sheet distinguishes an explicitly recorded second score from agreement inferred under the discrepancy-only recording convention."),
    ]
    readme.append(["Item", "Description"])
    for item in readme_rows:
        readme.append(item)
    style_sheet(readme)
    readme.column_dimensions["A"].width = 24
    readme.column_dimensions["B"].width = 115
    for row in readme.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    summary_sheet = book.create_sheet("Kappa summary")
    append_dicts(summary_sheet, results)
    style_sheet(summary_sheet)
    paired_sheet = book.create_sheet("Paired ratings")
    append_dicts(paired_sheet, paired_rows)
    style_sheet(paired_sheet)
    disagreement_sheet = book.create_sheet("Disagreements")
    append_dicts(disagreement_sheet, [row for row in paired_rows if row["included_in_analysis"] and row["agree"] == 0])
    style_sheet(disagreement_sheet)
    contingency_sheet = book.create_sheet("Contingency tables")
    append_dicts(contingency_sheet, contingency_rows)
    style_sheet(contingency_sheet)
    source_sheet = book.create_sheet("Original scoring sheet")
    original_book = load_workbook(io.BytesIO(data), data_only=False, read_only=True)
    for row in original_book["scoring paed"].iter_rows(values_only=True):
        source_sheet.append(list(row))
    original_book.close()
    style_sheet(source_sheet)
    book.save(WORKBOOK)

    print(json.dumps(payload, indent=2))
    print(f"Excel workbook: {WORKBOOK}")


if __name__ == "__main__":
    main()
