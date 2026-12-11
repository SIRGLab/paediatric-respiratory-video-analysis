# Data access and definitions

## Source dataset

The source study is *Video Dataset for Respiratory Rate Counting in Children*, version 1, Mendeley Data, DOI [10.17632/72dd3rkttf.1](https://doi.org/10.17632/72dd3rkttf.1). Obtain the files directly from the custodian and check the stated licence and conditions. No dataset download is triggered by this code.

The repository does not redistribute recordings, frames, individual filenames or identifiers, clinical records, annotations, features, or child-level predictions. Keep these on an appropriately secured local research system. Do not attach them to GitHub issues or pull requests. De-identification alone does not establish permission to republish an image.

## Expected local layout

```text
respiratory_distress/       # authorised local copy of videos and source Stata table
private/annotations.xlsx   # separately authorised expert-annotation workbook
data/derived/              # generated manifests, numerical features, and splits
artifacts/features/        # generated local feature caches
outputs/                   # generated predictions, metrics, and reports
```

All five directories are ignored by Git. Leave the original source files unchanged.

`build_manifests.py` expects one source Stata table under `respiratory_distress/`, video stems matching its `filename` field, and one video per `child_id`. The original cohort includes 332 children aged 0-59 months. Source variables used include `child_id`, `filename`, `age` (months), `sex`, `facility_code`, `respiratory_rate`, `RR_method`, and `diff_breath_observed`; exploratory context models use additional clinical fields. The script retains the source columns and adds video properties and the mapped outcome.

The expert workbook is a separate required input for the expert-subset analyses. It must retain the original `scoring paed` and `comparison of prior and paed` worksheet formats and cached cell values. This release does not assert that the expert workbook is included in the publicly accessible dataset. Access must be arranged with its custodian. If it is stored elsewhere, set its local path without renaming or editing the original:

```bash
export BREATHING_ANNOTATIONS=/authorised/local/path/annotations.xlsx
```

PowerShell equivalent:

```powershell
$env:BREATHING_ANNOTATIONS = 'C:\authorised\local\path\annotations.xlsx'
```

The preparation runner requires this workbook. Researchers with the full-cohort inputs but no expert workbook can use an appropriately constructed cohort manifest for RR and recorded-outcome analyses, but cannot reproduce the expert results. An existing authorised derived manifest can be restored locally; it must preserve the original row order and schema for reproduction of the original splits.

## Outcomes

- **Recorded difficult-breathing outcome:** the full-cohort `diff_breath_observed` field, mapped from 1 to positive and 2 to negative. The code retains the legacy variable name `wob_binary`. Do not interpret this as confirmed pneumonia, severity, or a precisely defined visible sign.
- **Expert recession-concern endpoint:** recession score 3 from either doctor in the expert subset. There are 19 positive and 31 negative videos. Legacy `granular_binary_concern` fields must retain their source mapping; the paired-rater reconstruction provides a separate audit of the expert endpoint.
- **Doctor-specific exploratory endpoints:** recession score 3 and abnormal-breathing-pattern score 3 from doctor 1. These are distinct from the expert recession-concern endpoint.
- **Reference respiratory rate:** the supplied video-expert-panel reference used by the study. Age-specific fast-breathing thresholds are 60 breaths/min below 2 months, 50 at 2-11 months, and 40 at 12-59 months.

Two historical exclusion flags referred to a withdrawn comparison stream, not missing expert scores. The analysis implementation retains those flags for audit and includes all 50 complete expert cases. Paired scores are reconstructed from explicit discrepancies in the workbook; the documented interpretation of a missing second-doctor discrepancy is agreement. This convention must not be applied to unrelated workbooks.

## Reproduction and privacy

Keep the original child identifiers and row order locally when reproducing stored analyses. Split generation uses those rows and fixed seeds; publishing the seed does not publish the split membership. Split files and predictions contain identifiers and must not be committed. The `.gitignore` file is a safeguard, not a substitute for inspecting staged files.

The release includes code and aggregate tables. The study scripts primarily save test predictions and aggregate metrics, not a packaged final clinical model.
