# Data access and definitions

## Source dataset

The source study is *Video Dataset for Respiratory Rate Counting in Children*, Mendeley Data, [version 2 (DOI 10.17632/72dd3rkttf.2)](https://doi.org/10.17632/72dd3rkttf.2). The manuscript cites version 1. Its bulk download contains 331 MP4 files and a missing-video note for one of the 332 Stata rows. Version 2 supplies all 332 recordings; the other 331 videos and the Stata table match version 2 checksums. Obtain the files directly from the custodian and check the stated licence and conditions. No dataset download is triggered by this code.

After `--stage prepare`, run `python scripts/validate_dataset.py --cohort-only --verify-source` to verify the filenames and SHA-256 hashes of all 332 videos and the Stata file against the version 2 inventory. The verifier checks the files locally and prints the count.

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

The original loader selects the **compiled comparison workbook** when both similarly named XLSX attachments are present. Set `BREATHING_ANNOTATIONS` to the authorized attachment ZIP to select that workbook automatically, or to the compiled XLSX itself. The source file used to validate the 50 pairs has SHA-256 `ee8b9be06b54b64510161a26b7f332f5e386086bc3874409c6d4b301534b14da`.

The expert workbook is a separate required input for the expert-subset analyses. It must retain the original `scoring paed` and `comparison of prior and paed` worksheet formats and cached cell values. This release does not assert that the expert workbook is included in the publicly accessible dataset. Access must be arranged with its custodian. If it is stored elsewhere, set its local path without renaming or editing the original:

```bash
export BREATHING_ANNOTATIONS=/authorised/local/path/annotations.xlsx
```

To run the agreement analysis from the original attachment on Linux, after preparing the public cohort, use the ZIP directly.

```sh
BREATHING_ANNOTATIONS="$HOME/Downloads/Untitled_Message.zip" python scripts/run_pipeline.py --stage agreement
```

In PowerShell, set the workbook location with the following command.

```powershell
$env:BREATHING_ANNOTATIONS = 'C:\authorised\local\path\annotations.xlsx'
```

The `prepare`, `primary`, `rr` and `recorded-outcome` stages use the public cohort. After `primary`, `extended-public` runs the public comparator models. The `extended` and `agreement` stages additionally build the local annotation manifest from the private workbook.

## Outcomes

- **Recorded WOB.** The health-provider field `diff_breath_observed` is coded 1 for present and 2 for absent. The derived binary field is `wob_binary`. The source does not specify the assessment timing or clinical criteria.
- **Reference respiratory rate.** The supplied RR is the video expert panel reference. Fast breathing is defined by RR ≥60 breaths/min below 2 months, ≥50 at 2–11 months and ≥40 at 12–59 months.
- **Auxiliary clinical signs.** The sign-guided comparison uses available whole-video annotations for recession and breathing pattern, including the workbook's derived concern label. Timestamps were unavailable. The separate agreement method compares the derived concern label with recorded WOB.

## Reproduction and privacy

Keep the original child identifiers and row order locally when reproducing stored analyses. Split generation uses those rows and fixed seeds; publishing the seed does not publish the split membership. Split files and predictions contain identifiers and must not be committed. The `.gitignore` file is a safeguard, not a substitute for inspecting staged files.

The release includes code and aggregate tables. The study scripts save held-out predictions and aggregate metrics. The optional `--save-checkpoints` flag retains new fold-specific primary models for local replay. [Checkpoint contents and replay](REPRODUCIBILITY.md#saved-primary-models-and-held-out-predictions)
