# Sensitivity analysis excluding children aged 0–1 months

## Methods

In a post hoc sensitivity analysis, we excluded children aged less than 2 months before fitting and evaluation. We refitted the respiratory-rate (RR) model with each facility held out in turn and refitted both temporal work-of-breathing (WOB) models using ten repeats of five outer folds and four inner folds. Preprocessing, calibration and decision-threshold selection used training data within each outer fold. For comparison, we also restricted the full-cohort models’ held-out predictions to the same eligible children. We calculated 95% percentile confidence intervals from 2000 child-level bootstrap samples, stratified by recorded WOB for classification. Paired comparisons used the same resampled children for both fits.

## Results

Excluding 38 children aged 0–1 months left 294 aged 2–59 months, of whom 57 had recorded WOB and 74 met the age-specific fast-breathing threshold. In the age-restricted refit, RR mean absolute error was 4.37 breaths/min (95% CI 3.78–5.04). Fast-breathing sensitivity was 71.6% (53/74, 95% CI 61.2–81.3) and specificity was 93.2% (205/220, 89.7–96.2). The RR-guided temporal model had ROC AUC 0.666 (0.603–0.726), sensitivity 65.1% and specificity 59.0%. Restricting the audited full-cohort predictions to the same eligible children gave RR mean absolute error 4.38 breaths/min and WOB ROC AUC 0.657. The paired changes with refitting were −0.01 breaths/min (−0.13 to 0.10) and +0.010 AUC (−0.014 to 0.033).

## Comparison with the full-cohort refit

| Outcome | All ages, full-cohort fit (n = 332) | Ages 2–59, full-cohort fit (n = 294) | Ages 2–59, age-restricted fit (n = 294) |
| --- | ---: | ---: | ---: |
| RR mean absolute error, breaths/min | 4.88 (4.22–5.61) | 4.38 (3.78–5.05) | 4.37 (3.78–5.04) |
| Fast-breathing sensitivity | 60/84 (71.4%) | 59/74 (79.7%) | 53/74 (71.6%) |
| Fast-breathing specificity | 232/248 (93.5%) | 204/220 (92.7%) | 205/220 (93.2%) |
| RR-guided WOB ROC AUC | 0.652 (0.594–0.709) | 0.657 (0.594–0.716) | 0.666 (0.603–0.726) |
| RR-guided WOB balanced accuracy | 0.619 (0.575–0.660) | 0.620 (0.575–0.663) | 0.621 (0.572–0.666) |

The full-cohort fits come from the audited v1.2.0 reconstruction. The published full-cohort RR-guided AUC was 0.659. The age-restricted cohort contained 108 children at the referral hospital, 83 at the subdistrict hospital and 103 at community clinics. The nested WOB folds were generated anew on these 294 children. Freezing the video encoder permitted reuse of each eligible child’s original clip embeddings. The intervals describe sampling variation conditional on the held-out predictions. They exclude uncertainty from repeating training on a new cohort.

Nine further WOB comparators were evaluated using their existing full-cohort fits and the same eligible children. The aggregate files include both temporal heads, the RR and fast-breathing endpoints, their denominators, the paired differences and the nine additional comparisons. [Primary sensitivity results](../results/age_sensitivity.csv) · [Cohort counts](../results/age_sensitivity_counts.csv) · [Paired changes](../results/age_sensitivity_paired.csv) · [Additional comparators](../results/age_sensitivity_comparators.csv)

## Independent rerun

A second fit in a fresh output directory reproduced all 5880 temporal prediction records exactly (294 children × 10 repeats × 2 models), including probabilities, thresholds and decisions. All 294 fast-breathing classifications were identical. The largest absolute difference between respiratory-rate predictions was 4.26 × 10⁻¹⁴ breaths/min. To repeat this check, supply the second fit’s output directory to `python tools/verify_campaign.py --age-repeat /path/to/second/outputs/age_sensitivity`.
