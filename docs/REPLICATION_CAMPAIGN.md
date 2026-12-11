# Replication campaign and age sensitivity analysis

## Campaign design, 11 December 2026

The reference is the 332-child refit in v1.2.0. The historical split writer iterated a Python set of outer-training child IDs when writing inner-fold records. Membership is recoverable, but the training order used by the paper's fits is unconfirmed. This campaign tests three alternatives to the recovered order with the same participants, features, model seeds, fold membership, calibration and thresholds.

| Run | Within-fold row order |
| --- | --- |
| Reference | Recovered permutation used by v1.2.0 |
| Manifest | Stata cohort order |
| Hash zero | Original set iteration with Python hash seed 0 |
| Hash study | Original set iteration with Python hash seed 20260829, the study's modelling seed |

Each run fits both temporal conditions over ten repeats, five outer folds and four inner folds. We rank numerical agreement by the equally weighted mean absolute difference from the ten printed Table 3 point estimates for these two models (sensitivity, specificity, balanced accuracy, ROC AUC and PR AUC). Brier score, auxiliary RR error and confidence-based selection are additional checks. All variants are reported. Proximity is a diagnostic for reconstruction and does not establish the historical configuration.

For the frozen VideoMAE discrepancy, we also compare the pinned encoder's default scaled dot-product attention with its explicit eager attention implementation using all 332 videos, the same weights, clips, half-precision GPU inference, feature pooling and prediction heads.

## Age restriction

The new sensitivity analysis excludes ages below two months before training, validation, threshold selection and evaluation. RR uses leave-one-facility-out regression. The two WOB temporal conditions use newly generated repeated nested folds in the eligible cohort. We also evaluate the original full-cohort models' held-out predictions on the identical eligible children, to distinguish a change in the evaluation population from retraining. The full-cohort comparator is the audited v1.2.0 refit. This is a post hoc analysis.
