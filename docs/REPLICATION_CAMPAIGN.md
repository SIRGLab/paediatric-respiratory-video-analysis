# Replication campaign and age sensitivity analysis

The campaign below compares reconstruction settings with the numerical targets of the earlier draft. The submission uses the audited reference fit. [Submission results](../results/submission_verification.csv)

## Campaign design, 11 December 2026

The reference is the 332-child refit in v1.2.0. The historical split writer iterated a Python set of outer-training child IDs when writing inner-fold records. Membership is recoverable, but the training order used by the paper's fits is unconfirmed. This campaign tests three alternatives to the recovered order with the same participants, features, model seeds, fold membership, calibration and threshold-selection procedures.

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

## Running the campaign

Use the pinned study packages and the dataset layout in the reproduction guide. First run the full-cohort preparation and primary stages. The two frozen VideoMAE reference scripts require the additional VideoMAE environment, pretrained weights and a CUDA GPU. The campaign uses separate output directories for each variant.

```sh
python scripts/run_pipeline.py --stage prepare
python scripts/run_pipeline.py --stage primary
python scripts/extract_videomae_embeddings.py
python scripts/run_videomae_baselines.py
python scripts/run_replication_campaign.py --all --workers 4
python scripts/run_pipeline.py --stage age-sensitivity
python tools/verify_campaign.py --section campaign
python tools/verify_campaign.py --section age
```

The additional age-restricted evaluation of the nine full-cohort comparators uses predictions from the primary and extended stages. The sign-guided model uses the original annotation workbook. Generate all extended models before running this optional comparison.

```sh
python scripts/run_pipeline.py --stage extended
python scripts/report_age_comparators.py --workers 4
python tools/verify_campaign.py --section comparators
```

For a distributed run, run `scripts/run_replication_campaign.py --order ORDER` and `scripts/campaign_optical.py --order ORDER --workers 8` for each of `manifest`, `hash-zero` and `hash-study`. Each hash variant launches Python with the specified hash seed. Eager VideoMAE extraction supports `--phase extract --shards N --shard I` on one GPU per shard, followed by `--phase fit` after all shards have finished. `scripts/report_replication_campaign.py --workers 4` validates held-out membership, computes the estimates and intervals, and generates the comparison, ranking and split-fingerprint CSVs. The age-refit driver also supports `--fit-only` and `--report-only` for work across machines. The age pipeline additionally calculates paired changes on identical children.

## Full-cohort row-order results

| Inner-fold row order | Mean absolute difference across ten estimates | Classifier-only AUC | RR-guided AUC | RR-guided sensitivity | RR-guided specificity | Optical forest AUC | Balanced error, all → most confident 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier draft | — | 0.662 | 0.659 | 0.675 | 0.580 | 0.583 | 0.335 → 0.274 |
| Recovered reference | 0.01644 | 0.662 | 0.652 | 0.687 | 0.551 | 0.577 | 0.342 → 0.344 |
| Manifest | 0.00996 | 0.654 | 0.655 | 0.642 | 0.575 | 0.584 | 0.372 → 0.321 |
| Hash zero | 0.00890 | 0.658 | 0.655 | 0.675 | 0.565 | 0.576 | 0.338 → 0.332 |
| Hash study | 0.01236 | 0.666 | 0.656 | 0.667 | 0.558 | 0.583 | 0.372 → 0.325 |

The fixed ten-estimate score was lowest with hash seed zero. Its RR-guided sensitivity matched the paper to three decimal places. The closest guided AUC alone occurred with the study hash seed. All three alternatives showed lower balanced error at 30% coverage than at full coverage, with 30%-coverage errors of 0.321–0.332. Each remained above the paper’s 0.274. The rank describes agreement with published numbers on the study cohort. It provides no independent estimate of clinical performance and cannot identify the original run.

Every temporal and optical comparison used the same outer-test and inner-fold memberships as the full-cohort reference. The inner assignment files generated independently for CPU optical and GPU temporal training had identical SHA-256 digests within each variant. The four pairs of digests let a rerun check both fold membership and row order. [Split fingerprints](../results/replication_campaign_splits.csv)

Each bootstrap interval used 2000 child-level resamples. For paired AUC differences, the reference is the selected temporal head within the same row-order run. The VideoMAE attention comparison uses the recovered full-cohort temporal head as its reference.

The statistical reports and optical experiments used CPython 3.8.20. Temporal refits used CPython 3.8.10 and PyTorch 2.4.1 with CUDA 12.1 on NVIDIA RTX 2080 Ti GPUs. The VideoMAE extraction used CPython 3.8.20, Transformers 4.44.2 and the pinned pretrained checkpoint. The archived predictions and trained weights that produced the published neural estimates are still missing. [All campaign estimates](../results/replication_campaign.csv) · [Ranking](../results/replication_campaign_ranking.csv) · [Age sensitivity results](AGE_SENSITIVITY.md)

## Frozen VideoMAE attention comparison

| Outcome | Earlier draft | Default attention | Explicit eager attention |
| --- | ---: | ---: | ---: |
| Recorded WOB ROC AUC | 0.567 | 0.64764 | 0.64753 |
| RR mean absolute error, breaths/min | 10.66 | 8.69718 | 8.69642 |

The two implementations produced different embedding values in every video. The WOB AUC changed by about 0.00011 and the RR mean absolute error by less than 0.001 breaths/min. Changing the attention implementation therefore explains little of the difference from the paper. [Aggregate embedding comparison](../results/replication_campaign_videomae_features.csv) · [Estimates and confidence intervals](../results/replication_campaign.csv)
