# Paediatric respiratory video analysis

Study software for video-based respiratory rate and provider-recorded difficult breathing in 332 children aged 0–59 months across three healthcare settings in Bangladesh. The revised analysis fits a corrected respiratory cadence tracker and a separate video classifier of recorded difficult breathing.

| Outcome | Revised model | Earlier model on the same children |
| --- | ---: | ---: |
| Facility-held-out RR mean absolute error, breaths/min | 2.57 (95% CI 2.20–2.99) | 4.88 |
| Fast-breathing sensitivity | 74/84 (88.1%) | 60/84 (71.4%) |
| Fast-breathing specificity | 240/248 (96.8%) | 232/248 (93.5%) |
| Recorded difficult breathing, repeated child-disjoint AUC | 0.681 (0.618–0.743) | 0.652 |
| Recorded difficult breathing, facility-held-out AUC | 0.641 (0.569–0.707) | 0.378 |
| Recorded difficult breathing, pairs from the same held-out facility | 0.684 (0.607–0.754) | 0.524 |

The paired difference in child-disjoint AUC was +0.029 (95% CI −0.035 to +0.091). Excluding ages 0–1 months before fitting left 294 children. Their RR mean absolute error was 2.52 breaths/min and their child-disjoint WOB AUC was 0.732. These analyses reuse the original study cohort. Intervals describe sampling of children within the observed facility groups. [RR estimates and paired intervals](results/revised/rr_intervals.csv) · [WOB estimates and paired intervals](results/revised/wob_auc.csv) · [Sensitivity, specificity and average precision](results/revised/wob_operating.csv)

In a post hoc analysis the difficult-breathing AUC was 0.678 without the individual video-derived breathing rate. Adding the individual rate changed AUC by +0.003 (95% CI −0.010 to +0.017). [Paired sensitivity analysis](results/revised/wob_cadence_sensitivity.csv)

## Reproduce the analysis

The aggregate check and the seven manuscript tables require only Python's standard library.

```sh
git clone --branch v2.0.7 https://github.com/SIRGLab/paediatric-respiratory-video-analysis.git
cd paediatric-respiratory-video-analysis
python tools/check_results.py
python scripts/revised/manuscript_tables.py
```

For the raw-video analysis, obtain the custodian's version 2 study data and prepare the pinned Python and pretrained model environment. Put the source videos and Stata table under `respiratory_distress/`, then run the following command. It reconstructs the cohort, verifies the source checksums, builds the required comparator predictions, extracts the revised video features, refits the two models in all three evaluation designs and checks the aggregate tables. [Data access](docs/DATA.md) · [Complete instructions, output files and uncertainty calculations](docs/REVISED_ANALYSIS.md)

```sh
python scripts/run_pipeline.py --stage primary
python scripts/run_pipeline.py --stage figures
```

`python scripts/run_pipeline.py --stage revised-refit` reuses a prepared study cohort, comparator predictions and pretrained embeddings. Each pipeline can be inspected with `--dry-run`. Earlier analysis releases remain available for reproducing their respective numerical results. [v1.3.1 comparator release](https://github.com/SIRGLab/paediatric-respiratory-video-analysis/releases/tag/v1.3.1) · [Citation metadata](CITATION.cff) · [Licence](LICENSE)
