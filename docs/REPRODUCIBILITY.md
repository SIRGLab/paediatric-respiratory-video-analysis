# Reproduction guide

## Raw-video refit, 11 December 2026

The refit used all 332 source recordings and the Stata table from Mendeley version 2. All 333 downloaded files passed the deposit's SHA-256 checks. The original compiled expert workbook supplied the 50 annotation pairs and the sign-guided training targets. The four original case selections were recovered separately. [Data and workbook provenance](DATA.md)

| Measure | Paper | Refit |
| --- | --- | --- |
| RR mean absolute error, breaths/min (95% CI) | 4.88 (4.22–5.61) | 4.88 (4.22–5.61) |
| Fast-breathing classification, sensitivity and specificity | 60/84 and 232/248 | 60/84 and 232/248 |
| Selected recorded-WOB model, ROC AUC (95% CI) | 0.659 (0.601–0.716) | 0.652 (0.594–0.709) |
| Selected model, sensitivity and specificity | 0.675 and 0.580 | 0.687 and 0.551 |
| Classifier-only to RR-guided model, balanced accuracy | 0.613 to 0.627 | 0.622 to 0.619 |
| Selected model minus optical flow, paired ROC-AUC difference (95% CI) | 0.076 (0.0002–0.149) | 0.076 (0.0023–0.148) |
| Frozen VideoMAE, WOB ROC AUC and RR mean absolute error (breaths/min) | 0.567 and 10.66 | 0.648 and 8.70 |
| Frozen VideoMAE minus selected model, paired ROC-AUC difference (95% CI) | −0.092 (−0.157 to −0.029) | −0.004 (−0.062 to 0.051) |
| Gap-free dense model, WOB ROC AUC and balanced accuracy | 0.620 and 0.601 | 0.621 and 0.606 |
| Dense model, selected-model errors corrected and correct classifications lost | 38 and 50 | 43 and 48 |
| Balanced error, all children to 30% retained by confidence | 0.335 to 0.274 | 0.342 to 0.344 |
| Balanced error, 30% retained by image quality | 0.272 | 0.322 |
| Adding video to clinical context, paired ROC-AUC difference (95% CI) | 0.004 (−0.030 to 0.036) | 0.004 (−0.030 to 0.036) |

The RR results matched at manuscript precision, including underestimation at high reference rates and the missed fast-breathing infants. The refit supports the direction of the selected model’s AUC comparison with optical flow. Two findings change direction. Selecting the 30% most confident predictions gave slightly higher balanced error in the refit, and adding RR guidance gave slightly lower balanced accuracy than the classifier alone. The refitted VideoMAE model also performed much closer to the selected model. Its paired interval now includes zero.

The primary temporal fits used PyTorch 2.4.1, CUDA 12.1, torchvision 0.19.1 and an RTX 2080 Ti under Linux 7.0.0-42-generic. All five frozen R3D linear WOB estimates and their ten interval limits matched Table 3. The VideoMAE checkpoint had SHA-256 `bc053ca2840a038b1068269a4eec06ca569689e9a1ed9376a5b2b8a111be5290`. The loader found all encoder weights with matching shapes. Training both conditions again under Python 3.8.10 and 3.8.20 with the same feature arrays and splits gave identical calibrated probabilities and decisions for all 3,320 held-out observations per condition. The optical-flow WOB classifier gave the same decisions under both interpreters. Independent optical-flow extractions on two computers also yielded identical WOB decisions across all repeats, with a maximum probability difference below 4 × 10⁻¹⁶. The original feature cache and per-repeat predictions would allow a direct comparison of the historical preprocessing and fits. The cause of the WOB differences remains unresolved.

Across the seven numbered tables, accompanying text, subgroup analysis and four cases, 241 of 456 comparisons matched at the paper’s displayed precision and 215 differed. These counts include interval endpoints and table labels. Repeated appearances of the same estimate are checked in each relevant table. For the four individually illustrated cases, it records match status and withholds fresh case-level output. All four case categories and both published vote counts matched. The two published case probabilities differed. [Paper and refit comparison CSV](../results/raw_video_refit_comparison.csv)

## Environments

The original study used Linux 5.15, Python 3.8.10, NumPy 1.24.4, pandas 2.0.3, SciPy 1.10.1, scikit-learn 1.3.2, OpenCV 4.10.0, matplotlib 3.7.5, PyTorch 2.4.1 and torchvision 0.19.1 with CUDA 12.1. Individual models trained on one NVIDIA RTX 2080 Ti. GPU results can vary across hardware and library builds.

Use `requirements.txt` for optical flow and statistical analyses. For neural models, install the appropriate PyTorch wheels for your platform, then install `requirements-models.txt`. The VideoMAE comparison uses `requirements-videomae.txt`. The R3D-18 encoder uses the torchvision default Kinetics weights. The VideoMAE checkpoint is pinned to Hugging Face revision `dc740ceda42fce44faed2ea03c6d447db72f6af9`. Pretrained weights download on first use. [PyTorch 2.4.1 installation options](https://pytorch.org/get-started/previous-versions/#v241)

For the GPU environment used for the primary WOB refit, activate a Python 3.8.10 virtual environment and run these commands on Linux.

```sh
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -c constraints-study.txt -r requirements-videomae.txt
```

Set `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1` to use the audit's thread settings for temporal training. The sign-guided head was refitted on CPU with the corresponding PyTorch CPU wheels and cached R3D embeddings from the GPU extraction. The transitive library versions are recorded in `constraints-study.txt`.

## Evaluation

RR evaluation holds out each facility once. Each of the 332 children contributes one test prediction. The primary RR model uses the full optical baseline feature list defined by `run_optical_flow_baselines.load`. The 34 prespecified physiology variables apply to the temporal classifier.

For the recorded outcome, the master seed is `20260829`. Ten repeats each have five outer folds and four inner folds. A child appears once in the outer test partitions per repeat. The temporal network trains only on inner-fit children. Inner validation determines early stopping, calibration and the operating threshold. The additional RR loss carries a fixed weight of 0.5. The no-RR comparison uses zero. The test predictions are pooled within each repeat, the ten metrics are averaged, and 2,000 stratified child-bootstrap samples produce percentile confidence intervals.

The continuous RR and IMCI confidence intervals resample whole children without stratification. The separate clinical-context comparison also uses whole-child resampling and a sensitivity-constrained threshold. The class-stratified procedure above applies to the main recorded-WOB model comparisons.

The separately described recession-agreement method resamples 50 paired video assessments 10,000 times. Preserve source Stata row order when recreating split files. Use a separate working directory for each dataset, software version or change in feature settings. Per-video feature caches are reused, and fitted analyses replace their own generated outputs.

## Full analysis and figures

The original splitter wrote inner-fold rows in Python set iteration order. This release stores the recovered row permutation as positions within each outer training fold. A cohort-level checksum selects the study permutations. Other manifests use their own row order. This preserves training batch order across interpreter restarts. The configuration contains no child identifiers or outcomes. [Within-fold order](../config/inner-training-order.json)

Run the following commands from the repository root after preparing the inputs described in [Data access and definitions](DATA.md).

```sh
python scripts/run_pipeline.py --stage prepare
python scripts/run_pipeline.py --stage primary
python scripts/run_pipeline.py --stage extended
python scripts/run_pipeline.py --stage figures --manuscript manuscript.odt
```

`prepare` and `primary` use only the source videos and Stata table. The extended stage reads the authorised workbook to train the sign-guided comparator. Use `--stage rr` or `--stage recorded-outcome` for either main endpoint alone.

| Manuscript item | Inputs and output |
| --- | --- |
| Tables 1–2 and Figure 2 | Source cohort and facility-held-out RR estimates. The `rr` stage refits the random forest and generates the figure and classification tables. |
| Table 3 and Figure 3 | Per-repeat outer-test predictions from the main and comparison models, inner-fold thresholds and calibration. Figure 3 also uses the extended-model estimates. |
| Table S1 | Extended video-only models. The dense model has a point estimate only. |
| Table S2 | Paired ROC-AUC differences with comparator minus selected model as the sign convention. The main-model analysis outputs selected minus comparator, so reverse both the sign and the interval endpoints when comparing. |
| Table S3 | RR error by facility, reference-rate band, age group and sex. |
| Table S4 | Raw and calibrated Brier scores, ten-quantile expected calibration errors and ROC AUC. |
| Figure 1 | The manuscript option extracts the caption-linked PNG from ODT or DOCX. To regenerate from the drawing code and local clinical panels, supply the original reference ZIP with `--reference-archive`. |
| Additional analyses | The primary and extended stages generate the risk–coverage, clinical context and dense-versus-selected comparisons. The figures stage writes recorded-WOB subgroup AUCs and intervals. |

The executable recession-agreement method uses the workbook's derived recession endpoint and the recorded WOB outcome. Run `python scripts/run_pipeline.py --stage agreement` with an authorised workbook. The revised Results contain no numerical estimate for this comparison. Of 18 recorded WOB-positive children, 9 had expert recession concern. Of 32 recorded WOB-negative children, 22 had no expert concern. These 50 pairs gave sensitivity 0.500, specificity 0.688 and balanced accuracy 0.594. [Agreement refit, including 10,000-resample intervals](../results/recession_agreement_refit.csv)

The supplement describes four illustrative cases, including the false positive and true negative in the Figure S1 caption. With the original `private/figure_cases.json` restored in the checkout, run `python scripts/run_pipeline.py --stage cases` after the extended stage. This uses the four prespecified children. To recover the same selection from the panels instead, run `python scripts/run_pipeline.py --stage cases --reference-archive /path/to/original-figures.zip` after the extended stage. The historical archive supplies the two local case-panel PDFs. The renderer calculates flow at 160 pixels wide within the selected interval and then resizes it for display. It writes the supplementary pair and the other two examples locally. The supplied ODT embeds Figures 1–3. It refers to Figures 4 and 5 and includes the caption for Figure S1, but contains none of those three images. The subgroup stage regenerates a plot of the repeated-CV AUCs for section 3.4. The historical artwork for Figure 4 cannot be compared from this manuscript.

## Saved primary models and held-out predictions

Add `--save-checkpoints` when running `primary`, `rr` or `recorded-outcome` to retain the models fitted in that run. The RR stage saves three facility-held-out random forests with their imputers. Temporal training saves one bundle per condition, repeat and outer fold. Each bundle contains four inner-fold networks, their input transformations and auxiliary RR scaling, and the outer fold’s calibration and decision threshold. The files are in each model's local `outputs/.../checkpoints/` directory.

```sh
python scripts/run_pipeline.py --stage prepare
python scripts/run_pipeline.py --stage primary --save-checkpoints
python scripts/model_checkpoints.py
```

The replay command recomputes the 332 RR values and all 6,640 temporal estimates across both conditions. It requires identical decisions and checks absolute differences within 10⁻¹⁰ breaths/min for the RR forest, 10⁻⁵ for temporal probabilities and 10⁻³ breaths/min for the auxiliary RR output. Local CPU replay of the GPU-trained bundles gave maximum differences of 0.00000972 in probability and 0.000424 breaths/min in auxiliary RR, with all decisions preserved. Use `--endpoint rr` or `--endpoint recorded-outcome` to replay either endpoint alone. Load only checkpoints created on your trusted research system.

The manuscript's data-sharing statement names original fitted weights, per-fold predictions, split assignments and a permanent code DOI. The release provides code to generate local split files, fit predictions and save new primary checkpoints. The original trained weights and historical prediction files have not been recovered. Participant-level records and refit weights stay on the research system. The GitHub release has a version tag. A permanent software DOI remains outstanding.

## Verification

Use a fresh checkout or output tree for each run. After preparing the public cohort and running `primary`, use `extended-public` for VideoMAE, the regional models, dense MIL and clinical context. The full `extended` stage includes sign supervision from the workbook. With public inputs alone, `python scripts/run_pipeline.py --stage figures-public --manuscript manuscript.odt` redraws Figure 3 using the published sign-guided AUC and interval in panel b. The output is named `figure3_public_refit` and labels the source on the plot. All other estimates in that figure come from local predictions. Run `subgroups` after training the temporal model, or run the full figures stage after all comparators.

```sh
python tools/verify_refit.py --section rr
python tools/verify_refit.py --section recorded-outcome  # after the recorded-outcome stage
python tools/verify_refit.py --section primary
python tools/verify_refit.py --section extended-public
python tools/verify_refit.py --section subgroups
# After full extended, figures and cases with their original inputs:
python tools/verify_refit.py --report outputs/refit_comparison.csv
```

Compare the generated CSV with `results/raw_video_refit_comparison.csv` to check a new run against the December refit. Each command compares generated outputs with the reported values at the paper’s displayed precision and returns a nonzero exit status for missing results or discrepancies. `tools/check_results.py` checks consistency within the distributed reference tables. The two commands answer different questions.

A fresh extraction from all 332 version 2 videos and a facility-held-out refit passed all 181 checks in the RR section at manuscript precision. This includes all rows of Tables 1, 2 and S3, the text estimates and the IMCI intervals. The Figure 2 PNG regenerated from held-out estimates matched the embedded manuscript PNG byte for byte. Figure 1 was extracted from the manuscript. The signed error at reference RR ≥60 was −15.34 breaths/min. The source frame counts also reproduced the reported 41,816 windows (125–127 per video). The cohort table independently gave 67 of 67 recorded positives with a positive difficult-breathing history and a history-rule balanced accuracy of 0.830. [Raw-video refit](../results/raw_video_rr_refit.json)

An earlier full-cohort RR refit reproduced all 332 saved predictions to within 10⁻¹² breaths/min and all four IMCI classification rows. The stored splitting configuration reproduces the 996 facility assignments, 16,600 outer-fold rows and 53,120 inner-fold rows. The numbered table files contain manuscript reference values. Running the model locally generates held-out predictions. [RR check](../results/rr_reproduction.json) · [IMCI counts](../results/imci_rr_classification.csv)

The repository includes aggregate reference values for the seven numbered tables. The comparison and calibration tables contain the values and precision used in the revised manuscript. [Table 1](../results/cohort_case_mix_by_facility.csv) · [Table 2](../results/imci_rr_classification.csv) · [Table 3](../results/model_performance.csv) · [Table S1](../results/extended_video_models.csv) · [Table S2](../results/paired_auc_differences.csv) · [Table S3](../results/rr_subgroups.csv) · [Table S4](../results/calibration.csv)

## Follow-up replication campaign and age restriction

The December campaign varied the order of training records and the attention implementation of the frozen VideoMAE encoder. The separate post hoc age analysis excluded children under two months before model fitting. The versioned aggregate tables can be compared directly with a fresh run using `python tools/verify_campaign.py`. [Campaign design, commands and results](REPLICATION_CAMPAIGN.md) · [Age sensitivity results](AGE_SENSITIVITY.md)
