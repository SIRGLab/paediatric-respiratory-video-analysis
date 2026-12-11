# Reproduction guide

## Environments

The original study used Linux 5.15, Python 3.8.10, NumPy 1.24.4, pandas 2.0.3, SciPy 1.10.1, scikit-learn 1.3.2, OpenCV 4.10.0, matplotlib 3.7.5, PyTorch 2.4.1 and torchvision 0.19.1 with CUDA 12.1. Individual models trained on one NVIDIA RTX 2080 Ti. GPU results can vary across hardware and library builds.

Use `requirements.txt` for optical flow and statistical analyses. For neural models, install the appropriate PyTorch wheels for your platform, then install `requirements-models.txt`. The VideoMAE comparison uses `requirements-videomae.txt`. The R3D-18 encoder uses the torchvision default Kinetics weights. The VideoMAE checkpoint is pinned to Hugging Face revision `dc740ceda42fce44faed2ea03c6d447db72f6af9`. Pretrained weights download on first use. [PyTorch 2.4.1 installation options](https://pytorch.org/get-started/previous-versions/#v241)

For the transitive library versions exercised on Python 3.8.10, add `-c constraints-study.txt` to the pip install command. The constraints omit the two platform-specific PyTorch wheels.

## Evaluation

RR evaluation holds out each facility once. Each of the 332 children contributes one test prediction. The primary RR model uses the full optical baseline feature list defined by `run_optical_flow_baselines.load`. The 34 prespecified physiology variables apply to the temporal classifier.

For the recorded outcome, the master seed is `20260829`. Ten repeats each have five outer folds and four inner folds. A child appears once in the outer test partitions per repeat. The temporal network trains only on inner-fit children. Inner validation determines early stopping, calibration and the operating threshold. The additional RR loss carries a fixed weight of 0.5. The no-RR comparison uses zero. The test predictions are pooled within each repeat, the ten metrics are averaged, and 2,000 stratified child-bootstrap samples produce percentile confidence intervals.

The separately described recession-agreement method resamples 50 paired video assessments 10,000 times. Preserve source Stata row order when recreating split files. Use a separate working directory for each dataset, software version or change in feature settings. Per-video feature caches are reused, and fitted analyses replace their own generated outputs.

## Full analysis and figures

The original splitter wrote inner-fold rows in Python set iteration order. This release stores the recovered row permutation as positions within each outer training fold. A cohort-level checksum selects the study permutations. Other manifests use their own row order. This preserves training batch order across interpreter restarts. The configuration contains no child identifiers or outcomes. [Within-fold order](../config/inner-training-order.json)

Run the following commands from the repository root after preparing the inputs described in [Data access and definitions](DATA.md).

```sh
python -m pip install -r requirements-videomae.txt
python scripts/run_pipeline.py --stage prepare
python scripts/run_pipeline.py --stage primary
python scripts/run_pipeline.py --stage extended
python scripts/run_pipeline.py --stage figures --paper-docx manuscript.docx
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
| Figure 1 | The Word option copies the embedded PNG exactly. To regenerate from the drawing code and local clinical panels, supply the original reference ZIP with `--reference-archive`. |
| Additional analyses | The primary and extended stages generate the risk–coverage, clinical context and dense-versus-selected comparisons. The figures stage writes recorded-WOB subgroup AUCs and intervals. |

The executable recession-agreement method uses the workbook's derived recession endpoint and the recorded WOB outcome. Run `python scripts/run_pipeline.py --stage agreement` with an authorised workbook. The revised Results contain no numerical estimate for this comparison.

The supplement describes four illustrative cases, including the false positive and true negative in the Figure S1 caption. To reconstruct their selection, run `python scripts/run_pipeline.py --stage cases --reference-archive /path/to/original-figures.zip` after the extended stage. The historical archive supplies the two local case-panel PDFs. The renderer calculates flow at 160 pixels wide within the selected interval and then resizes it for display. It writes the supplementary pair and the other two examples locally. The supplied Word version embeds Figures 1–3.

## Verification

The full-cohort RR refit reproduced all 332 saved predictions to within 10⁻¹² breaths/min and all four IMCI classification rows. The stored splitting configuration reproduces the 996 facility assignments, 16,600 outer-fold rows and 53,120 inner-fold rows. WOB estimates distributed in this release come from the manuscript. Running the model locally generates new predictions. [RR check](../results/rr_reproduction.json) · [IMCI counts](../results/imci_rr_classification.csv)

The repository includes aggregate reference values for the seven numbered tables. The comparison and calibration tables contain the values and precision used in the revised manuscript. [Table 1](../results/cohort_case_mix_by_facility.csv) · [Table 2](../results/imci_rr_classification.csv) · [Table 3](../results/model_performance.csv) · [Table S1](../results/extended_video_models.csv) · [Table S2](../results/paired_auc_differences.csv) · [Table S3](../results/rr_subgroups.csv) · [Table S4](../results/calibration.csv)
