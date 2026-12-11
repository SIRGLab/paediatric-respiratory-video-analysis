# Reproduction guide

## Environments

The original study used Linux 5.15, Python 3.8.10, NumPy 1.24.4, pandas 2.0.3, SciPy 1.10.1, scikit-learn 1.3.2, OpenCV 4.10.0, matplotlib 3.7.5, PyTorch 2.4.1 and torchvision 0.19.1 with CUDA 12.1. Individual models trained on one NVIDIA RTX 2080 Ti. GPU results can vary across hardware and library builds.

Use `requirements.txt` for optical flow and statistical analyses. For neural models, install the appropriate PyTorch wheels for your platform, then install `requirements-models.txt`. The VideoMAE comparison uses `requirements-videomae.txt`. The R3D-18 encoder uses the torchvision default Kinetics weights. The VideoMAE checkpoint is pinned to Hugging Face revision `dc740ceda42fce44faed2ea03c6d447db72f6af9`. Pretrained weights download on first use. [PyTorch 2.4.1 installation options](https://pytorch.org/get-started/previous-versions/#v241)

For the transitive library versions exercised on Python 3.8.10, add `-c constraints-study.txt` to the pip install command. The constraints omit the two platform-specific PyTorch wheels.

## Evaluation

RR evaluation holds out each facility once. Each of the 332 children contributes one test prediction. The primary RR model uses the full optical baseline feature list defined by `run_optical_flow_baselines.load`. The 34 prespecified physiology variables apply to the temporal classifier.

For the recorded outcome, the master seed is `20260829`. Ten repeats each have five outer folds and four inner folds. A child appears once in the outer test partitions per repeat. The temporal network trains only on inner-fit children. Inner validation determines early stopping, calibration and the operating threshold. The additional RR loss carries a fixed weight of 0.5. The no-RR comparison uses zero. The test predictions are pooled within each repeat, the ten metrics are averaged, and 2,000 stratified child-bootstrap samples produce percentile confidence intervals.

The expert-subset models use ten repeats of four outer folds with three inner folds. Inter-rater agreement uses 10,000 video-level bootstrap samples. Preserve source Stata row order when recreating split files. Use a separate working directory for each dataset, software version or change in feature settings. Per-video feature caches are reused, and fitted analyses replace their own generated outputs.

## Full analysis and figures

The original splitter wrote inner-fold rows in Python set iteration order. This release stores the recovered row permutation as positions within each outer training fold. A cohort-level checksum selects the study permutations. Other manifests use their own row order. This preserves training batch order across interpreter restarts. The configuration contains no child identifiers or outcomes. [Within-fold order](../config/inner-training-order.json)

Run the following commands from the repository root after preparing the inputs described in [Data access and definitions](DATA.md).

```sh
python -m pip install -r requirements-videomae.txt
python scripts/run_pipeline.py --stage prepare
python scripts/run_pipeline.py --stage primary
python scripts/run_pipeline.py --stage extended
python scripts/run_pipeline.py --stage figures --reference-archive /path/to/manuscript.zip
python scripts/run_pipeline.py --stage cases --reference-archive /path/to/manuscript.zip
```

| Figure | Source for regeneration |
| --- | --- |
| 1, workflow | Architecture drawing plus face-excluded example panels embedded in the manuscript Figure 5 PDF. Poppler's `pdfimages` extracts these locally. |
| 2, respiratory rate | Refit optical-flow predictions, held-out facility and subgroup summaries. The public-data `rr` stage also builds this figure. |
| 3, recorded outcome | Repeat-specific held-out probabilities, raw and calibrated scores, and the aggregate comparison tables from primary and extended analysis. |
| 4, expert endpoints and subgroups | Authorised workbook, expert model predictions and recorded-outcome predictions. |
| 5 and S1, cases | Public study recordings, locally generated clip scores and the two reference PDFs. The case matcher checks the four torso crops against the expert-subset recordings. Ambiguous matches raise an error. The figure's classifications and scores come from the new fit. |

The reference archive must contain `figures/figure5_case_interpretability.pdf` and `figures/figure_s1_case_interpretability.pdf` from the study. Only the workflow thumbnails and the original choice of four cases depend on these figures. For the case illustrations the renderer calculates the heatmaps on a 480-pixel-wide display frame. The RR feature extractor uses 160-pixel-wide frames.

## Verification record

The three facility-held-out respiratory-rate models were refitted from the saved optical features and compared by child and held-out facility against all 332 saved predictions. The largest absolute difference was below 0.000000000001 breaths/min. The 2,000-sample bootstrap gave MAE 4.88 breaths/min (95% CI 4.22–5.61). The refit reproduced all four age-specific threshold classification rows. The clinical workbook reproduced 47 of 50 exact recession-score agreements and weighted kappa 0.926 (95% CI 0.828–1.000). The revised Figure 1 PNG matched with matplotlib 3.11.2 and the Figure 2 PNG matched with matplotlib 3.7.5. [RR check](../results/rr_reproduction.json) · [IMCI classifications](../results/imci_rr_classification.csv) · [Rater agreement](../results/interrater_reliability.csv)

The recorded-outcome, expert-model and subgroup AUCs distributed under `results/` are manuscript reference estimates. A new neural training run writes its own estimates under `outputs/`. The release tests check the video example, split separation, model interfaces, metric calculations, and aggregate consistency. A complete neural retraining was not part of the release verification.

A fresh clone regenerated the 996 RR assignments, 16,600 outer-fold rows and 53,120 inner-fold rows in the same order as the saved split files under two different Python hash seeds. It also reproduced all four source case selections, regenerated four aggregate tables, and loaded the pinned VideoMAE weights to obtain a finite 768-value embedding from a synthetic 16-frame clip.
