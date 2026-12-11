# Paediatric respiratory video analysis

Study code for *Video-based respiratory-rate estimation and assessment of work of breathing in children*. The study includes one video from each of 332 children aged 0–59 months at three healthcare settings in Bangladesh.

| Outcome | Full-cohort result |
| --- | --- |
| Respiratory rate (RR), each facility held out in turn | Mean absolute error 4.88 breaths/min (95% CI 4.22–5.61) |
| Age-specific IMCI fast breathing | Sensitivity 60/84 (71.4%), specificity 232/248 (93.5%) |
| RR at reference rates ≥60 breaths/min | Mean error −15.34 breaths/min in 37 children |
| Health-provider-recorded work of breathing (WOB) | ROC AUC 0.659 (95% CI 0.601–0.716), sensitivity 67.5%, specificity 58.0% |

The optical-flow random forest estimates RR. A separate temporal classifier predicts recorded WOB from video and motion features, with RR as an auxiliary training task. Discrimination was modest and the RR model underestimated high rates. The study assessed measurement performance and did not establish clinical utility.

## Run from a fresh clone

```sh
git clone https://github.com/mohsenkhadem1/paediatric-respiratory-video-analysis.git
cd paediatric-respiratory-video-analysis
python tools/check_results.py
```

The aggregate check uses the Python standard library. The synthetic video example exercises the study’s motion extractor at a known frequency of 30 cycles/min.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell uses .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/run_pipeline.py --stage demo
python -m unittest discover -s tests -v
```

## Reproduce the study

Obtain Mendeley dataset version 2 (332 videos) separately and put FFmpeg and ffprobe on the system path. Python 3.8.10 with the pinned study packages reproduces the original RR fits. The neural analyses additionally require the model packages and pretrained encoder weights. [Data and input layout](docs/DATA.md) · [Environment and reproduction guide](docs/REPRODUCIBILITY.md)

| Analysis | Command or stage | Output |
| --- | --- | --- |
| RR and IMCI thresholds | `python scripts/run_pipeline.py --stage rr` | Held-out RR predictions, bootstrap intervals, Figure 2 and Tables 1–2 |
| Recorded WOB | `python scripts/run_pipeline.py --stage recorded-outcome` | Repeated nested cross-validation of the temporal classifier, with and without RR guidance |
| Comparator models, calibration and subgroups | Run `prepare`, `primary`, then `extended` | Main and supplementary analyses, including clinical history, regional motion, sign guidance, VideoMAE and dense sampling |
| Figures 1–4 | `python scripts/run_pipeline.py --stage figures --manuscript manuscript.odt` | Embedded Figure 1, regenerated Figures 2–3 and subgroup plot for section 3.4 |
| Exploratory case illustrations | `cases` with the saved case selection or local reference panels | The four illustrative examples described in supplement T4.3 |
| Recession agreement | `agreement` with the annotation workbook | The agreement analysis defined in the statistical methods |

Use `extended-public` after `primary` for the comparators that use the public cohort alone. Use `figures-public --manuscript manuscript.odt` to redraw Figure 3 with the published sign-guided comparator explicitly labelled. Run `subgroups` after `recorded-outcome` to generate the subgroup figure independently. Compare your generated outputs against the paper with `python tools/verify_refit.py`, or use `--section rr` after the RR stage. [Verification and remaining dependencies](docs/REPRODUCIBILITY.md#verification)

Each command accepts `--dry-run` through the pipeline runner. The reference results in `results/` correspond to the full 332-child study. The 50-video annotation workbook supplies auxiliary sign targets and the separate recession-agreement method.

## Data and software citation

The release distributes code and aggregate results. Videos, expert annotations, individual predictions and fitted models are held separately. [Complete source dataset, version 2](https://doi.org/10.17632/72dd3rkttf.2)

Cite the version used for analysis. The software incorporates the earlier SIRGLab release under its MIT licence. [Software release v1.1.0](https://github.com/mohsenkhadem1/paediatric-respiratory-video-analysis/releases/tag/v1.1.0) · [Citation metadata](CITATION.cff) · [Earlier implementation](https://github.com/SIRGLab/paediatric-video-breathing) · [Licence](LICENSE)
