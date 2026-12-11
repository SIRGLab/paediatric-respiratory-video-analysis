# Paediatric respiratory video analysis

Research software for estimating respiratory rate and assessing recorded difficulty in breathing from videos of children. The study includes 332 children at three facilities in Bangladesh. A separate expert review covers 50 videos.

| Study endpoint | Reported result |
| --- | --- |
| Respiratory-rate mean absolute error, leave-one-facility-out | 4.88 breaths/min (95% CI 4.22–5.61) |
| Mean error at reference rates of at least 60 breaths/min | −15.34 breaths/min, 37 children |
| Recorded difficult-breathing outcome, repeated nested cross-validation | ROC AUC 0.659 (95% CI 0.601–0.716), 67 positive and 265 negative |
| Expert recession concern versus recorded difficult breathing | Agreement in 31 of 50 videos, MCC 0.185 |

The respiratory-rate estimate comes from a random forest fitted to optical flow. A separate temporal model combines video representations and motion features to predict the recorded difficult-breathing outcome. The cohort metadata do not establish a clinical diagnosis or a triage indication.

## Run from a fresh clone

```sh
git clone https://github.com/mohsenkhadem1/paediatric-respiratory-video-analysis.git
cd paediatric-respiratory-video-analysis
python tools/check_results.py
```

This checks the aggregate tables using the Python standard library. For the video example and analysis scripts, use Python 3.8.10 for the recorded study environment, or Python 3.11 with the pinned core packages.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell uses .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/run_pipeline.py --stage demo
python -m unittest discover -s tests -v
python tools/build_readme_figures.py
```

The demo creates a textured patch with a known motion frequency, encodes and decodes 800 frames, and runs the study's optical-flow extractor. The expected peak is 30 cycles/min. It runs on CPU and uses no participant recordings. The last command rebuilds the [workflow diagram](docs/images/workflow.svg) and the [aggregate performance figure](docs/images/performance.svg) from the distributed code and summary values.

## Reproduce the study

Install FFmpeg and ffprobe and place the original Mendeley dataset under `respiratory_distress/`. The two main analyses use the public videos and metadata. The recorded-outcome model also requires PyTorch and torchvision. Additional analyses of the expert-reviewed subset require the original annotation workbook. [Data layout and endpoint definitions](docs/DATA.md)

| Analysis | Command | Main output |
| --- | --- | --- |
| Respiratory rate and fast-breathing thresholds | `python scripts/run_pipeline.py --stage rr` | Held-out RR predictions, bootstrap intervals, threshold classifications and Figure 2 |
| Recorded difficult-breathing outcome | `python scripts/run_pipeline.py --stage recorded-outcome` | Held-out temporal-model predictions, fold metrics and child-bootstrap intervals |
| Full study with expert annotations | Run stages `prepare`, `primary`, then `extended` | Baselines, expert analyses, calibration, regional motion, VideoMAE and dense-sampling comparisons |
| Manuscript figures | Run `figures` and `cases` with the manuscript reference ZIP | Figures 1–5 and S1 in `outputs/manuscript/figures/` |

Pass `--dry-run` to list a stage's commands. The core and neural model requirements, figure inputs, computation order and verification record are documented in the [reproduction guide](docs/REPRODUCIBILITY.md).

## Data and citation

Version 1.0.0 includes the analysis code and aggregate results. The video dataset is distributed by Ahad Khan through Mendeley Data. Clinical recordings, participant-level predictions and expert annotations remain local to each analysis. [Video Dataset for Respiratory Rate Counting in Children, version 1](https://doi.org/10.17632/72dd3rkttf.1)

For the software citation, use the versioned release or GitHub's **Cite this repository** action. The code incorporates the earlier SIRGLab analysis release under its MIT licence. [Software release v1.0.0](https://github.com/mohsenkhadem1/paediatric-respiratory-video-analysis/releases/tag/v1.0.0) · [Citation metadata](CITATION.cff) · [Earlier analysis release](https://github.com/SIRGLab/paediatric-video-breathing/tree/v0.1.0) · [Licence](LICENSE)
