# Reproducing the revised clinic analysis

Start with the v2.0.7 source checkout and Mendeley dataset version 2 (332 videos and the source Stata table). Place the original dataset under `respiratory_distress/`. The cohort and primary revised fits use the source dataset and publicly available R3D-18 pretrained weights. [Input layout and source DOI](DATA.md)

## Environment and commands

The revised clinic fits used Python 3.8.20, NumPy 1.24.4, pandas 2.0.3, SciPy 1.10.1, scikit-learn 1.3.2, OpenCV 4.10.0.84, torch 2.4.1 and torchvision 0.19.1. The encoder used Kinetics-400 R3D-18 weights (`r3d_18-b3b3357e.pth`). The reference dense features used CUDA mixed precision on NVIDIA RTX 2080 Ti hardware. CPU or different GPU/library builds can yield different neural outputs. The Linux commands below assume the CUDA 12.1 wheel build and FFmpeg and ffprobe on the executable path.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python scripts/run_pipeline.py --stage primary --dry-run
python scripts/run_pipeline.py --stage primary
```

The full workflow builds the cohort from the Stata file and video metadata, checks the hashes of all 333 source files, generates splits and runs both earlier and revised fits. R3D weights download on first use. The historical comparator’s 12-clip R3D extractor sets PyTorch CPU preprocessing to two threads. Changing the thread count changes some half-precision embedding entries. The facility-held-out temporal comparator uses CPU training to reproduce the original facility check. The separately trained age-restricted comparators also regenerate their eligible-only folds. Run `--stage revised-refit` to repeat all revised fits when the cohort manifest, optical features, dense R3D cache, split files and three comparator prediction sets already exist. The `age-sensitivity` stage runs the full comparison and eligible-only refits together, so both columns use the same data preparation. Use `table1` to reproduce cohort case-mix alone. Both fit commands initialise a new cadence cache when needed. Keep unrelated datasets or feature settings in separate checkouts.

| Output beneath the checkout | Contents |
| --- | --- |
| `outputs/revised/track/` and `traces/` | Per-video cadence descriptors and signed motion signals |
| `outputs/revised/rr_predictions.csv` | Full and separately age-refitted held-facility RR predictions |
| `outputs/revised/wob_predictions.csv` | Per-child, per-repeat or per-facility test predictions, development thresholds and test decisions |
| `outputs/revised/aggregates/` | Recomputed RR and WOB tables |
| `results/revised/` | Versioned aggregate reference tables |

The fit retains clinical video and child-level outputs locally. The data-free release check uses counts, weighted comparisons and consistency across tables. After a refit, the numerical check compares every field in the primary aggregate tables to the release, allowing absolute floating-point differences up to 10⁻⁶. The command reports the first discrepancy.

```sh
python tools/check_results.py
python tools/check_results.py --refit outputs/revised/aggregates
```

## Respiratory rate

The tracker retains every second frame at the source rate of 25 frames/s (12.5 samples/s), downsizes frames to 144 pixels wide, applies Farnebäck optical flow and subtracts the median frame displacement. It estimates cadence from upper-frame motion, pooled regional motion, a 6 × 8 flow grid and combined evidence. Spectra cover 10–120 breaths/min in 9-, 16- and 26-second windows advanced by about 2.5 seconds. Dynamic programming follows a smooth frequency path over the recording. The median of the 12 resulting estimates provides the initial rate. An extremely randomised tree regressor (300 trees, minimum leaf size 5, feature fraction 0.65) estimates its residual against reference counts using training-facility data. The 65 predictors comprise cadence summaries, their disagreement and optical descriptors.

Hold out each facility group in turn. Refit after excluding ages under two months. Apply age-dependent fast-breathing cut-offs of 60, 50 and 40 breaths/min to the reference and prediction. Compute fast-breathing AUC using the predicted rate minus the age-specific cutoff. For each cohort, use 4,000 paired percentile bootstrap samples of whole children, stratified by observed facility. The regression model uses video measurements. Age enters the threshold comparison. [RR interval table](../results/revised/rr_intervals.csv) · [Threshold and subgroup counts](../results/revised/rr_manuscript_tables.csv)

## Provider-recorded difficult breathing

The primary predictor combines a pretrained video representation with regional motion. Frozen R3D-18 sees 16 contiguous frames per clip, a stride of 12 frames and an additional final start to cover all frames. A fixed seeded orthonormal projection maps 512 embedding values to 64. The mean and standard deviation over clips yield 128 values. For respiratory motion, a bandpass filter uses the training-free cadence estimate. Fourteen approximately eight-second windows and six fixed regions produce 84 local descriptors, each with 20 measurements. Their median and 90th percentile across windows and regions add 40 values. Standardisation and L2 logistic regression (`C=0.025`) are fitted on development children for the resulting 168 video predictors.

Each child contributes one held-out prediction per repeat of five-fold evaluation, across ten repeats. A second evaluation holds out each facility group once. The age sensitivity rebuilds the child-disjoint folds after excluding ages 0–1 months. The primary ROC AUC uses the regularised model's raw probabilities. All threshold selection uses inner out-of-fold predictions from the development children. Choose the smallest raw-probability cut-off maximising balanced accuracy on these inner predictions. A separately reported Platt recalibration also uses the inner predictions. Recalibration is fitted per outer fold, so it can change rankings pooled across folds. The Brier score and ten-bin equal-count calibration error are computed per repeat and then averaged.

For ROC AUC, average the positive–negative concordance indicators across repeats. Within-facility comparisons use only pairs from the same group. Paired differences compare the raw video-only scores with the fold-calibrated probabilities of the temporal reference model on identical test children. Intervals resample children within observed facility group and outcome, 4,000 times with fixed held-out predictions and whole-child weights shared across repeats. They quantify uncertainty conditional on the three observed groups and exclude model-development and new-facility sampling variation. Model selection and evaluation used the same cohort. Intervals are nominal. The WOB outcome is the provider's recorded observation, present in 67 of 332 children. [AUC and paired differences](../results/revised/wob_auc.csv) · [Operating characteristics](../results/revised/wob_operating.csv) · [Calibration](../results/revised/wob_calibration.csv)

Run `python scripts/revised/manuscript_tables.py` to render the seven manuscript tables from the committed aggregate CSVs without clinical data. The primary workflow runs the same table writer on its freshly generated aggregates. [Cohort case mix](../results/revised/cohort_case_mix_by_facility.csv)

A secondary analysis adds the caregiver's recorded history. The score is the mean of the observed history indicator and a conditional video probability learned only on history-positive development children. Every provider-positive child in this cohort had positive history. The timing and independence of the two clinical observations are unverified. [History and conditional discrimination](../results/revised/history_context.csv)

## Sensitivity to individual breathing cadence

The primary WOB classifier uses the video-derived cadence twice. It enters the motion feature vector and sets the frequency range for measuring local motion. A post hoc sensitivity analysis removes the cadence descriptor and uses a fixed 10–120 breaths/min band for every child's recording, matching the prespecified search range of the tracker. The remaining 19 motion descriptors each contribute two summary measures. The sensitivity model combines these 38 values with the same 128 video features and refits the same standardised logistic regression to the provider-recorded WOB outcome. Both models use the original ten repeats of five child-level folds. The raw scores are compared by repeat-averaged ROC AUC with the same 4,000 paired child-bootstrap samples, stratified by facility and outcome.

The individual-cadence and fixed-band AUCs were 0.681 and 0.678, respectively (paired difference +0.003, 95% interval −0.010 to +0.017). Both models retain breathing information visible in the footage. This analysis addresses the contribution of explicitly supplying each child's cadence and using it to filter the motion signal. [Paired result](../results/revised/wob_cadence_sensitivity.csv)

The primary and cached refit workflows run this comparison automatically. To reproduce it separately after the primary fit, run the following from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/revised/cadence_sensitivity.py . outputs/revised outputs/revised/aggregates
```

## Manuscript figures

From the same prepared checkout, draw Figures 1–4 and S1 from the fitted predictions, source video and exact tracker features. Outputs go to `outputs/revised/figures/` as PNG and PDF. Figure 1 traces one held-out recording through both prediction pathways. The dashed line on its torso frame separates two fixed measurement bands. The white curve follows the upper-band cadence path. Arrows show data flow. The shaded schematic depicts two residual blocks in each of the four R3D-18 stages (64, 128, 256 and 512 channels). The feature strip shows the actual projected activations by clip, with purple for low values and gold for high values. The classifier panel shows the intercept and the summed contributions of 128 clip features and 40 motion features for this recording. Each contribution is the fitted coefficient multiplied by the standardised feature value. The renderer fits the released classifier on the other facility groups and verifies that the logistic transform of the displayed terms reproduces the stored raw score before rounding. The phone outline illustrates a possible display of the offline results. Runtime and usability on a handset were not evaluated. For each spatial map in Figures 1 and S1, reconstruct the tracker’s dense flow, subtract whole-frame median displacement, then average the residual vector magnitudes from 12 to 14 seconds. The renderer compares every reconstructed 6 × 8 vector grid with the fitted trace. Figure S1 uses the same colour limits for both deterministic case selections, saturating at the pooled 99th percentile of the displayed maps. Its time traces mark the mapped interval.

Figure 2 shows one paired change in absolute error per child and the distribution by expert rate group, alongside agreement and subgroup means. Its paired classification panel counts children who crossed their age-specific fast-breathing threshold in each direction, stratified by the expert reference classification. Figure 3 includes precision–recall curves and repeat-averaged average precision for the primary video classifier and temporal reference. The calibration curves in Figure 3C and the calibration errors in Table S4 use the same ten probability groups in each repeat. A paired AUC comparison distinguishes comparisons between any two children in the pooled facility holdout from comparisons restricted to the same held-out facility. The precision–recall baseline is the observed fraction of children with recorded difficult breathing (67/332). The renderer writes a private per-case cross-check and an aggregate subgroup table for Figure 4. The release contains program code and the [Figure 4 subgroup table](../results/revised/figure4_subgroups.csv). The real-footage panels can be rendered locally with the authorised source videos. [Dataset and participant consent](https://link.springer.com/article/10.1186/s13104-026-07677-x) · [Video source and licence](https://data.mendeley.com/datasets/72dd3rkttf/2)

```sh
python scripts/run_pipeline.py --stage revised-figures
# To reproduce the manuscript typography with locally licensed Calibri:
python scripts/run_pipeline.py --stage revised-figures --font-dir /path/to/calibri
```

The renderer uses Calibri when available. On systems without Calibri it uses an installed substitute; data and calculated plots remain the same.
