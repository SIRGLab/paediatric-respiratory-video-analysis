# Study data

The study uses the Mendeley Data version 2 deposit of *Video Dataset for Respiratory Rate Counting in Children*. It supplies the original Stata table and 332 recordings. The earlier version 1 bulk package contains 331 recordings. [Version 2 source](https://doi.org/10.17632/72dd3rkttf.2)

Place the unmodified Stata table and MP4 files under `respiratory_distress/` in this checkout. The source filenames must match the Stata `filename` field. The pipeline verifies the identifier-to-video mapping, the 332 unique videos and their source hashes. Each child contributes one video. Original ordering of Stata records and the versioned random seeds determine the analysis partitions. The historical temporal comparator uses the recovered integer training permutations in `config/inner-training-order.json`.

| Location | Contents |
| --- | --- |
| `respiratory_distress/` | Authorised local version 2 source |
| `data/derived/` | Generated cohort, numerical features and partitions |
| `artifacts/features/` | Per-video feature caches |
| `outputs/` | Generated predictions, models, figures and aggregate results |

The provider observation `diff_breath_observed` is coded 1 for present and 2 for absent and maps to the binary target `wob_binary`. The timing and clinical criteria used by the provider are unspecified. The expert video-panel respiratory count is `respiratory_rate`. The age-specific cutoffs for fast breathing are ≥60 breaths/min below two months, ≥50 at 2–11 months and ≥40 at 12–59 months. The separate history-assisted analysis also uses `diff_breath_history`.

The primary and comparator models, age sensitivity and figures can all be reconstructed with the video deposit, its clinical table and pretrained model weights. The repository distributes code and aggregate outputs. Original recordings, frames, individual predictions, identifiers, clinical records, feature caches and fitted models stay in local research storage. Follow the source licence and consent restrictions when using recordings or illustrations. [Source deposit](https://data.mendeley.com/datasets/72dd3rkttf/2) · [Source study](https://link.springer.com/article/10.1186/s13104-026-07677-x)
