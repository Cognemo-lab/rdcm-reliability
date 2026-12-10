# brainconnx-analyze

**Reliability-aware group analysis of effective-connectivity matrices.**
Part of **brainconnx**: pipeline 1, **brainconnx-estimate** (MATLAB), estimates
whole-brain effective connectivity (EC) with regression DCM and scores its
split-half reliability. Pipeline 2, **brainconnx-analyze** (this Python package),
runs the group statistics and machine learning on what pipeline 1 exports.

> Status: 0.1.0, the first public release (alpha). The on-disk formats are
> versioned ("format 1", "schema 1") and may change before 1.0.

## What it is

- A set of **analysis runners** over subjects × connections tables: two-group
  mass-univariate tests, the Network-Based Statistic, classification (with
  tuning), PLS correlation, continuous regression (in sample and
  cross-validated), subject clustering, an FC–EC comparison, and figures.
- **Reliability-aware throughout.** Every per-connection effect is reported with
  its split-half reliability and the ceiling that reliability puts on an
  observable effect. ML feature selection uses reliability computed **inside**
  each training fold.
- **Leakage-safe by construction.** Cross-validation groups by subject. Every
  data-driven step (confound removal, scaling, reliability filtering, tuning) is
  refitted on training rows only. Permutation tests re-run the whole pipeline.
- **Replayable.** Each run writes a self-contained results folder (Parquet
  tables + a JSON manifest that records the settings and the exact code
  version). Figures and comparisons are redrawn from that folder and never
  recompute a statistic.

## What it is not

- It does not estimate connectivity. That is pipeline 1 (MATLAB, TAPAS rDCM).
  This package starts from pipeline 1's exported bundle.
- It is not a preprocessing or time-series tool. The unit of analysis is one
  connectivity matrix per subject and session.
- It is not a GUI (yet). Analyses are Python calls or scripts.
- It does not build subject tables. You supply one CSV of subject variables
  (confounds, outcomes); imputation and recoding are yours.

## The bcx-1 → bcx-2 handoff

The two pipelines couple **only through files on disk**, never live interop.
For each ROI set, pipeline 1 writes an `export/` folder:

```
export/
  ec_<label>.parquet   fc_<label>.parquet          # full-session EC / FC, subjects × connections
  a1_<label>.parquet   a2_<label>.parquet          # split-half EC
  fc1_<label>.parquet  fc2_<label>.parquet         # split-half FC
  qc_metrics_<label>.csv                           # per-subject QC: tiers, inclusion flags
  <label>_meta.json                                # ROI names, conventions, format_version
  ec_<label>_labels.csv                            # human-readable connection labels
```

This package reads that folder ([bundle_format.md](docs/bundle_format.md)) and writes
results folders ([results_format.md](docs/results_format.md)). One pipeline-1 output
folder is one QC cohort. A two-condition study is two folders (paired when the
subjects overlap). A single-cohort study is one folder whose groups or outcome
come from your subject table.

## Install

Python ≥ 3.12. Install from a release tag of the public repository; the
lines below install `v0.1.0` (releases are listed in [CHANGELOG.md](../CHANGELOG.md)).

With [uv](https://docs.astral.sh/uv/):

```bash
uv add "brainconnx-analyze @ git+https://github.com/Cognemo-lab/rdcm-reliability@v0.1.0#subdirectory=brainconnx-analyze"
```

With pip:

```bash
pip install "brainconnx-analyze @ git+https://github.com/Cognemo-lab/rdcm-reliability@v0.1.0#subdirectory=brainconnx-analyze"
```

The import name is `bcx_analyze`. A git install records its commit, so every
results manifest names the exact code that wrote it (design note D34).

## Quick start

A runnable version that first writes a synthetic bundle is
[quickstart.py](docs/quickstart.py) (`uv run python docs/quickstart.py`). On your own
data:

```python
from bcx_analyze.connectivity import (
    ClassificationSettings, MassUnivSettings, load_roi_set,
    render_run, run_classification, run_mass_univariate,
)

first = load_roi_set("path/to/condition_A_output", "whole_brain")    # folder with export/
second = load_roi_set("path/to/condition_B_output", "whole_brain")

mu = run_mass_univariate(first, second, "whole_brain",
                         settings=MassUnivSettings(blocks=("ec_offdiag", "fc")),
                         results_root="path/to/results", folder_labels=("A", "B"))
clf = run_classification(first, second, "whole_brain",
                         settings=ClassificationSettings(blocks=("ec_offdiag",)),
                         results_root="path/to/results", folder_labels=("A", "B"))

print(mu.path, clf.manifest["pooled_metrics"])
render_run(mu.path)                     # figures into <run>/figures/
```

The two folders are condition 0 and condition 1, in that order (`bundle_0`,
`bundle_1`); every two-group effect is the second minus the first. `folder_labels`
names them in the outputs (default `("0", "1")`).

Same subjects in both folders gives a paired design; disjoint subjects give an
unpaired one. Nothing has to be configured. The rule (design note D24): the design
is **paired as soon as the two folders share any subject id**, and every subject
that is not in both folders is then dropped (a warning gives the counts; the ids
are in the manifest's `exclusion_report`). Two separate cohorts must therefore not
reuse the same ids, or their subjects would be paired person to stranger.

Add covariates with
`settings=...(covariates=("age", "fd_mean"), motion_covariate="fd_mean")` and
`covariates_table="subjects.csv"`. A per-session covariate table is keyed by
`condition`, whose values must equal `folder_labels`; a table written for the
names before 0.1.0 (`low` / `high`) keeps working with `folder_labels=("low", "high")`.

## Where each analysis is documented

| Analysis | Runner | Guide | Output |
|---|---|---|---|
| Two-group mass-univariate | `run_mass_univariate` | [analyses.md](docs/analyses.md#mass-univariate) | [§3.1–§3.4](docs/results_format.md#31-layout) |
| Network-Based Statistic | `run_nbs` | [analyses.md](docs/analyses.md#network-based-statistic) | [§3.6](docs/results_format.md#36-nbs) |
| Classification | `run_classification` | [analyses.md](docs/analyses.md#classification) | [§3.5](docs/results_format.md#35-classification) |
| Classification tuning | `run_classification_tuning` | [analyses.md](docs/analyses.md#classification-tuning) | [§3.7](docs/results_format.md#37-classification-tuning) |
| Subject clustering | `run_clustering` | [analyses.md](docs/analyses.md#subject-clustering) | [§3.9](docs/results_format.md#39-clustering) |
| PLS correlation | `run_plsc` | [analyses.md](docs/analyses.md#pls-correlation) | [§3.10](docs/results_format.md#310-pls-correlation) |
| Continuous regression | `run_regression`, `run_regression_features` | [analyses.md](docs/analyses.md#continuous-regression) | [§3.12](docs/results_format.md#312-continuous-regression) |
| Cross-validated regression | `run_cv_regression_features` | [analyses.md](docs/analyses.md#cross-validated-regression) | [§3.13](docs/results_format.md#313-cross-validated-regression) |
| FC–EC comparison | `compare_fc_ec` | [analyses.md](docs/analyses.md#fcec-comparison) | [§3.11](docs/results_format.md#311-fcec-comparison) |
| Figures | `render_run` | [analyses.md](docs/analyses.md#figures) | [§3.8](docs/results_format.md#38-figures) |

The design decisions the code refers to (D1–D35) are in
[design_notes.md](docs/design_notes.md).

## Development

Managed with [uv](https://docs.astral.sh/uv/). From a clone of the repository:

```bash
cd brainconnx-analyze
uv sync                 # create the environment from uv.lock
uv run pytest           # run the tests
```

Layout:

- `src/bcx_analyze/connectivity/` — the connectivity adapter: bundle loader,
  feature assembly, back-projection onto the matrix, the analysis runners and
  the figures.
- `src/bcx_analyze/core/` — the generic, feature-type-agnostic harness
  (`AnalysisDataset`, CV, transformers, models, confound residualisation,
  reliability, permutation, regression, PLSC, clustering, metrics, the results
  format).

## Known limitations in 0.1.0

- `reliability_icc_c` is the Spearman–Brown step-up of the raw ICC(3,1),
  `2·raw / (1 + raw)`, as in pipeline 1. A raw ICC below −1/3 gives a value below
  −1 (and a raw ICC of −1 gives −∞). Such values appear in the reported
  `reliability_icc_c` column; the `disattenuation_ceiling` clips them to 0. Both
  pipelines are fixed together after 0.1.0 (it changes reliability values).
- With covariates, an **unpaired** two-group run residualises on `[1, C]` without
  the group, so a covariate that differs between the groups also removes part of
  the group effect (design note D6, caveat c). Run adjusted and unadjusted side by
  side. Fitting `[1, group, C]` for mass-univariate and NBS comes after 0.1.0.
- Reliability and the disattenuation ceiling use the **unadjusted** split halves,
  also in a covariate-adjusted run ([results_format.md](docs/results_format.md)).

## How to cite

Cite brainconnx with the metadata in [CITATION.cff](../CITATION.cff) at the
repository root, and also cite the TAPAS rDCM papers it lists, which pipeline 1
builds on. Each GitHub release of brainconnx is archived on Zenodo, which gives
it a DOI (shown on the release's Zenodo record); CITATION.cff carries the DOI
from the next release.

## Licence

GNU General Public License v3.0 or later (`GPL-3.0-or-later`); see [LICENSE](LICENSE).
