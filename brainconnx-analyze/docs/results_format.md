# Results format (interface ③) — what every analysis writes

**Schema 1. It may change before 1.0.** Additions are additive: a new key or
column leaves `schema_version` at `"1"`, and artifacts written before an addition
read unchanged.

Every runner writes **one self-contained folder per run** under the
`results_root` you pass: Parquet tables plus a `manifest.json`. Figures (§3.8)
and the FC–EC comparison (§3.11) are **replays** of that folder. They never
recompute a statistic and never reopen the input bundle. The folder carries
everything they need, including the `feature_meta` echo, the ROI names and the
settings. Read a run back with:

```python
from bcx_analyze.core.results import read_results
res = read_results("results/<run_id>")
res.manifest, res.blocks["ec_offdiag"].features, res.path
```

`read_results` dispatches on `manifest["analysis"]`. It refuses an `analysis`
label it does not know (the eight below) and a `schema_version` other than `"1"`,
naming what it found. A manifest without `analysis` reads as
`mass_univariate_2group` and one without `schema_version` as version 1 (folders
written by early builds). `write_results` checks every table against its pinned
columns before writing, so a malformed table cannot be persisted. Extra columns
are allowed. A write that fails part-way leaves no run folder.

**`manifest.json` is strict JSON.** Every NaN or ±inf in the manifest, at any
depth, is written as `null` (bare `NaN` / `Infinity` tokens are not JSON, and
strict parsers such as R's `jsonlite` refuse the whole file). Read a `null`
number as NaN. The Parquet tables keep NaN as NaN.

**NaN in a p column means "not tested".** A feature or outcome whose statistic is
NaN (e.g. a connection with zero variance, a constant outcome) has NaN in every
p column, never the smallest p; it is not counted in the BH correction's number
of tests and takes no part in a max-statistic (FWER / family) null, so every
other p is what it would be without it. NaN round-trips through
`write_results` / `read_results` unchanged.

The section numbers (§3.1–§3.13) are the ones the code cites as "results format
§3.x" / "interface ③ §3.x".

> **Person-level content.** Results folders can hold per-subject rows or ids.
> Keep them under your results root and out of anything you share or publish.
> The person-level parts are marked **[person-level]** below: the clustering
> `assignments` / `consensus` tables, PLSC `scores_`, cross-validated
> regression `predictions_` (and the `predicted_observed` figure drawn from it),
> and the manifest's subject lists (`exclusion_report`,
> `dropped`, `retained`, `outcome.dropped`, the clustering `dropped` / `sample`).

## Common to every manifest

| Key | Meaning |
|---|---|
| `schema_version` | `"1"`; stamped by the writer, a caller cannot supply it |
| `analysis` | the artifact type: `mass_univariate_2group`, `classification_2group`, `nbs_2group`, `classification_tuning`, `clustering`, `plsc`, `regression_continuous`, `regression_cv` |
| `created`, `run_id` | UTC creation time; the folder name (default `<prefix>_<UTC date>T<time>_<microseconds>Z`, e.g. `mu_20261204T091512_048213Z`; a run never writes into an existing folder). A `run_id` you pass must be one plain folder name: not empty, `.` or `..`, no `/` or `\`, not an absolute path |
| `roi_set_label`, `blocks`, `per_block` | what was analysed; per-block N (`n_subjects`, `n_samples`) and P (`n_features`) |
| `settings_echo` | the full settings used, for replay |
| `source_bundles` | the input bundles' meta, echoed (ROI names, grouping, outcome split), keyed by `folder_labels` (default `"0"` / `"1"`: the first and second folder) |
| `covariates`, `confound_adjustment` | the confound columns, and how they were removed (`null` when unadjusted) |
| `components`, `motion_covariate`, `motion_adjusted` | the component check-boxes and the motion record (design note D32) |
| **`code`** | **which code wrote the run** (below) |

**`code` (design note D34).** Stamped by the writer itself on every manifest; a
caller cannot supply it:

```json
"code": {"package": "brainconnx-analyze", "version": "0.1.0",
         "commit": "<40-char git sha>" | null, "dirty": true | false | null,
         "source": "git" | "install" | "no-git"}
```

`source = "git"`: run from a git checkout of the package. `dirty` means
uncommitted changes in the code tree (documentation edits never count).
`"install"`: installed from a git URL; the commit is read from the installer's
record and `dirty` is false. `"no-git"`: neither; `commit` and `dirty` are null.
The clustering sidecar (§3.9) and the FC–EC `summary.json` (§3.11) carry the
same key. Runs written before the package was renamed say
`"package": "ec-analysis"`; they read unchanged.

## 3.1 Layout

```
<results_root>/<run_id>/
  manifest.json
  <table>_<block>.parquet      # one set of tables per analysed feature block
  figures/                     # written later by render_run (§3.8)
  fc_ec_comparison/            # written later by compare_fc_ec (§3.11)
```

One set of tables per **feature block**, never pooled (design note D14). The
blocks: `ec_offdiag` (EC between ROIs), `ec_self` (EC self-connections), `fc`,
the pair blocks `ec_asym` / `ec_sym` (D15), and on grouped bundles
`ec_within`, `fc_within` and `ec_self_group` (D13, D32). `feature_id` is the
row key: `src->tgt` for a directed connection, `a<>b` for an unordered pair
(`a` before `b` in `roi_names`), `G->G` for a group's diagonal. Every
per-feature table echoes `roi_source`, `roi_target` and `is_diagonal`, so
figures can project results back onto the matrix (D23).

## 3.2 Mass-univariate `features_<block>.parquet`

One row per feature (`run_mass_univariate`, `analysis = "mass_univariate_2group"`).

| Column | Meaning |
|---|---|
| `feature_id` | row key |
| `roi_source`, `roi_target`, `is_diagonal` | `feature_meta` echo |
| `n_used` | subjects contributing |
| `mean_diff`, `mean_diff_ci_low`, `mean_diff_ci_high` | mean(high − low) and its 95% CI (paired: per-subject differences) |
| `t`, `df` | paired t, or Welch t when unpaired |
| `cohens_d` | paired dz, or pooled-SD d when unpaired |
| `p_unc` | uncorrected p |
| `p_fdr` | Benjamini–Hochberg within the block |
| `p_perm` | per-feature permutation p (subject-grouped permutations) |
| `p_perm_fwer` | family-wise p from the max-\|t\| null (≥ `p_perm`) |
| `reliability_icc_c` | split-half ICC_c, computed within each condition and averaged (D8, D25) |
| `disattenuation_ceiling` | √max(`reliability_icc_c`, 0): the bound reliability puts on an observable effect standardised by the between-subject SD; beside a paired dz it is descriptive (D25) |

`reliability_icc_c` is a consistency ICC(3,1) across subjects, stepped up to
full-session length by Spearman–Brown (`2·r/(1+r)`), with no null subtracted.
A block without split halves has NaN in both reliability columns (the manifest
lists the folder under `exclusion_report.<block>.no_split_halves`). When one
condition has fewer than two subjects with usable split halves, the value is the
other condition's alone and `per_block.<block>.reliability_note` says so. A raw
ICC below −1/3 gives a value below −1 (a known limitation of 0.1.0, as in
pipeline 1); the ceiling clips it to 0.

Both reliability columns are computed on the **unadjusted** split halves: with
covariates, `t`, `cohens_d` and the p values come from the adjusted X, while
`reliability_icc_c` and `disattenuation_ceiling` describe the measure before
adjustment.

## 3.3 Mass-univariate `permnull_<block>.parquet`

`perm` (0 … n_perm−1) and `max_abs_t` (the largest |t| over the block's features
on that permutation): the FWER null. The full permutations × features null is
not stored; per-feature significance is already in `p_perm`.

## 3.4 Mass-univariate `manifest.json`

Adds `design` (`paired` / `unpaired`, detected from the subject ids), `test`,
`primary_block`, `comparison_block`, `n_permutations`, `mcc` (`fdr`:
Benjamini–Hochberg, `fwer`: permutation max-t), `reliability_criterion`
(`"icc_c"`), `exclusion_report` **[person-level]** (per block: `unusable_0` /
`unusable_1`, who was excluded by QC inclusion in the first / second folder;
`only_in_0` / `only_in_1`, subjects present in one folder but not the other;
`no_split_halves`, the folder labels without split halves for the block; a
manifest written before 0.1.0 has `_low` / `_high` for `_0` / `_1`, and
`exclusion_field` reads both),
`ec_symmetry` (per folder, the mean / median per-subject correlation between the
EC matrix's upper and lower triangles; read pair blocks against it, D15) and
`fc_ec_comparison` (whether §3.11 ran). Confounds, if any, are removed from each
block's X by OLS **once, before the test** (`"ols_residualization_pre_test"`;
D6). There is no automatic adjusted-and-unadjusted double run: run twice.

## 3.5 Classification

`run_classification`, `analysis = "classification_2group"`.

| Table | Rows | Columns |
|---|---|---|
| `cv_folds_<block>` | one per CV fold | `fold_id, n_train, n_test, n_selected, acc, sensitivity, specificity, bac, auc` |
| `permnull_<block>` | one per permutation | `perm, bac, auc` (pooled out-of-fold, whole CV re-run) |
| `features_<block>` | one per feature | meta echo, `selection_frequency` (share of folds the feature survived the filter), `mean_coef` (fold-mean coefficient where selected, else NaN) |

The manifest adds `model`, `cv` (`n_splits`, grouping by subject),
`reliability_criterion` (`"sem_rel"`, the default from 0.1.0, or `"sem"`, which
reproduces earlier runs; analyses.md, Screening criteria), `per_block.<block>.n_selected`,
`pooled_metrics` (per block: acc, sensitivity, specificity, bac, auc pooled over
the out-of-fold predictions; class 1 = the second folder = positive) and `p_perm`
(per block: `bac`, `auc`; add-one `(1 + #{null ≥ observed}) / (n_perm + 1)`).
Confounds are removed **in fold** (`"ols_residualization_in_fold"`).

## 3.6 NBS

`run_nbs`, `analysis = "nbs_2group"`. Between-ROI blocks only (`ec_offdiag`,
`fc`, `ec_asym`, `ec_sym`).

| Table | Rows | Columns |
|---|---|---|
| `components_<block>` | one per observed component, largest first | `component_id, n_edges, n_nodes, extent, intensity, statistic, p_fwer` |
| `permnull_<block>` | one per permutation | `perm, max_stat` (largest component statistic; 0 when nothing passed) |
| `edges_<block>` | one per edge | `roi_source, roi_target, t, suprathreshold, component_id` (−1 = none) |

The manifest adds `test`, `threshold_t` (the resolved threshold; pass it back to
reproduce the run), `threshold_p`, `df`, `threshold_by_block`, `tail`, `rule`,
`statistic`, `mcc` (`"nbs_max_component"`), `significance_alpha` and per block
`n_nodes, n_suprathreshold, n_components, n_significant_components`.
The top-level `threshold_t` and `df` are the **lead block's**: `ec_offdiag` when it
ran, else the first block. Blocks can differ in N (D14) and so in df; with
`threshold_p`, each block's own threshold and df are in
`threshold_by_block.<block>`, which is the one to read for any other block.
`threshold_p` is `0.001` when no threshold was given and `null` when
`threshold_t` was.

## 3.7 Classification tuning

`run_classification_tuning`, `analysis = "classification_tuning"`.

| Table | Rows | Columns |
|---|---|---|
| `sweep_<block>` | one per (`top_k`, `C`) grid point | `top_k, C, n_selected_mean, acc, sensitivity, specificity, bac, auc, bac_fold_mean, bac_fold_sd, n_folds` |
| `nested_folds_<block>` | one per outer fold | `fold_id, n_train, n_test, chosen_top_k, chosen_C, inner_bac, n_selected, acc, sensitivity, specificity, bac, auc` |

The sweep's best row (`sweep_best`) is **optimistic**: it was chosen by looking
at the test folds. `nested_pooled` is the honest accuracy of the tuned procedure.
`nested_choices` counts how often each setting was chosen, and
`reference_fixed` is the sweep row at the original placeholder
(`top_k = min(500, P)`, `C = 1.0`), not at the current classification defaults
(`top_k = 5000`, `C = 0.001`, which the default grid does not contain). The
manifest echoes `reliability_criterion` as for classification. The nested path carries **no permutation p**
(`permutation: null`). For a p, run `run_classification` at the chosen setting.

## 3.8 Figures

`render_run(results_dir, out_dir=None, fmt="png", grouping=None, order=None, dpi=150, bsr_threshold=2.58)`
replays a run into
`<results_dir>/figures/<analysis>__<block>__<figure>.<fmt>` and returns the
paths. `connectivity.viz.FIGURES` is the registry. A block is offered only the
figures its tables can draw.

| `analysis` | figures |
|---|---|
| `mass_univariate_2group` | `matrix_t_fdr`, `matrix_t_fwer` (between blocks), `direction_pairs` (`ec_asym` with `ec_offdiag` in the same run), `within_bars` (diagonal blocks), `reliability_effect`, `null_max_abs_t` |
| `classification_2group` | `cv_folds`, `null_bac_auc`, `coef_matrix` (between blocks), `coef_bars` (diagonal blocks) |
| `nbs_2group` | `component_top`, `null_max_stat` |
| `classification_tuning` | `tuning_curve` |
| `plsc` | `bsr_matrix`, `bsr_bars`, `design_scores`, `null_singular_value` |
| `regression_continuous` | `matrix_t_fdr`, `matrix_t_fwer`, `partial_r_bars`, `reliability_effect`, `null_max_abs_t`, one family null per family |
| `regression_cv` | `r2_repeats`, `null_r2_mean`, `predicted_observed` **[person-level]**, `pattern_matrix_<outcome>` (between blocks), `pattern_bars_<outcome>` (diagonal blocks) |

Clustering has no figures yet.

**`reliability_effect`** draws |effect| against `reliability_icc_c` with the
`sqrt(ICC)` ceiling. On a paired mass-univariate run the title says the ceiling
is descriptive there: a paired d (mean difference / SD of the differences) is
not bounded by it the way a between-subject-SD effect is (D25).

**Cross-validated regression figures.** `r2_repeats`: each repeat's
out-of-fold `r2` per outcome, the mean over repeats (the statistic) and 0
marked. `null_r2_mean`: the permutation null of `r2_mean` per outcome with the
observed value and `p_perm` (and `p_perm_family` for a family). `predicted_observed`:
`y_pred` against `y_target`, pooled over the repeats, with the identity line and
the mean-over-repeats r and R² in each panel's title; it is drawn from
`predictions_`, so it is person-level and is skipped (with a warning) when that
table has no rows. The pattern figures draw the Haufe pattern with opacity =
`selection_frequency`, one file per outcome (characters outside
`[A-Za-z0-9._-]` in the outcome name become `-`), titled "descriptive — no p
values". Their ROIs come from the features' own `feature_meta` (`roi_source`,
`roi_target`, `is_diagonal`), since the run has no source bundle; features
without ROI geometry (the default `feature_meta` of a derived feature) get no
pattern figure.

**Conventions (design note D30).**
- Rows are **targets**, columns **sources** (the bundle's `A(i, j)`).
- Signed values use a diverging map centred at zero.
- Non-significant cells are grey; a missing feature is white. A PLSC feature
  whose BSR is NaN (bootstrap SE NaN or 0, e.g. `n_bootstraps=0`) is grey in
  `bsr_matrix` and marked "×" on the zero line in `bsr_bars`.
- ROI tick labels appear up to 40 ROIs. Above that, pass a group file
  (`grouping=`) for a colour strip and group ordering.
- Self-connection blocks are drawn as bars, never as matrices.
- Classification opacity is the selection frequency.
- `ec_asym` is drawn as the full antisymmetric matrix in the directed
  orientation.

## 3.9 Clustering

`run_clustering(table, inputs, *, k, ...)`, `analysis = "clustering"`.
Subject-level: one set of tables per run, no block suffix.

| Table | Contents |
|---|---|
| `assignments.parquet` **[person-level]** | `subject_id, cluster, silhouette_sample`, one row per retained subject |
| `sweep.parquet` | per K: `k, silhouette, inertia, ari_mean, ari_sd, consensus_mean` |
| `consensus.parquet` **[person-level]** | the chosen K's subjects × subjects co-assignment fractions |

Cluster 0 has the lowest centre summed over the z-scored inputs. That means
"low" only when every input points the same way; with a reversed input (high =
better) the id order carries no severity meaning, so name the clusters from the
per-cluster means (`cluster_means`; the manifest's `cluster_order` says so). The
`inertia` (and the z-unit centres) depend on the z-score's `ddof = 1`; the
partition, silhouette and stability numbers do not. The manifest
holds the inputs, K, the sample (`all` or `restricted`), the drops, the cluster
sizes, the per-cluster means in original units, the stability numbers and
`barred`. With `write_table=<path>` the input table is written unchanged plus a
`cluster` column, with a **sidecar** `<path>.clustering.json`. Whenever that
table is passed as a path, the sidecar bars the clustering inputs (and
`extra_barred`) from later use as an outcome or confound (design note D3).

## 3.10 PLS correlation

`run_plsc`, `analysis = "plsc"`, `mode` = `task` or `behavioural`.

| Table | Columns |
|---|---|
| `lvs_<block>` | `lv, singular_value, pct_covariance, p_perm` |
| `saliences_<block>` (long) | `feature_id, lv, roi_source, roi_target, is_diagonal, salience, bsr, boot_se, reliability_icc_c` |
| `scores_<block>` (long) **[person-level]** | `row, subject_id, condition, lv, brain_score` |
| `design_<block>` | task: `lv, condition, n_rows, design_salience, design_score, ci_lo, ci_hi`; behavioural: `lv, stratum, y_column, n_rows, behaviour_salience, lv_corr, ci_lo, ci_hi` |
| `permnull_<block>` (long) | `perm, lv, singular_value` |

`lv` counts from 1. Task mode with two conditions has exactly one LV. The `fc`
block is folded to one `a<>b` column per pair (`per_block.fc_deduplicated`). The
manifest echoes the mode, the design, `behav_x`, `y_columns`, the
permutation / bootstrap methods and, for behavioural mode, the per-block
listwise drops **[person-level]**. `covariates_cancelled_by_difference` lists,
for behavioural mode with `behav_x = "difference"` and covariates, the
covariates equal across every subject's two sessions (e.g. age, sex): they
cancel exactly in the second − first difference, so the difference is **not**
adjusted for them (a `DifferenceCovariateWarning` names them). An empty list means
every covariate varies between sessions; `null` when not applicable.

## 3.11 FC–EC comparison

`compare_fc_ec(results_dir)` replays a mass-univariate, classification, PLSC or
continuous-regression run (or set the runner flag `fc_ec_comparison=True`) into
`<run>/fc_ec_comparison/`:

```
summary.json
aligned__<ec_block>__<fc_block>__<join>.parquet
scatter__… / ceiling__… / reliability_bars__….png
```

Pairings: `ec_offdiag ↔ fc` on a **directed** join (each FC value appears for
both directions) and on **unique pairs**, `ec_sym ↔ fc` per pair, and
`ec_within ↔ fc_within` per group. `ec_asym` is reported as EC-only. For each
pairing `summary.json` gives:
- **agreement**: Pearson, Spearman and sign agreement of the effects;
- **overlap** of the significant sets: counts, Jaccard, the overlap expected by
  chance, odds ratio, hypergeometric p;
- **reliability contrast**: median ICC, ceiling and |effect| per side, and the
  observed EC/FC effect ratio beside the ratio reliability alone predicts.

## 3.12 Continuous regression

`run_regression` (a bundle) or `run_regression_features` (per-subject features
you derive yourself), `analysis = "regression_continuous"`.

| Table | Contents |
|---|---|
| `features_<block>` | meta echo, `n_used, b, t, df, partial_r, p_unc, p_fdr, p_perm, p_perm_fdr, p_perm_fwer, reliability_icc_c, disattenuation_ceiling` (+ `se`) |
| `permnull_<block>` | `perm, max_abs_t` |
| `families.parquet` | only with `settings.families`: `family, block, feature_id, t, partial_r, p_perm, p_perm_fdr_family, p_perm_fwer_family` + echoes |
| `permnull_family_<name>` | `perm, max_abs_t` per family |

The model per feature is OLS `feature ~ 1 + outcome + covariates` (the full
model, `confound_adjustment = "full_model_ols"`). `partial_r = t / √(t² + df)`.
p values come from Freedman–Lane permutations with one row order shared by
every feature. **The primary per-block significance is `p_perm_fdr`.** `fc` is
folded to one column per pair. The manifest adds `outcome` (column and summary
stats), `method` (`"freedman_lane"`), `schedule`, `mcc`, `families`,
`family_summary`, and per block `dropped` / `retained` **[person-level]**,
`n_degenerate` and `schedule_hash`. `family_summary.<name>.n_tests` is the
number of tests the family's BH correction counted: its features with a finite
`p_perm` (a degenerate feature, NaN p, is listed in `families.parquet` but not
counted). Derived-feature runs add
`derived_features: true`, `definitions` and `qc_inclusion`. Their
bundle-dependent keys are null.

## 3.13 Cross-validated regression

`run_cv_regression_features`, `analysis = "regression_cv"`.

| Table | Rows | Columns |
|---|---|---|
| `cv_metrics_<block>` | (outcome, repeat) | `outcome, repeat, n, r2, r, mae` |
| `cv_summary_<block>` | outcome | `outcome, n_repeats, r2_mean, r2_sd, r_mean, mae_mean, p_perm, p_perm_family` |
| `cv_folds_<block>` | (outcome, repeat, outer fold) | `outcome, repeat, fold_id, n_train, n_test, chosen_alpha, chosen_top_k, n_selected, penalty, inner_mse` |
| `permnull_<block>` (long) | (permutation, outcome) | `perm, outcome, r2_mean` |
| `features_<block>` (long) | (feature, outcome) | `feature_id, outcome, roi_source, roi_target, is_diagonal, mean_weight, haufe_pattern, selection_frequency, reliability_icc_c`: **descriptive, no p values** |
| `predictions_<block>` **[person-level]** | (outcome, repeat, person) | `subject_id, outcome, repeat, fold_id, y_target, y_pred, y_train_mean` |

`r2 = 1 − Σ(y − ŷ)² / Σ(y − ȳ_train)²`, where ȳ_train is the training-fold mean
of the fold that held the person out. 0 means "no better than guessing the
training mean"; negative means worse. The test statistic is `r2_mean` (over
repeats). `p_perm_family` uses the per-permutation maximum over the outcomes.
The manifest records every seed (`seeds`: one fold seed per repeat, the
permutation seed), the grids, the screening (with
`screening_reliability_criterion`, `"sem_rel"` (the default) or `"sem"`, under
reliability screening; else null), the chosen settings per fold,
`summary`, `adjust_outcome` / `outcome_adjustment`, `permutation_null` and per
block `dropped` / `retained` **[person-level]**.
