# Analyses — what each runner answers, how to call it, how to read it

All runners live in `bcx_analyze.connectivity`.
Each takes loaded bundles ([bundle_format.md](bundle_format.md)) and settings,
and writes one results folder ([results_format.md](results_format.md)). D-numbers
refer to [design_notes.md](design_notes.md).

## Common ground

**Designs are detected, not configured.** The two-group runners take two
bundles (`bundle_0`, `bundle_1`) and `folder_labels`. The first folder is
condition 0 (`y = 0`), the second condition 1 (`y = 1`), and every effect is the
second minus the first. `folder_labels` names them in the outputs (default
`("0", "1")`).
- **Paired** (the same subjects in both folders): paired t, leave-one-subject-out
  CV, within-subject label swaps. The design is paired as soon as the folders
  share **any** subject id (D24); every subject not in both folders is then
  dropped, with a warning giving the counts (the ids are in the manifest's
  `exclusion_report`). Two separate cohorts must not reuse ids, or they are
  paired person to stranger.
- **Unpaired** (disjoint subjects): Welch t, stratified grouped 5-fold CV,
  subject-level label shuffles.
- **Single cohort:** split one bundle on a binary subject-table column with
  `split_by_outcome` (bundle format §1.10). The result is unpaired.

**Feature blocks.** Name them with `settings.blocks`, or tick **components**
with `settings.components` (D32):

| Component | Blocks (ROI level) | Blocks (grouped bundle, D13) |
|---|---|---|
| `ec_offdiag`: EC between ROIs | `ec_offdiag` [+ `ec_asym`, `ec_sym`] | `ec_offdiag` [+ pairs], `ec_within` |
| `ec_self`: EC self-connections | `ec_self` | `ec_self_group` |
| `fc` | `fc` | `fc`, `fc_within` |

The bracketed pair blocks `ec_asym` / `ec_sym` (D15) are **never** added by
ticking a component: name them in `settings.blocks` (with `components` unset, or
with `ec_offdiag` ticked). A misspelt block name is refused with the list of
known blocks.

Each block is analysed separately, with its own QC inclusion, N and tables
(D14). Ticking several components is just a batch. The default without either
setting is `("ec_offdiag", "fc")` (PLSC: `("ec_offdiag", "ec_self", "fc")`).
A folder without the block's split halves (`a1` / `a2`, or `fc1` / `fc2` for FC)
gives the block no reliability: the runner warns and the manifest lists the
folder under `exclusion_report.<block>.no_split_halves`.

**Covariates (D6)** come from a subject table (`covariates_table`, bundle format
§1.8) via `settings.covariates`. They are never fitted with the outcome. The
two-group tests remove them from X once before the test; the ML runners remove
them inside each training fold. Continuous regression puts them in the model.
A per-session table's `condition` values must equal `folder_labels`; a table
keyed `low` / `high` (the names before 0.1.0) works with
`folder_labels=("low", "high")`. The fit needs more rows than covariates + 1,
else it is refused (an exact fit would wipe every feature to zero).
Reliability and the disattenuation ceiling are computed on the **unadjusted**
split halves, also in an adjusted run.
**Motion** (`settings.motion_covariate`, a column that must also be in
`covariates`) is never a gate. When it is unset, the runner emits one
`MotionWarning` and records `motion_adjusted: false`.

**Seeds.** Every random step (permutations, bootstraps, CV shuffles) is seeded
from `settings.seed` (default 0), so a run is reproducible from its manifest.

## Mass-univariate

**Question:** which connections differ between the two conditions or groups?
`run_mass_univariate(bundle_0, bundle_1, label, settings=MassUnivSettings(...), results_root=...)`

- One t-test per feature (paired or Welch), with Cohen's d and a 95% CI of the
  mean difference.
- Benjamini–Hochberg FDR within the block, plus permutation p values: per
  feature, and family-wise from the max-|t| null (subject-grouped
  permutations, D11).
- Per-feature split-half `reliability_icc_c` and its `disattenuation_ceiling`
  (D25).
- **Defaults:** `n_permutations=10000`, `fdr_alpha=0.05`, `seed=0`,
  `reliability_criterion="icc_c"`.
- **Output:** results format §3.2–§3.4. Optional `fc_ec_comparison=True` (§3.11).

**Cautions**
- A null at a low-reliability connection means *unobservable*, not *absent*.
  Read every effect against its ceiling (the `reliability_effect` figure).
- The ceiling `sqrt(ICC_c)` bounds effects standardised by the
  **between-subject SD** (an unpaired d, a correlation). A **paired** run's
  `cohens_d` is the mean difference over the SD of the differences, which the
  ICC does not attenuate that way: beside a paired d the
  `disattenuation_ceiling` column and the `reliability_effect` figure are
  descriptive (the figure says so on a paired run). D25.
- Confound adjustment in a paired design is a sensitivity analysis, not a fix: a
  covariate that changes with the condition also removes true effect. Report
  adjusted beside unadjusted (two runs).
- The same holds for an **unpaired** design (D6, caveat c): the group is not in
  the residualisation design `[1, C]`, so a covariate that differs between the
  groups also removes part of the group effect. Run adjusted and unadjusted side
  by side and read the difference. (Fitting `[1, group, C]` for mass-univariate
  and NBS comes after 0.1.0.)
- `ec_asym` / `ec_sym` (D15) are an orthogonal **decomposition** of the
  between-ROI edges, not independent tests. A one-direction effect δ on `a->b`
  appears as δ in `ec_asym` and δ/2 in `ec_sym`. The sign of `ec_asym` follows
  `roi_names` order and nothing else. Use the `direction_pairs` figure to see
  which direction moved.

## Network-Based Statistic

**Question:** is there a connected subnetwork whose edges differ, controlling
family-wise error at the **component** level? (D17)
`run_nbs(bundle_0, bundle_1, label, settings=NbsSettings(...), ...)`

- Edges are thresholded on the observed t map. Connected components are found,
  and each component's size (`extent`) or summed |t| (`intensity`) is tested
  against the null of the largest component per permutation.
- Directed EC needs a rule: `symmetrise` (classical NBS on the OR-symmetrised
  graph), `weak` or `strong` connected components.
- **Defaults:** `threshold_p=0.001` when no threshold is given; an explicit
  `threshold_t` is used as it is (give one or the other), `tail="both"`,
  `rule="symmetrise"`, `statistic="extent"`, `n_permutations=5000`. Between-ROI
  blocks only. Pair blocks require `symmetrise`.
- **Output:** results format §3.6.

**Cautions**
- NBS licenses "this subnetwork differs", not "this edge differs".
- On `ec_asym` the sign of an edge's t follows `roi_names` order only, so
  `tail="pos"` / `"neg"` pick a direction by ROI order; the runner warns. Use
  `tail="both"`.
- On a small grouped network (few groups) NBS is close to uninformative: almost
  any threshold yields one near-global component.
- At ROI level a diffuse effect also gives a large component that localises
  nothing.
- The result depends on the threshold. If you sweep thresholds, report every
  one.

## Classification

**Question:** can the condition or group be predicted from connectivity in
subjects the model has not seen?
`run_classification(bundle_0, bundle_1, label, settings=ClassificationSettings(...), ...)`

- In-fold pipeline: [confound removal →] `ReliabilityFilter` (keep the `top_k`
  features with the lowest split-half error, by default the SEM relative to the
  feature's size, computed on the training subjects only, D8; see **Screening
  criteria** below) → standardisation → L2 logistic regression (`logreg`) or
  linear SVM (`svm_linear`).
- CV groups by subject (D10). Paired designs use leave-one-subject-out;
  unpaired designs use stratified grouped 5-fold.
- Each class needs at least 2 subjects, or the run is refused with the counts.
  In an unpaired design a class with fewer subjects than `n_splits` gives a
  warning: some test folds then hold one class only. Their sensitivity or
  specificity and AUC are NaN, and their `bac` is just the recall of that class.
  The pooled metrics are unaffected; the per-fold `bac` and its fold mean are
  not balanced accuracies.
- The permutation test re-runs the **whole** CV, filter included, on permuted
  labels (D11).
- **Defaults:** `model="logreg"`, `top_k=5000` (clipped to P), `C=0.001`,
  `standardize=True`, `n_splits=5`, `n_permutations=1000`. These came from one
  diffuse-effect study (D27). Re-tune per dataset (next section).
- **Output:** results format §3.5. Metrics: accuracy, sensitivity, specificity,
  balanced accuracy, AUC (D18), pooled out of fold, plus a per-fold table and
  the permutation p.

**Cautions**
- At small N a CV point estimate is noisy. Read it with its permutation p and
  the per-fold spread (`cv_folds` figure).
- `mean_coef` / `selection_frequency` show which features the model used, not
  their individual significance.

### Screening criteria

The ML runners (classification, tuning, cross-validated regression with
`screening="reliability"`) rank features by `reliability_criterion`. The filter
keeps the **lowest** values, so only an error is accepted; anything else is
refused when the settings are built.

| Criterion | What it is | What it favours |
|---|---|---|
| `"sem_rel"` (default) | SEM divided by the feature's mean magnitude, `mean (|h1| + |h2|) / 2` over the training subjects | features whose halves agree closely **relative to their size** |
| `"sem"` | split-half SEM, `mean|h1 − h2| / √2`, in the feature's raw units | features whose two halves agree closely in absolute terms |

Why two. SEM is in raw units. Within `ec_offdiag` every connection has the same
prior (mean 0), but rDCM pulls each one towards it by a different amount. A
connection the data barely inform is pulled close to 0 in both halves, so its
halves differ little: its SEM is small because the prior holds it, not because
it is measured precisely. `"sem"` cannot tell such a "prior-collapsed"
connection from a precisely measured one, and so favours weak connections.
`"sem_rel"` is scale-free: a connection near 0 with small halves-differences
scores no better than a large one with proportionally small differences. Both
are label-blind and computed on the training rows only. `"icc_c"` is refused
here: it is higher-is-better, and computed on training rows pooled across the
classes it rises with the group difference (D8's leaky option).

**The default is `"sem_rel"`** for every block, in classification, tuning and
cross-validated regression (D8, amended for 0.1.0). rDCM's prior shrinks EC
connections by different amounts, so raw SEM favours prior-collapsed
connections. For FC that reason does not apply and the two screens are close,
so FC users may set `reliability_criterion="sem"`. To reproduce a run made
before 0.1.0, set `reliability_criterion="sem"`.

## Classification tuning

**Question:** which reliability budget (`top_k`) and penalty (`C`) suit this
dataset, and how accurate is the tuned procedure?
`run_classification_tuning(bundle_0, bundle_1, label, settings=TuningSettings(...), ...)`

- An **outer sweep** over the grid gives a diagnostic curve. Its maximum is
  **optimistic**, because it was chosen on the test folds.
- **Nested CV** chooses the grid point on an inner grouped 5-fold inside each
  outer training part. The result is the **honest** accuracy of the tuned
  procedure.
- **Defaults:** `top_k_grid=(25, 50, 100, 250, 500, 1000, 2000, None)`
  (None = all), `C_grid=(0.01, 0.1, 1.0, 10.0)`, `n_splits=5`,
  `n_splits_inner=5`, `select_by="bac"`, `reliability_criterion="sem_rel"`.
- **Output:** results format §3.7.

**Cautions**
- The nested path has no permutation test. Take the modal chosen setting to
  `run_classification` for a p.
- The default grid does **not** contain the classification defaults
  (`top_k=5000`, `C=0.001`, D27): `top_k` 5000 lies between 2000 and "all", and
  0.001 is below the smallest `C`. A default tuning run can neither choose nor
  confirm them; pass your own `top_k_grid` and `C_grid` to include them.
- `reference_fixed` in the manifest is the sweep row at the **old placeholder**
  (`top_k=500`, `C=1.0`), not at the current classification defaults.
- The class-size refusal and warning of Classification apply here too.

## Subject clustering

**Question:** do subjects fall into stable groups on a few subject-table
variables, e.g. clinical domain scores? (D3, exploratory)
`run_clustering(table, inputs, k=..., results_root=..., write_table=...)`

- k-means on the z-scored inputs.
- A sweep over K (silhouette, inertia).
- Per K, a bootstrap stability report: ARI against the full-sample partition,
  and co-assignment consensus.
- `restrict_to=<bundle>` clusters only the imaged subjects. The default
  clusters every table row complete on the inputs.
- **Defaults:** `k_range=(2, 3, 4)`, `n_boot=200`, `n_init=20`, `seed=0`.
- **Output:** results format §3.9, plus (with `write_table`) the clustered
  table and its sidecar.

- Cluster ids ascend with the cluster centre summed over the z-scored inputs,
  so cluster 0 is "lowest". That reads as "low severity" only when every input
  points the same way (all severity scores, high = worse). With a reversed input
  (high = better) the order carries no severity meaning: name the clusters from
  `cluster_means` in the manifest.
- Refused when the retained rows hold no more distinct points than the largest
  K (k-means would leave a cluster empty).

**Cautions**
- A label is only as good as its stability report. A single blob cut in two
  shows low silhouette and an unstable ARI.
- The clustering inputs (and any composite of them, `extra_barred`) are barred
  from later use as an outcome or confound. Feed the written table **as a
  path** to `split_by_outcome` so the sidecar enforces this.

## PLS correlation

**Question:** which pattern of connectivity covaries with the design (task
PLS) or with behavioural measures (behavioural PLS)? (D2)
`run_plsc(bundle_0, bundle_1 | None, label, settings=PlscSettings(mode=...), subject_table=..., ...)`

- **Task mode:** a mean-centred PLS of the two conditions (one latent variable
  for two conditions).
- **Behavioural mode:** correlations of X with `y_columns`, per stratum. X is
  one bundle, one named folder (`behav_x`), or the paired difference
  (`behav_x="difference"`).
- With `behav_x="difference"`, covariates are removed from the two sessions
  before differencing. A covariate equal in both sessions of every subject
  (age, sex) cancels exactly in the difference, so the difference is **not**
  adjusted for it. The run warns (`DifferenceCovariateWarning`) and lists such
  covariates in the manifest (`covariates_cancelled_by_difference`).
- Singular values are tested by permutation. Saliences get bootstrap ratios
  (BSR ≈ z). Design scores and LV correlations get percentile CIs.
- **Defaults:** `n_permutations=2000`, `n_bootstraps=2000`, `ci=0.95`. The
  figures grey |BSR| < 2.58 (`render_run(..., bsr_threshold=)` to change).
- **Output:** results format §3.10.

**Cautions**
- The design-score CI is **not** a significance test: the saliences were fitted
  to the same data, so the CI excludes zero even under the null. The test is
  `p_perm`.
- `p_perm` is an **omnibus** test of the whole LV pattern. An effect on a few
  connections can show large BSRs beside a non-significant LV, because the test
  asks whether the pattern as a whole differs from chance. Read the BSRs of a
  non-significant LV as descriptive.
- "Adjusted" behavioural PLS is **semipartial**: confounds are removed from X
  only. Continuous regression reports the **partial** correlation. With one Y column the
  feature pattern is the same and only the magnitudes differ; with several
  columns they can differ. Say which you report.
- FC is deduplicated to one column per pair. A result computed with both
  directions of every pair scales the singular value and scores by √2.

## Continuous regression

**Question:** which features are associated with a continuous outcome in this
sample, adjusting for covariates? (D33)
`run_regression(bundle, label, settings=RegressionSettings(outcome=...), subject_table=..., ...)`,
or `run_regression_features(features, halves=..., ...)` for per-subject features
you derive yourself.

- Per feature, OLS `feature ~ 1 + outcome + covariates` (the full model).
- Reports `b`, `t`, the partial r, a parametric p, and Freedman–Lane permutation
  p values corrected by BH (`p_perm_fdr`, the primary) and max-T
  (`p_perm_fwer`).
- `settings.families` adds correction across chosen features of several blocks.
- One cohort or one session. Paired designs are refused, as are two-valued
  outcomes (use the two-group battery).
- Any outcome with three or more distinct values is fitted as **continuous**:
  one linear slope. An ordinal outcome (0 / 1 / 2) is therefore treated as
  equally spaced; with 5 or fewer distinct values the runner warns
  (`OutcomeWarning`, naming the count). The same holds for cross-validated
  regression.
- **Defaults:** `n_permutations=10000`, `fdr_alpha=0.05`, `seed=0`.
- **Output:** results format §3.12.

**Cautions**
- A large |r| on a feature with `icc_c` ≈ 0 is noise or leverage, not signal.
  Check the `reliability_effect` figure, and use
  `core.regression.influence` for single-subject leverage.
- The outcome's own reliability is not measured, so the ceiling shown assumes
  the outcome is measured perfectly.

## Cross-validated regression

**Question:** how well does the whole connectivity pattern **predict** a
continuous outcome in new people? (D35) The out-of-sample twin of continuous
regression.
`run_cv_regression_features(features, halves=..., settings=CVRegressionSettings(outcomes=...), subject_table=..., ...)`

- Kernel ridge after in-fold confound removal and standardisation, with
  optional screening (`"univariate"` or `"reliability"`). Reliability screening
  ranks the raw split halves by `reliability_criterion`, `"sem_rel"` (default) or
  `"sem"` (see **Screening criteria** under Classification).
- The penalty (and screening budget) is chosen by an inner grouped K-fold. The
  outer grouped K-fold is repeated with seeded shuffles.
- Scored by out-of-sample R² around the training mean.
- The permutation test re-runs the whole nested CV, jointly over the outcomes
  of a family, with Freedman–Lane-style permuted outcomes when there are
  covariates.
- **Defaults:**
  - CV: `n_splits=5`, `n_repeats=10`, `n_splits_inner=5`;
  - ridge: `alpha_grid` = 13 log-spaced values from 1e-3 to 1e3;
  - screening: `screening=None`, `top_k_grid=(100, 1000, 10000, None)`;
  - `adjust_outcome=False`, `n_permutations=1000`.
- **Output:** results format §3.13.

**Cautions**
- R² ≤ 0 means no predictive value beyond the training mean.
- The weights, Haufe patterns and selection frequencies are descriptive only
  (no per-feature p).
- `adjust_outcome=True` asks a different question: prediction of the part of
  the outcome the covariates do not explain.
- **Figures** (`render_run`, results format §3.8): R² per repeat, the
  permutation null, predicted against observed (person-level: keep it in your
  results folder) and, when `feature_meta` places the features on the matrix,
  the Haufe pattern per outcome.

## FC–EC comparison

**Question:** do EC and FC find the same effects, and is any difference just a
difference in reliability? (D12, D32)
`compare_fc_ec(results_dir)`, or `fc_ec_comparison=True` on the
mass-univariate, classification, PLSC and continuous regression runners.

- Replays one run (never recomputes).
- Reports effect agreement, overlap of the significant sets and the reliability
  contrast for each EC/FC pairing.
- **Output:** results format §3.11.

**Cautions**
- **"FC ≥ EC" is mostly measurement.** FC is usually the more reliable measure,
  so its effects are less attenuated. Compare the observed EC/FC effect ratio
  with the ratio reliability alone predicts before concluding anything.
- The predicted ratio, √(median ICC_EC / median ICC_FC), holds for effects
  standardised by the **between-subject SD** (an unpaired mass-univariate d).
  A paired mass-univariate d (mean difference / SD of the differences) is not
  attenuated by the ICC that way, so for a paired run read the observed ratio
  descriptively.
- PLSC: each block's LV1 comes from its own SVD. In behavioural mode with
  several `y_columns`, the EC and FC LV1s may weight the Y columns differently,
  and the BSR agreement and overlap then compare different latent variables.
  Check the two blocks' behaviour saliences (`design_<block>`) first. Task mode
  and a single Y column are unaffected.
- EC and FC come from the same time series of the same subjects, so their
  effect maps agree even under the null. Agreement is not evidence of shared
  signal. Compare against a null dataset or permuted labels (D12).
- The overlap p assumes exchangeable features. With correlated connections it
  is descriptive.
- `ec_asym` has no FC counterpart: it is the part of EC that FC cannot
  carry.

## Figures

`render_run(results_dir, grouping=None, fmt="png")` replays any supported run
into `<run>/figures/`. Conventions and the figure list are in results format
§3.8 (D30).

**Reading rule for the matrices:** rows are targets and columns are sources. A
red cell at [target row, source column] means the source → target connection is
higher in the high group (for `ec_asym`: has gained relative dominance).
`direction_pairs` shows which direction actually moved. Self-connection blocks
are always drawn as bars.
