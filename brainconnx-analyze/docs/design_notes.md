# Design notes — the decisions behind brainconnx-analyze

The code cites design decisions as `D<n>`. This page resolves them: the choice
and the reason, one short paragraph each. Numbers D9 and D16 are not used.
Deferred and out-of-scope decisions get one line. Two reference sections
follow: *where each step runs* relative to cross-validation, and §2, the
analysis seam (interface ②) that the core is built around.

## Where each step runs

This is the organising rule for every reduction step:

| Kind | Depends on | Runs |
|---|---|---|
| **Structural**: ROI grouping, self / between-ROI split, pair (asymmetry) transform | ROI labels and matrix geometry only | **outside CV**, once; always safe |
| **Data-driven**: reliability or variance filtering, confound removal, scaling, PCA | subject data, not the outcome | **inside each training fold** |
| **Supervised**: screening on t or correlation with the outcome, tuning | the outcome | **inside each training fold**, non-negotiable |

A permutation test only validates the steps it re-runs. A filter computed once
outside the CV loop sees the same features under every permutation, so its bias
cannot show up in the null.

## The decisions

**D1 — PEB / Bayesian group analysis.** *Deferred.* It suits small,
hypothesis-driven DCMs and needs posterior covariances from pipeline 1. It works
poorly with whole-brain rDCM at large P. To be revisited when other DCM variants
enter.

**D2 — PLS.** Predictive PLS (PLS-DA, PLS regression) would be model options
inside the classification and regression CV harness, not separate modules (not
built yet). **PLS correlation** (PLSC; mean-centred task PLS and behavioural
PLS, McIntosh tradition) is its own analysis type, because it is inferential,
not predictive: permutations test the singular values and bootstraps give
bootstrap ratios. There is no CV. It is implemented in numpy and follows `pyls`
where conventions differ: permuted singular values and bootstrap resamples are
Procrustes-aligned, and BSR = V·s / sd_boot. Resampling is design-aware: a
paired subject brings both sessions. FC is deduplicated to one column per pair,
because duplicated columns scale the singular value by √2.

**D3 — Clustering, gated.** Subject clustering is kept but framed as
exploratory and **gated**:
- Any variable used to define clusters, and any composite of those variables,
  is barred from later use as an outcome or confound. This is a hard error,
  enforced by a sidecar file written beside the clustered table, so the bar
  survives the hand-off to the analysis.
- Every clustering run reports its stability: a K sweep plus a bootstrap ARI
  and a co-assignment consensus.
- k-means only, on z-scored inputs; cluster ids are ordered low to high.
- Two samples are legitimate: only the imaged subjects, or the whole table. The
  manifest records which.

**D4 — ROI-group selection and averaging compose.** Selecting which group
combinations enter and averaging over groups are sequential stages, not
alternatives.

**D5 — More than two groups.** *Open.* Pairwise binary versus one-vs-rest is
undecided. The runners take two groups.

**D6 — Confound residualisation.** Each feature is regressed by OLS on a
user-supplied covariate table, and the residual is kept.
- Mass-univariate: fitted **once, before the test**.
- ML: fitted **inside each training fold**.
- The residualiser never sees the outcome (caveat b: fitting it with the
  outcome in the model is the classic leak).
- Caveat a: in a paired design, a covariate that changes with the condition
  also removes true effect. Report adjusted beside unadjusted. There is no
  automatic double run.
- Caveat c: in an unpaired two-group design the group is not in the
  residualisation design `[1, C]`, so when a covariate differs between the
  groups, residualise-then-test also removes part of the true group effect (on
  synthetic data, a true effect of 1.0 with the covariate shifted by 1 SD between
  groups came out as 0.84; the full model `x ~ 1 + group + C` gave 1.02). Run
  adjusted and unadjusted side by side. After 0.1.0, mass-univariate and NBS fit
  `[1, group, C]` and remove only the covariates' part; classification keeps
  in-fold residualisation without the label (caveat b).
- Reliability and the disattenuation ceiling use the unadjusted split halves.
- The table is keyed by subject id, and by condition for per-session measures.

**D7 — Feature importance.** Model-native importance is reported:
- the fold-mean coefficient with its selection frequency (classification);
- the weight, Haufe pattern and selection frequency (cross-validated
  regression).

Permutation importance alongside it is a planned addition.

**D8 — Reliability filtering: per group, never pooled, inside the fold.** ICC
computed within a group is blind to between-group mean differences. ICC
computed on the pooled sample rises with group separation, so selecting on it is
supervised selection in disguise: **pooling is the leaky option**.
- **Mass-univariate** reports ICC_c: a consistency ICC across subjects, stepped
  up to full length.
- **ML** filters on the split-half **SEM** (`mean |h1 − h2| / √2`). SEM asks
  only whether a feature is measured precisely, and does not penalise the large
  between-group spread that may be what discriminates.
- SEM is scale-dependent, so it is applied within one scale-homogeneous block.
- It is recomputed on every training fold, which takes milliseconds.
- Pipeline 1's connection mask is not reused for selection.

**D10 — Subject-grouped CV, always.** Folds group by subject id. With one row per
subject this is ordinary K-fold, so there is one code path and nothing to
misconfigure.
- Paired designs default to leave-one-subject-out (balanced by construction).
- Stratification is skipped when a subject contributes to both classes.
- Without grouping, a classifier can learn subject identity, which
  connectivity matrices carry strongly.

**D11 — Permutation tests re-run everything.** Labels are permuted respecting
subject grouping, and the **entire** CV is re-run, filtering and hyperparameter
selection included. The result is reported as an add-one empirical p,
`(1 + #{null ≥ observed}) / (n_perm + 1)`, never 0. Fold-wise distributions are
reported, not just a mean. The mass-univariate FWER and NBS share one
permutation engine and schedule.

**D12 — Null-comparison track.** Any analysis can be run against (a) permuted
labels and (b) FC from the same time series. If EC does not beat FC, that is the
finding. The FC–EC comparison (D32) is the tool for (b).

**D13 — ROI-group averaging is the default for large ROI sets.** Raw
whole-brain connection counts far exceed the number of subjects, so averaging
over anatomical or network groups is the route to a tractable feature space.
- It is a bundle-level structural transform (`group_bundle`), applied once
  outside CV.
- Entry (g, h) averages the between-ROI edges from group h to group g,
  excluding ROI self-connections. The grouped diagonal (the within-group
  between-ROI mean) is its own small block (`ec_within`, `fc_within`); it is NaN
  for a single-ROI group, never a faked value.
- The transform is linear, so the grouped split halves are the grouped blocks'
  reliability input, and the pair transform commutes with it.
- Every runner takes a grouped bundle unchanged.

**D14 — Self-connections and between-ROI connections are analysed separately.**
They differ by orders of magnitude in scale and variance. Pipeline 1 tiers the
two partitions separately, and a subject unreliable in one need not be in the
other. So each block has its own inclusion flag and its own N, and partitions
are never pooled. A self-connection finding should carry a motion covariate
when one is available.

**D15 — Asymmetry: two pair blocks.**
- `ec_asym = EC[a→b] − EC[b→a]` is EC's directional information, orthogonal to
  FC by construction.
- `ec_sym = (EC[a→b] + EC[b→a]) / 2` is the common mode, which tracks FC
  closely.
- Both are exposed, one feature per unordered pair `a<>b` (`a` before `b` in
  `roi_names`), with split halves transformed the same way.
- They are a decomposition, not independent tests. The sign of `ec_asym`
  follows `roi_names` order.
- Every manifest echoes `ec_symmetry` (the per-subject upper/lower-triangle
  correlation) to read them against.

**D17 — Network-Based Statistic.** Classical inference that controls FWER at the
component level ("this subnetwork differs", not "this edge differs").
- Directed EC needs an explicit rule. `symmetrise`, `weak` and `strong` are
  offered, because no single answer is right.
- The threshold is set from a p value via `t.isf(p/2, df)`; the unpaired path
  uses the smallest Welch df, which is conservative.
- It shares its permutation schedule with the mass-univariate FWER.

**D18 — Classification metrics.** Accuracy, sensitivity, specificity, balanced
accuracy, AUC and a permutation p, all reported.

**D19 — Interactive / non-interactive split.** Configuration is separate from
execution, so long runs can go to a cluster. Analyses are scripts today. A
Python GUI over the frozen settings is a later layer.

**D20 — Settings persistence.** Every run echoes its full settings in the
manifest (`settings_echo`, JSON), which is diffable and replayable, beside the
code provenance (D34).

**D21 — Canonical input.** Only the bundle files of
[bundle_format.md](bundle_format.md), with QC scalars once, in `qc_metrics_`.
Pipeline 1's other exports are never read: two overlapping inputs would be two
sources of truth.

**D22 — Live N and P.** *Deferred (GUI).* Manifests report N and P per block
today. A GUI would track them live, per block, accounting for training-fold
size.

**D23 — Results projected back onto the matrix.** Per-feature results are always
drawn on the N×N matrix and at group level, never as a ranked list of thousands
of connections. Every results table echoes `roi_source` / `roi_target` /
`is_diagonal` for this.

**D24 — Subject identity.** Subject id and condition are separated so rows can be
grouped (D10) and paired, using pipeline 1's id patterns. Within the package
the condition is the folder (or the outcome split), never parsed from ids.

**D25 — Disattenuation.** Every effect is reported with its reliability ceiling,
√max(ICC_c, 0). An effect at a low-reliability connection is attenuated and may
be unobservable. The `reliability_effect` figure draws the ceiling beside the
effects. A robust Cohen's d (trimmed means, Winsorised variances) is a
candidate addition.

**D26 — Network summaries beyond the mean.** *Open.* Asymmetry indices,
degree imbalance, graph metrics and global FC are candidates.

**D27 — Feature budget and defaults.** For an L2-penalised linear model the raw
P/N ratio is not the binding constraint: the penalty sets the effective degrees
of freedom.
- A diffuse effect is best captured by many features under heavy shrinkage.
  Hence the classification defaults `top_k=5000` (clipped to P) and `C=0.001`.
- A sparse effect would tune differently. `run_classification_tuning` gives the
  per-dataset answer: an optimistic sweep curve beside an honest nested CV.
- A hyperparameter chosen by looking at test folds is part of the model and must
  sit inside the CV.

**D28 — Time-series trajectory methods.** *Out of scope.* Per-time-point
embeddings work on BOLD time series, a different unit of analysis from
subject × connection tables.

**D29 — Site / scanner harmonisation (ComBat-type).** *Not scheduled.* When
multi-site data arrive, it would run as a data-driven step: in fold for ML, once
before the test for mass-univariate.

**D30 — Figure conventions.** Figures are a replay of the results folder: they
never recompute a statistic and never open the bundle.
- Signed values use a diverging map centred at zero.
- Non-significant cells are grey; no feature is white.
- Rows are targets, columns are sources.
- ROI labels appear up to 40 ROIs, with a group colour strip above that.
- The reliability ceiling is drawn beside the effects.
- Classification opacity is the selection frequency.
- Tuning draws the optimistic sweep beside the honest nested line.
- `ec_asym` is the antisymmetric matrix in the directed orientation, with
  `direction_pairs` to show which direction moved.
- Self-connection blocks are drawn as bars.

**D31 — Single-cohort outcome as a bundle split.** One cohort is split into two
ordinary bundles on a binary subject-table column (`split_by_outcome`), so the
whole two-group battery runs unchanged and unpaired.
- Missing values follow **"Option B"**: the table may have gaps anywhere. Each
  analysis drops subjects listwise on only the columns it selects, and lists
  every drop.
- The cost (N differs between analyses) is made visible rather than imposing
  the worst-case complete-case N on everything.
- Imputation is out of scope.

**D32 — Components as check-boxes; motion is a warning.** Three components (EC
between-ROI, EC self-connections, FC) can be ticked in any combination. Each
block is still analysed separately.
- `ec_self_group` is the group mean of member ROIs' self-connections (distinct
  from D13's within-group block).
- A fourth check-box, the **FC–EC comparison**, replays a run's EC and FC
  blocks side by side: effect agreement, overlap of the significant sets and
  reliability ceilings, the confound behind every "FC ≥ EC" read.
- Motion is never a gate: an unset `motion_covariate` gives one warning and
  `motion_adjusted: false`.

**D33 — Continuous regression.** Per feature, OLS on `[1, outcome,
covariates]` (the full model).
- Residualising X first and then testing the outcome would test a
  **semipartial** association, with a shrunk slope and the wrong df.
- The effect size is the partial r.
- p values come from **Freedman–Lane** permutation: covariate-only residuals
  are permuted with one row order shared by every feature, which keeps max-T
  valid. It stays calibrated under strong confounds, where shuffling raw rows
  does not.
- Primary significance is BH-FDR on the permutation p, with max-T FWER beside
  it.
- Optional families correct across blocks. FC is deduplicated to pairs.

**D34 — Code provenance.** Results may be published before a release, so every
results manifest names the exact code that wrote it: package version, git
commit, whether the code tree had uncommitted changes, and the source
(checkout, git install, or unknown). A git install records its commit through
the installer's PEP 610 record. Manifests written before the package was renamed
say `"package": "ec-analysis"` and read unchanged.

**D35 — Cross-validated (nested) ridge regression.** It asks how well the whole
pattern **predicts** a continuous outcome in new people, the out-of-sample twin
of D33.
- **Nested, repeated, grouped CV:** everything fitted (covariate removal,
  scaling, screening, the penalty) is refitted per fit, and the outer split is
  repeated with seeded shuffles.
- **Kernel-form ridge:** cheap when people ≪ features. A relative penalty keeps
  one grid meaningful at any P.
- **R² around the training mean:** 0 = no better than the mean guess.
- **Whole-pipeline permutation**, joint over a family of outcomes (max
  statistic). With covariates the permuted outcome is `Ŷ + E[π]` (Freedman–Lane
  style), because permuting the raw outcome would break its covariate link and
  miscalibrate the test.
- **Haufe patterns** show what the prediction reflects; raw ridge weights of
  correlated features do not.
- **Out of scope in v1:** elastic net, PLSR, paired designs. (Its figures
  exist: `render_run` draws a `regression_cv` run's patterns.)

## 2. The analysis seam (interface ②)

The generic **core** (`bcx_analyze.core`) knows nothing about connectivity. The
**connectivity adapter** (`bcx_analyze.connectivity`) builds the objects below
and interprets their results.

### 2.1 `AnalysisDataset`

```python
@dataclass(frozen=True)
class AnalysisDataset:
    X: np.ndarray                # [n_samples, n_features]
    y: np.ndarray | None         # outcome; None = unsupervised
    groups: np.ndarray           # [n_samples] subject id: the CV grouping key
    confounds: np.ndarray | None # [n_samples, n_confounds]
    aux: dict[str, np.ndarray]   # row- and column-aligned side channels
    feature_meta: pd.DataFrame   # one row per feature; opaque to the core
    sample_meta: pd.DataFrame    # one row per sample
    task: str                    # 'classification' | 'regression' | 'clustering'
```

**Row alignment is the invariant.** `X`, `y`, `groups`, `confounds`, every
`aux` channel and `sample_meta` share one row order, and every leakage guarantee
derives from it. For connectivity the split halves travel as
`aux = {"half1", "half2"}`, each the same shape as `X`. The core uses only
`feature_meta`'s index (the `feature_id`). There is one dataset per ROI set ×
feature block (D14).

### 2.2 The CV driver: an explicit loop

The core drives CV with a small explicit loop, not sklearn's `cross_validate`.
It has to slice side data (confounds, `aux`) to each fold, control the
partitioning fully, and re-run the whole in-fold pipeline under permutation
(D11). sklearn's splitters, estimators and metric functions are used unchanged.
Each step receives a `FoldContext` whose side data is **already sliced** to the
rows it is given (the training slice in `fit`, the matching slice in
`transform`), so a step never sees a global index:

```python
class InFoldStep(Protocol):
    def fit(self, X, y, *, ctx: FoldContext) -> "InFoldStep": ...
    def transform(self, X, *, ctx: FoldContext) -> np.ndarray: ...
```

### 2.3 Core interfaces

| Interface | Contract | Built |
|---|---|---|
| Splitter | sklearn `split(X, y, groups)`; grouping mandatory (D10) | grouped K-fold, leave-one-subject-out, stratified grouped K-fold |
| In-fold step | §2.2 `fit` / `transform` with `ctx` | `ConfoundResidualizer` (D6), `ReliabilityFilter` (D8), scaling |
| Model | sklearn estimator | `logreg`, `svm_linear`; kernel ridge (D35) |
| Permutation | shuffle `y` within the design, re-run the whole CV | shared by the CV-level tests and NBS |
| Metrics | classification (D18); regression R², r, MAE | |

### 2.4 `ReliabilityFilter`

This is the in-fold, label-blind step that motivated the `aux` channels. On each
training fold it computes the per-feature split-half reliability from
`ctx.aux["half1"]` / `["half2"]` (the training rows only) and keeps the `top_k`
best features (SEM: lowest). It never reuses pipeline 1's mask or a full-sample
reliability (D8).

### 2.5 What the core emits

Results are keyed by `feature_id`: effects, coefficients, selection
frequencies, metrics, fold-wise distributions and permutation nulls. They are
serialised as the results format ([results_format.md](results_format.md)). The
adapter projects them back onto the N×N matrix (D23).
