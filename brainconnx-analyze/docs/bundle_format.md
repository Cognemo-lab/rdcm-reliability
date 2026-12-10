# Bundle format (interface ①) — what pipeline 1 writes, what this package reads

**Format 1. It may change before 1.0.** The version is the `format_version`
field of `<label>_meta.json`.

The section numbers below (§1.1–§1.10) are the ones the package's docstrings
and error messages cite as "interface ① §1.x". The loader is
`bcx_analyze.connectivity.load_roi_set` / `load_folder`. It checks everything below and raises
`BundleError` on any mismatch. Failing loudly is deliberate.

## 1.1 Scope

One **pipeline-1 output folder** (one QC cohort) and one **ROI set** `<label>`.
Pipeline 1 can export several ROI sets from one run; each is a separate bundle in
the same `export/` folder. Mapping folders to groups (two conditions, two
cohorts) is the analysis runners' job, not part of the file contract: **a folder
is not necessarily a group.**

## 1.2 Files under `export/`

| File | Format | Contents |
|---|---|---|
| `ec_<label>.parquet` | Parquet | subjects × connections: full-session EC (required) |
| `fc_<label>.parquet` | Parquet | subjects × connections: full-session FC |
| `a1_<label>.parquet`, `a2_<label>.parquet` | Parquet | subjects × connections: split-half EC, halves 1 and 2 |
| `fc1_<label>.parquet`, `fc2_<label>.parquet` | Parquet | subjects × connections: split-half FC, halves 1 and 2 |
| `qc_metrics_<label>.csv` | CSV | one row per subject: QC scalars (§1.5) |
| `<label>_meta.json` | JSON | provenance and conventions (§1.6) |
| `ec_<label>_labels.csv` | CSV | connection labels `index,label,source_roi,target_roi`. Human-facing only; **the loader does not read it** (§1.3) |

The rule: wide numeric matrices are Parquet (typed, lossless, compressed);
small human-facing tables and metadata are CSV / JSON. Only `ec_` is required.
`<label>_meta.json`'s `available_matrices` declares which others exist, and a
declared matrix that is missing on disk is an error. Without `a1_` / `a2_` there
is no split-half reliability: reliability columns are NaN, and the ML
reliability filter cannot run. Pass a folder that **contains** `export/`, or the
`export/` folder itself.

## 1.3 Rows and columns

- **Rows: one per subject**, in **one fixed order shared by all six matrices and
  `qc_metrics_`**. The first column of every file is `subject_id` (string). Row
  order is checked on load. The files join by position or on `subject_id`.
  `subject_id` must be **unique**: a repeated id is refused at load. It is read
  as text, so an id such as `NA` stays `"NA"`.
- **Columns: `subject_id`, then N² float connection columns** (N = number of
  ROIs), in **column-major `A(:)` order, source-grouped**. Connection *k* is
  `A(i, j)` for the *k*-th element of `A(:)`: source ROI *j* (outer loop) →
  target ROI *i* (inner loop). Its label is `"<roi_names[j]>-><roi_names[i]>"`.
- **Column names are positional** (`c1 … cN²`). Descriptive ROI names exceed
  MATLAB's 63-character limit on table variable names. The loader rebuilds the
  labels from `roi_names` in the meta (§1.6) and **assigns them by position**.
  Stored column names are never consulted, and every matrix must have exactly
  N² connection columns. `roi_names` is JSON, so names that contain commas or
  quotes (common in atlas labels) are safe. That is why the unquoted labels CSV
  is not read.
- **The diagonal is present** (`i == j`). For EC it is the self-connection,
  analysed as its own feature block (`ec_self`; design note D14). For FC it is
  1.0, carries no information, and is dropped.
- **No QC columns in the matrices.** Tiers, inclusion flags and reliability live
  once, in `qc_metrics_` (design note D21).

## 1.4 Types and missingness

- Connection values are **float64**, stored losslessly.
- A subject whose EC, FC or split half is unavailable **keeps its row**, with NaN
  across that matrix's connection columns. Rows are never dropped or reordered.
- `qc_metrics_.sh_available` says whether the split halves exist. Test the flag;
  do not probe for NaN. (Exception: a cell pipeline 1 could not read at export
  gets NaN rows while its `qc_metrics_` row, written before, is kept, so
  `sh_available` can be 1 beside NaN `a1_` / `a2_` rows. The split-half
  reliability drops non-finite rows by value, so such a row is left out.)

## 1.5 `qc_metrics_<label>.csv` — the columns the package reads

All other pipeline-1 QC columns pass through untouched (available as
`bundle.qc`).

| Column | Meaning / use |
|---|---|
| `subject_id` | the join key, derived by pipeline 1 from its subject-id pattern |
| `subject_id_raw` | the untruncated id (keeps a condition suffix) |
| `include_all` | tier-0 gate: a valid inversion exists |
| `include_group_offdiag`, `include_individual_offdiag` | inclusion for between-ROI analyses (group / individual level) |
| `include_group_diag`, `include_individual_diag` | inclusion for self-connection analyses |
| `qc_tier_offdiag`, `qc_tier_diag` | per-partition QC tier, 0–3 |
| `cc_offdiag`, `cc_diag` | chance-corrected subject reliability |
| `cc_offdiag_rank`, `cc_diag_rank` | rank of `cc` within the cohort |
| `sh_available` | split halves present (bool) |
| `N_TRs_half` | time points per half |

**Inclusion is per feature block.** Between-ROI blocks (`ec_offdiag`, `fc`, the
pair blocks, the within-group blocks) take subjects with
`include_group_offdiag`. Self-connection blocks take subjects with
`include_group_diag`. The two partitions are tiered separately by pipeline 1, so
N can differ between blocks of the same run (design note D14). Each run's
manifest reports who was excluded and why (`exclusion_report`).

## 1.6 `<label>_meta.json`

```json
{
  "format_version": "1",
  "roi_set_label": "<label>",
  "run_id": "<pipeline-1 run id>",
  "N_ROIs": 12,
  "N_connections": 144,
  "roi_names": ["R01", "R02", "..."],
  "vectorisation": "column-major A(:), source-grouped",
  "label_convention": "ROIj->ROIi = A(i,j) = source_j -> target_i",
  "label_file": "ec_<label>_labels.csv",
  "available_matrices": ["ec", "fc", "a1", "a2", "fc1", "fc2"],
  "diagonal": {"ec": "self-connection value", "fc": "1.0, ignore"},
  "measure": {"ec": "rDCM A-matrix", "fc": "Pearson r, raw (not Fisher-z)"},
  "subject_id_pattern": "<regex>",
  "condition_pattern": "<regex>",
  "exported": "YYYY-MM-DD HH:MM:SS"
}
```

The loader **requires** `roi_names` (non-empty, no duplicates). If
`N_connections` is present it must equal `len(roi_names)²`. The whole meta is
echoed into every results manifest (`source_bundles`), so the input's provenance
travels with the results. Analyses that transform a bundle add their own record
to it: `grouping` (§1.9) and `outcome` (§1.10).

## 1.7 Discovery

`discover_roi_sets(folder)` lists the labels by globbing `export/ec_*.parquet`.
`load_folder(folder)` loads them all. Partitions (between-ROI vs self) are
derived from the labels, not stored. When two folders are compared, they must
use the same `<label>` with identical `roi_names`. An incompatible pair is a
hard error, never a silent mismatch.

## 1.8 Subject table (optional) — one CSV of subject variables per project

Pipeline 1 exports no subject variables. You supply them as one CSV (or a pandas
DataFrame). It provides **confounds** for any runner (`settings.covariates` +
`covariates_table`), and **outcomes** for the single-cohort split (§1.10), PLSC
(`y_columns`) and the regression runners.

- **`subject_id`** is the only required column. String ids must equal the
  bundle's ids. **Integer ids** (an integer column, or all-digit strings) match
  the bundle id that embeds that integer as its first run of digits (`7` ↔
  `Subject007`, `101` ↔ `sub-00000101`). A bundle id with no digits, or two
  bundle ids sharing an integer, is an error. If some cells are integers and
  others are blank or not all digits (a typo such as `4a`), the whole column is
  matched as exact strings; the error then says the ids were not recognised as
  integers and names the offending cells. A table with no rows is refused as empty.
- **`condition`** is needed only when an id repeats (long format: one row per
  subject × session, for per-session measures such as a pre-scan heart rate).
  Its values must equal the runner's `folder_labels` (default `"0"` / `"1"`, the
  first and second folder). A table keyed by other names keeps working when the
  runner gets those names: e.g. a table written for the names before 0.1.0
  (`low` / `high`) with `folder_labels=("low", "high")`. With no repeats, a row
  applies to all of that subject's sessions.
- **Every other column** is a variable, any name. Only numeric variables can be
  selected (encode categories as 0/1). Unselected columns are never read, so
  text columns may stay in the file.
- **Missing values ("Option B", design note D31).** NaN is allowed anywhere
  (in a DataFrame also the `pd.NA` of pandas' nullable dtypes such as `Int64`).
  Only the columns an analysis selects must be complete, and only for the
  subjects it keeps. The single-cohort split, PLSC and the regression runners
  drop incomplete subjects listwise, per analysis, and list every drop by reason
  in the manifest. The two-group runners refuse a missing covariate.
- **Selectors.** Confounds and variables of interest are chosen per run and may
  not overlap. A column used to define clusters is barred from both (§3.9, the
  clustering sidecar; design note D3).

Misalignment is always a hard error that names the offenders: a requested
column missing, a sample with no table row, a duplicate key, repeated ids
without `condition`, or a non-numeric or non-finite selected value.

```
subject_id,condition,heart_rate,age,sex
S01,A,64.0,40,0
S01,B,66.5,40,0
S02,A,72.0,35,1
```

## 1.9 ROI-group file (design note D13)

For large ROI sets, connectivity is averaged over anatomical or network groups.
`load_roi_groups(path, roi_names)` reads a small CSV per ROI set, and
`group_bundle(bundle, grouping)` returns an ordinary bundle whose "ROIs" are the
K groups. Two variants, told apart by the first line's column count:

| Variant | Header | Matched by |
|---|---|---|
| single column | none | **row order** = `roi_names` order; the count must equal N |
| two columns `roi_name,group` | required, exactly that | **ROI name** (any order; quote names containing commas) |

- Two-column files: every ROI must appear exactly once. Names not in the bundle
  (e.g. parcels pipeline 1 dropped at setup) are ignored and counted
  (`n_extra_names`). Empty names and empty groups are errors.
- **Group order = first appearance in the file.** It fixes the grouped
  `roi_names`, the column order and the orientation of pair blocks.
- **The transform:** entry (g, h) is the mean of the between-ROI edges from
  sources in h to targets in g, ROI self-connections excluded. The grouped
  diagonal is each group's mean **within-group between-ROI** edge (NaN for a
  single-ROI group), exposed as the `ec_within` / `fc_within` blocks. The mean
  of the members' own **self**-connections is carried separately as the
  `ec_self_group` block (`ec_gself`, `a1_gself`, `a2_gself`). Every matrix is
  transformed identically and the transform is linear, so the grouped split
  halves are the grouped blocks' reliability input.
- `meta["grouping"]` records the file, K, the group names and sizes, and the
  ROI-to-group map. Grouping a bundle twice is refused.

## 1.10 Single-cohort outcome split (design note D31)

A single-cohort study takes its two groups from a **binary** subject-table column
instead of from two folders:

```python
b0, b1, folder_labels, report = split_by_outcome(bundle, "subjects.csv", "group",
                                                 confounds=("age", "sex"))
```

The result is two ordinary bundles with **disjoint** subjects, so every
two-group runner takes them unchanged and detects an unpaired design. Pass the
returned `folder_labels` to the runner. When adjusting, pass the same table as
`covariates_table` with the same confounds.

- The outcome must have exactly two distinct values. The smaller one goes to
  group 0 (the first folder, `bundle_0`). Labels default to `"<column>=<value>"`.
- **Listwise drop, echoed:** subjects with no table row, a missing outcome, or a
  missing required confound are dropped. Each drop is listed under the first
  reason that applies. QC inclusion stays per block in the runners.
- `meta["outcome"]` (identical on both halves, echoed into every manifest)
  records the table's file name, the column, the values and labels, the class
  sizes, the required confounds and the drops. A bundle that already carries it
  is refused (no double split). Splitting and grouping (§1.9) commute.

## Split halves — what they are for

`a1_` / `a2_` (and `fc1_` / `fc2_`) are the same connectivity estimated
separately on the two halves of each session. They are the package's only
source of **per-connection reliability**:

- `icc_c`, a consistency ICC across subjects stepped up to full length
  (Spearman–Brown), is reported beside every mass-univariate, PLSC and
  regression effect. Its square root is the ceiling on an observable effect
  (design note D25).
- `sem`, the split-half standard error of measurement, is what the ML
  reliability filter ranks features by, **recomputed on each training fold**
  (design note D8).

Both are computed within each condition and averaged, never pooled across
groups: pooled reliability rises with the group difference and would leak the
label (D8).
