# Changelog

brainconnx is released as one version for both pipelines. Versions follow
[semantic versioning](https://semver.org/); before 1.0, a minor release may change
names and on-disk formats.

## 0.1.0 — 2026-12-10

First public release of both pipelines.

- **brainconnx-estimate** (MATLAB, the `bcx_*.m` files at the repository root):
  rDCM effective connectivity for resting-state fMRI on TAPAS, split-half
  reliability, group quality control, and the `export/` bundle. Entry points
  `bcx_setup` and `bcx_run`; input converters `bcx_convert_tsv`,
  `bcx_convert_xcpd`, `bcx_convert_conn` and `bcx_convert_onesubmat`.
- **brainconnx-analyze** (Python, in `brainconnx-analyze/`, import `bcx_analyze`):
  reliability-aware group statistics and machine learning on that bundle. Install
  it from the tag: see [brainconnx-analyze/README.md](brainconnx-analyze/README.md).
- Results manifests written before 0.1 name the package `"package":
  "ec-analysis"`; brainconnx-analyze still reads them.
- The pipeline-1 functions and files were renamed before 0.1, with no
  compatibility aliases: see "Renamed before 0.1" in [README.md](README.md).
- Known limitations of 0.1.0 (each would change exported values if fixed, so
  the fixes follow the release): see "Known limitations in 0.1.0" in
  [README.md](README.md).
- QC fixes made before the release (they change QC-summary values in the qc
  struct, the QC report and the manifest, not the estimates):
  - The upper/lower triangle correlation behind the EC-asymmetry question now
    pairs each connection with its mirror, so a symmetric EC matrix gives
    r = 1; the symmetry r, the asymmetry answer and "EC preferred" change.
  - The self-connection ICC_c null (`icc_c_null.diag_mean` / `diag_p95`),
    built over the wrong group of subjects and read nowhere, is removed.
  - The self-connection ICC_c is computed whenever 3 or more subjects are
    usable for self-connections, even when fewer are usable between ROIs.
  - The self-connection posterior means (`R_mean_diag`, `snr_mean_diag`) are
    averaged over the subjects usable for self-connections.
  - A session too short to split keeps its full-session FC (exported in
    `fc_`; its `fc1_` / `fc2_` rows stay NaN), as it keeps its EC.
- Export and loader fixes made before the release (no estimate or QC value
  changes):
  - One shared subject-id rule (`bcx_subject_id`) for the three exporters.
  - With `params.input.ses_in_id = true` the exported `subject_id` keeps
    `_ses-<x>`, so two sessions of one subject are two rows; before, they
    shared one id.
  - A run whose subjects would share an export `subject_id` is refused before
    it starts (`bcx_pipeline:duplicateSubjectId`); the exporters refuse it too,
    before writing a file.
  - Two ROI sets whose export file names would be the same (e.g. `DMN 1` and
    `DMN1`) are refused before the run starts
    (`bcx_pipeline:roiSetFileCollision`); before, one set's files overwrote
    the other's.
  - A ROI name containing `->` is refused before the run starts
    (`bcx_pipeline:roiNameArrow`).
  - A malformed cell at export gets a warning and a NaN row, and the export
    goes on; before, it stopped that export. The run summary lists such rows.
  - The manifest prints paths relative to `params.dirs.root` and subject-id
    lists by their count, names the ICC_c null's fixed seed and permutation
    count, and labels `include_all` correctly.
  - An untracked `bcx_*.m` file in the code folder makes the manifest's
    `Code dirty` read `yes`.
  - The labels CSV's open failure names the path; comment and preamble
    corrections.
  - brainconnx-analyze refuses a bundle with a repeated `subject_id`, reads
    `subject_id` as text (an id `NA` stays `NA`), and updates `N_subs_total`
    when it takes a subset of a bundle.
- Input, setup and resume fixes made before the release (nothing changes for
  input that was read correctly; new refusals and warnings for input that was
  mis-read):
  - A table whose rows have different field counts is refused, naming the
    row; before, a short row next to a long one shifted values between ROI
    columns.
  - With a names file, a first row of exactly 1, 2, ..., R is read as a header
    and dropped (warning); before, it became a first volume.
  - A quoted header name containing the delimiter gives a message that points
    at the header.
  - The short-series warning is also logged.
  - A table header that differs from the names file is warned, with a count.
  - Files that differ in a BIDS entity other than `sub-` / `ses-` are warned,
    with counts per value.
  - The XCP-D survey counts partly-NaN runs after `drop_rois` (and before).
  - An XCP-D series longer than its motion file is warned and counted.
  - The XCP-D header says that its checks run over every matched run before
    the exclusions.
  - An absolute `params.filenames.roi_list` (setup) or
    `params.filenames.network_labels` (setup and the visual QC) is found;
    before, it was joined to `params.dirs.root`.
  - A kept CONN condition weight below 1 is warned.
  - A CONN conversion without a project file says so in the log, with the
    number of kept entries.
  - A CONN ROI with several columns (`dimensions` > 1) gives its first
    column, CONN's ROI mean, instead of the mean of all its columns (which
    mixed principal components into it); values change only for such ROIs.
    With `CONN_x.Setup.extractSVD` column 1 is the first SVD component:
    warned. The warning gives the number of such ROIs.
  - The `var_tr` of `bcx_convert_onesubmat` must be one positive number.
  - A CONN `subject_map` id that `params.sub_id_pattern` does not match whole
    is refused at conversion.
  - An id the subject-id pattern does not match is warned once per run, with
    a count, and named only at `params.verbose` 2.
  - The log gives, per dropped ROI, the number of subjects that flagged it.
  - Near-constant columns are warned (not dropped).
  - `bcx_diagnose_input` prints the TR in full, gives its errors ids, names a
    subject only at `params.verbose` 2, and refuses `subject_ids` that differ
    from `Yall{i}.subj`.
  - A `.csv` ROI list is read as text (a numeric first column no longer stops
    setup), and a header line in it is skipped with a warning; the visual QC
    reads the list the same way, and an absolute path as given.
  - ROI-list names absent from the data are reported apart from the ROIs the
    diagnosis excluded.
  - `bcx_setup` refuses ROI-set labels whose export file names collide.
  - On a resume, a loaded cell whose subject or ROI count is not its job's is
    estimated again (warning).
  - `bcx_build_grid` can be called without `params.log`; the README says
    which settings enter the `run_id`.
  - The FieldTrip path guard acts only on `compat/matlablt*` folders.
  - `bcx_setup` runs the path guard first.
  - A comment in `bcx_define_roisets` now says where `continue` returns.
  - `bcx_setup` refuses a call whose root differs from `set_params.m`'s when
    the output or log folder was built from the other root.
  - The template lists the converter options `ses_in_id` and `project_file`.
  - A `set_params_pipeline.m` override may change only logging, reports,
    figures and `params.filenames.network_labels`; any other change is
    refused, naming the field.
  - The QC report gives the minimum, median and maximum run length when runs
    differ, and bases the per-region ratio on the shortest run.
- brainconnx-estimate report and figure fixes made before the release (no
  estimate, QC value or export changes):
  - After a run, figures opened in the same MATLAB session are visible again:
    `bcx_visual_qc` puts `DefaultFigureVisible` back on return and on error.
  - `params.filenames.network_labels` is read as text, trimmed, by one reader
    for setup and the visual QC: numeric labels (network ids 1-7) no longer
    stop setup or the figures, and " DMN" and "DMN" are one block.
  - The subject deep-dive's cross-ROI-set table prints both tiers and both
    masked ICCs (between-ROI and self); before, it printed the between-ROI
    ICC under two column heads.
  - QC report wording: the preamble lists the report's sections, a saturated
    percentile means subjects beat all but at most one pairing of their null,
    and the directionality section asks one question.
  - Subject roster and deep-dive text: one apostrophe where two printed, the
    Advisory B line names the test it runs (chance-corrected between-ROI
    reliability, no tier), the preamble lists the roster's columns, and a
    percentile is "n/a" when the subject's own value is missing.
  - QC distribution figure: axis labels without backslashes; the preamble says
    what each panel draws and what the reference set is.
  - Comments in `bcx_visual_qc` that described functions no longer in the file
    are gone.
- brainconnx-estimate report labels, counts and file names changed before the
  release (no estimate, QC value or bundle change; some report, figure and
  feature-CSV names and the feature CSVs' `subject_id` change):
  - A partition with no ICC in a subject that is not hard-gated is labelled
    NO ICC, not FAIL, in the QC report, the roster, the deep-dive and the
    visual QC (its own colour; it now gets the review page), is listed under
    SUBJECTS TO CHECK, and has its own row in the tier tables; FAIL is the
    hard gate only.
  - The QC distribution figure's Advisory A line uses the subjects the
    advisory uses (reference set with a between-ROI cc), so it is the
    threshold that fired.
  - QC figure, roster, deep-dive and visual-QC PDF names follow the bundle:
    `matlab.lang.makeValidName` of the ROI-set label and the bundle
    `subject_id`, made file-safe (`net-a` → `net_a`, `7net` → `x7net`).
  - The feature CSVs' `subject_id` is the bundle's (`bcx_subject_id`, with the
    session when `ses_in_id` is set), and a run whose ids are not unique is
    refused before the report is written.
  - The per-connection ICC_c breakdown labels its cuts by value ("below 0.40")
    instead of Fail / Pass.
  - The per-subject table states the percentile resolution as one pairing of
    the scorable subjects' null, 1/(2(na-1)).
  - The upstream-or-inversion 2x2 table counts only subjects with FC and a
    between-ROI tier, with a "not scored" line for the rest.
  - The leave-one-out mask paragraph prints for both mask methods, and the
    report reads the mask method the QC ran with (`qc.params_used`).
- brainconnx-analyze entry-point, covariate, reliability and NBS fixes made
  before the release (no statistic changes for a run that works today; new
  refusals and warnings for input that gave wrong or meaningless results):
  - Run ids carry microseconds (`mu_20261204T091512_048213Z`), so two runs
    started in the same second get their own folders; a run never writes into
    an existing run folder (refused), and a failed write removes the folder it
    created. Before, the second run's manifest overwrote the first's while its
    tables stayed.
  - A subject-table outcome or confound column of a pandas nullable dtype
    (`pd.NA`) is read as missing, so the subject is dropped as missing; before,
    it stopped the split with a TypeError.
  - A paired design (the folders share any subject id) warns when it drops
    subjects that are not in both folders, with the counts; the README and
    `analyses.md` state the rule (two cohorts must not reuse ids).
  - A folder without a block's split halves is warned, and the manifest lists it
    under `exclusion_report.<block>.no_split_halves`.
  - The docs say the pair blocks `ec_asym` / `ec_sym` are named in `blocks`;
    ticking a component never adds them.
  - An unknown block name is refused with the list of known blocks in every
    runner; before, mass-univariate, classification and tuning stopped with a
    bare KeyError.
  - `is_diagonal` in a supplied `feature_meta` (derived features, NBS) is read
    strictly: the text `False` is False; a blank or other value is refused.
  - A regression outcome with 5 or fewer distinct values is warned
    (`OutcomeWarning`): it is fitted as one linear slope; the docs say so.
  - A covariate or outcome table whose ids are almost all integers says which
    cells stopped integer matching; a table with no rows is refused as empty.
  - `analyses.md` and the design notes give D6's caveat (c): in an unpaired
    design an adjusted run also removes part of the group effect when a
    covariate differs between the groups; run adjusted and unadjusted side by
    side.
  - The covariate fit (`residualize`, `ConfoundResidualizer`) is refused when
    its rows do not exceed the covariates + 1 (an exact fit wiped every feature
    to zero).
  - `GroupingError` is a `ValueError`, like the other input errors.
  - The README's known limitations say `reliability_icc_c` can fall below −1
    (a raw ICC below −1/3), as in pipeline 1; fixed after 0.1.0.
  - Reliability warns when one condition contributes no ICC (the value is the
    other condition's alone; noted in `per_block.<block>.reliability_note`) and
    counts subjects dropped for a partly non-finite split-half row.
  - The unpaired permutation refuses a subject with more than one row.
  - `results_format.md` says reliability and the ceiling use the unadjusted
    halves.
  - NBS: an explicit `threshold_t` is used as given; `threshold_p = 0.001`
    applies only when neither threshold is given. Calls that worked before give
    the same run.
  - NBS warns at run start when `ec_asym` is tested with a one-sided tail.
  - `results_format.md` says the NBS manifest's top-level `threshold_t` / `df`
    are the lead block's, and `threshold_by_block` holds each block's.
  - Package docstrings list what the subpackages hold.
- brainconnx-analyze machine-learning, regression and clustering fixes made
  before the release (no statistic changes for a run that works today, except
  that the ML screen's default is now `"sem_rel"`; new refusals and warnings for
  settings or input that gave wrong or meaningless results):
  - The ML settings (`ClassificationSettings`, `TuningSettings`,
    `CVRegressionSettings`) accept only `reliability_criterion="sem"` or
    `"sem_rel"`, checked when the settings are built; before, `"icc_c"` was
    accepted and the filter, which keeps the lowest values, kept the least
    reliable features (classification and tuning).
  - The same refusal covers cross-validated regression, at settings time
    rather than inside the first fit.
  - New screening criterion `"sem_rel"`: the split-half SEM divided by the
    feature's mean magnitude (scale-free; a connection held near its prior in
    both halves no longer passes as precise). It is the default for
    classification, tuning and cross-validated regression (and
    `ReliabilityFilter`), so default ML runs select different features than
    before; `reliability_criterion="sem"` reproduces an earlier run.
    `analyses.md` explains what each favours.
  - Classification and tuning refuse a class with fewer than 2 subjects
    (before, a raw liblinear error) and warn when an unpaired class has fewer
    subjects than `n_splits` (some test folds then hold one class), naming the
    counts.
  - `analyses.md` and `results_format.md` say the default tuning grid does not
    contain the classification defaults (`top_k` 5000, `C` 0.001) and that
    `reference_fixed` is the old placeholder (500, 1.0).
  - Regression families: `family_summary.<name>.n_tests` counts the tests the
    family's BH counted (finite p), defined in `results_format.md` §3.12;
    before, it also counted degenerate features.
  - Clustering: the docs and the manifest's `cluster_order` say cluster 0 is
    "low" only when every input points the same way; name clusters from
    `cluster_means`.
  - Clustering refuses input with no more distinct points than K (in
    `kmeans_fit` and the runner), naming the counts; before, k-means could
    leave a cluster empty.
  - Cross-validated regression with univariate screening bounds its column
    chunk by the kernel stacks as well as the score matrix, so memory no longer
    grows with every permutation column when features are few; values are
    unchanged.
  - The clustering docstring says which outputs depend on the z-score's
    `ddof` (inertia, the z-unit centres) and which do not (partition,
    silhouette, stability).
- brainconnx-analyze results artifact and figure fixes made before the release
  (no statistic changes):
  - `write_results` refuses a `run_id` that is not one plain folder name (empty,
    `.`, `..`, absolute, or holding a path separator), before writing anything.
  - `schema_version` is stamped by the writer; a caller-supplied key is refused.
  - `manifest.json` is strict JSON: every NaN / ±inf, at any depth, is written
    as `null` (before, as the non-JSON tokens `NaN` / `Infinity`); figures read
    a `null` metric as NaN.
  - `read_results` refuses an unknown `analysis` label and a `schema_version`
    other than `"1"`; manifests without either still read. Its docstring lists
    continuous regression.
  - A test covers the cleanup of a write that fails part-way.
  - The PLSC `design_scores` figure says the CI is not a test (the test is
    `p_perm`) and labels a NaN value instead of drawing a zero bar.
  - A NaN PLSC BSR is grey in `bsr_matrix` (white stays "no feature") and marked
    in `bsr_bars`; the `bsr_bars` subtitle says "second folder", not "high
    condition".
  - The `direction_pairs` and `within_bars` x labels say "second − first
    folder", not "condition1 − condition0".
  - On a paired run the `reliability_effect` figure and `analyses.md` say the
    `sqrt(ICC)` ceiling is descriptive beside a paired d (D25).
- brainconnx-analyze PLSC and FC–EC comparison fixes made before the release
  (no statistic changes except one threshold comparison):
  - Behavioural PLSC with `behav_x="difference"` warns
    (`DifferenceCovariateWarning`) when a covariate is equal across every
    subject's two sessions (age, sex): it cancels in the difference, so the
    difference is not adjusted for it. The manifest lists such covariates
    (`covariates_cancelled_by_difference`).
  - The PLSC manifest's task `sign_convention` and the docstrings say "first /
    second folder", no longer "low / high".
  - The FC–EC comparison counts a PLSC feature as significant at
    |BSR| >= 2.58, as the PLSC figures do (before, > 2.58; only a value exactly
    at the threshold moves).
  - `analyses.md` adds three cautions: the LV permutation p is an omnibus
    test, so a sparse effect can show large BSRs beside a non-significant LV;
    the FC–EC predicted ratio holds for effects standardised by the
    between-subject SD, so a paired run's ratio is descriptive; with several
    `y_columns` the EC and FC LV1s of behavioural PLSC may weight Y
    differently.
- Changed names (brainconnx-analyze, before 0.1.0, no aliases): the two
  conditions are the first and second folder, `0` and `1` (`y = 0` / `1`;
  effects are second − first), no longer `low` / `high`:
  - keywords `bundle_low` / `bundle_high` → `bundle_0` / `bundle_1` in every
    runner, `assemble_two_group`, `assemble_all_blocks` and `symmetry_summary`;
  - `ExclusionReport` fields and manifest `exclusion_report` keys `only_in_low`
    / `only_in_high` / `unusable_low` / `unusable_high` → `only_in_0` /
    `only_in_1` / `unusable_0` / `unusable_1` (old manifests still read;
    `exclusion_field` reads both forms);
  - the default `folder_labels` `("low", "high")` → `("0", "1")`, so
    `source_bundles` and `ec_symmetry` are keyed `"0"` / `"1"` by default; a
    per-session covariate table keyed `low` / `high` works with
    `folder_labels=("low", "high")`.
