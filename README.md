# brainconnx-estimate (bcx-1): rDCM effective connectivity for resting-state fMRI

brainconnx-estimate is a MATLAB pipeline for whole-brain effective connectivity analysis using Regression Dynamic Causal Modelling (rDCM), built on the [TAPAS toolbox](https://github.com/translationalneuromodeling/tapas). The pipeline handles multi-subject resting-state fMRI data, runs rDCM estimation in parallel on a compute cluster, computes split-half reliability, performs group-level quality control, and exports per-subject effective connectivity (EC) matrices with accompanying visual QC reports.

This repository holds both halves of **brainconnx**: brainconnx-estimate (this README, MATLAB, the files at the root) and **brainconnx-analyze** (Python, import `bcx_analyze`), which runs reliability-aware group statistics and machine learning on the matrices this pipeline exports; see [brainconnx-analyze/README.md](brainconnx-analyze/README.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

---

## Requirements

- MATLAB R2020a or later (`exportgraphics` required for multi-page PDF output)
- Statistics and Machine Learning Toolbox: group QC calls `mad` (the robust z of Advisory B and of the FC-quality flag), which only that toolbox provides. QC also calls `quantile` (the connection mask and the `ICC_c` null), which is base MATLAB from R2022a and needs the same toolbox before that
- [TAPAS toolbox](https://github.com/translationalneuromodeling/tapas) (rDCM module)
- SPM12 is **not** required: the pipeline calls no SPM function and runs with TAPAS alone (ridge and sparse rDCM). If SPM12 is on your path anyway, its bundled FieldTrip `compat` folders shadow `flip` and other MATLAB functions and break the first QC figure of a session; `bcx_run`, `bcx_pipeline` and the two plotting functions let FieldTrip remove those folders from the path for the session, and log each one
- A compute cluster with SLURM (or equivalent) — or a local workstation for small datasets

---

## Overview

The pipeline is split into two phases:

| Phase | Script | Where to run |
|---|---|---|
| **Phase 1 — Setup** | `bcx_setup.m` | Local workstation (interactive) |
| **Phase 2 — Estimation** | `bcx_run.m` | Cluster or local |

**Phase 1** converts your BOLD data, lets you define ROI subsets interactively, builds a job grid, and freezes all parameters into a `.mat` file. **Phase 2** loads those frozen files and runs estimation, QC, and export non-interactively.

---

## Quick Start

### 1. Configure

Copy `set_params_TEMPLATE.m` to `set_params.m` and fill in your paths and settings. Add `set_params.m` to your `.gitignore` — it contains local paths and should not be committed.

```matlab
% Key fields to set:
params.dirs.root          = '/path/to/your/workspace';
params.filenames.roi_list = 'your_roi_labels.csv';   % '' = the data's own ROI names
params.convert_input_fn   = 'bcx_convert_tsv';  % or another converter (see Input Converters)
params.input.dir          = 'timeseries';       % the converter's options
params.rdcm.dt            = 0.8;   % TR in seconds (must equal the data's TR)
params.rdcm.est_method    = 1;     % 1 = ridge, 2 = sparse
```

### 2. Run Phase 1 (local)

```matlab
bcx_setup('/path/to/your/workspace')
```

`bcx_setup` reads `set_params.m` from that folder. If `set_params.m` sets another `params.dirs.root` and builds `params.dirs.output` or `.logs` under it, setup stops (`bcx_setup:rootMismatch`) instead of reading under one root and writing under the other. It also refuses ROI sets whose export file names would collide (`bcx_setup:roiSetFileCollision`, the check `bcx_pipeline` runs again at run start).

This produces four `.mat` files in `params.dirs.output`:

| File | Contents |
|---|---|
| `bcx_input.mat` | BOLD data struct (`Yall`, subject IDs, ROI names) |
| `roi_subsets.mat` | ROI subset definitions from your interactive selection |
| `bcx_grid.mat` | Job list with `run_id` hash |
| `bcx_params.mat` | Frozen parameter snapshot |

A workspace set up before the rename has `rdcm_params.mat` instead; `bcx_run` falls back to it and logs one line, and the other two file names are read from the frozen params.

### 3. Transfer to cluster

```bash
rsync -av /local/bcx-output/ cluster:/scratch/youruser/bcx-output/
```

Also transfer the pipeline code, or ensure it is on the cluster's MATLAB path.

### 4. Configure cluster overrides

Copy `set_params_pipeline_TEMPLATE.m` to `set_params_pipeline.m` in the output directory on the cluster. It needs no paths: `bcx_run` takes the output folder from its argument and puts the logs in its `logs/` folder. The override holds only what differs on the cluster:

```matlab
params.log_mode = 'file';
params.verbose  = 1;
```

The override may change only logging (`params.verbose`, `params.log_mode`, `params.log.*`), reports and figures (`params.report.*`) and `params.filenames.network_labels` (read only by the figures). `bcx_run` stops with an error naming the setting if the override changes anything else: `params.dirs.*` (`bcx_run:dirsOverride`), an estimation setting (`params.rdcm.*`, `params.splithalf.min_timepoints`: every cell already fitted was made with them; of these only `est_method` enters the `run_id`) (`bcx_run:estimationOverride`), or any other field, such as the QC thresholds `params.qc.*` or `params.sub_id_pattern`, which would change the QC values or the exported `subject_id` (`bcx_run:overrideNotAllowed`). Change such a setting in `set_params.m` and run `bcx_setup` again.

The cluster template also sets `params.report.skip_plots = true` (compute nodes usually have no display), so a cluster run writes the exports and text reports but no figures; see [Drawing the plots later](#drawing-the-plots-later).

### 5. Submit Phase 2

```bash
matlab -nodisplay -nosplash \
  -r "bcx_run('/scratch/youruser/bcx-output'); exit"
```

On wall-time expiry, resubmit the same command unchanged. The checkpoint system automatically skips completed jobs.

The run ends with a summary of every step that failed (in the log, Section 12), and `bcx_run`'s last lines list them; with no failure it prints where the outputs were written.

---

## Input Converters

The pipeline reads ROI timeseries through a pluggable input converter: set `params.convert_input_fn` to the name of a function on the MATLAB path. `bcx_setup` calls it once, as `data = feval(params.convert_input_fn, params)`, with the whole params struct.

### Which converter?

Four converters ship with the pipeline. Set `params.convert_input_fn` to one of them and its options in `params.input` (paths relative to `params.dirs.root`, or absolute). Every converter aligns columns by ROI name, takes the TR from the source where it has one, and stops with an error id `bcx_convert_<x>:<what>` on anything rDCM cannot use (partly-NaN columns, mixed TRs, a TR that differs from `params.rdcm.dt`, two files for one subject id, a table row with more or fewer fields than the first row). Its warnings (short series, a placeholder TR of 1.0 s, and the converter-specific ones below) are also written to the setup log.

| Your data | Converter | `params.input` fields |
|---|---|---|
| One table per subject: BIDS `*_timeseries.tsv`, `.csv`, other text exports | `bcx_convert_tsv` | `dir`, `pattern`; `roi_names_file` if there is no header; `ses_in_id` |
| XCP-D output folder | `bcx_convert_xcpd` | `dir`, `atlas` (required); `task`, `ses`, `run`, `space`, `acq`, `acq_variants`; `subject_list`, `drop_rois`, `empty_parcels`, `min_volumes`, `survey`; `require_source_tr`, `allow_censored`, `write_network_labels`, `ses_in_id` |
| CONN toolbox project | `bcx_convert_conn` | `dir` (the `conn_<name>/` folder), `condition`; `subject_map`, `roi_include`, `allow_noncontiguous` |
| One `.mat` file per subject | `bcx_convert_onesubmat` | `dir`, `pattern`, `var_y`, `var_names` or `roi_names_file`; `var_tr`; `ses_in_id` |
| C-PAC `.1D` | `bcx_convert_tsv` | `dir`, `pattern = '**/*.1D'`, `roi_names_file` |

**`bcx_convert_tsv`** (generic). One table per subject, rows = volumes, columns = ROIs; the extension sets the format (`.tsv` tab, `.csv` comma, `.1D` / `.txt` whitespace with `#` comments), and BIDS `n/a` reads as NaN. ROI names come from the header row, or from `roi_names_file` (one name per line, in column order; it wins over the header). With `roi_names_file`, a header whose names differ from the file's (other names or another order; C-PAC's `Mean_<k>` aside) gives one warning with the count (`headerDiffers`), and a first row of exactly 1, 2, ..., R (ROIs named by number, which read as numbers) is taken as a header and dropped, with one warning (`numericHeader`). Files that differ in a BIDS entity other than `sub-` / `ses-` (two tasks or atlases under one pattern) give one warning with the files per value (`mixedEntities`). Subject ids are matched in the file name by `params.sub_id_pattern` (default `sub-[A-Za-z0-9]+`; `ses_in_id = true` adds `_ses-<x>`). The TR comes from the JSON sidecar with the same stem (`RepetitionTime`, or 1/`SamplingFrequency`), else `params.rdcm.dt`.

**`bcx_convert_xcpd`** (XCP-D). Reads `<dir>/sub-*/[ses-*/]func/*_timeseries.tsv` for one atlas, in all three XCP-D naming generations (`_atlas-<A>_timeseries.tsv`, `_seg-<A>_stat-mean_timeseries.tsv`, `_atlas-<A>_stat-mean_timeseries.tsv`). For CIFTI runs it reads the TSV twin of the `.ptseries.nii`. One call gives one cohort: with several sessions, set `ses` and convert each session into its own run folder; the subject ids carry no session (unless `ses_in_id`), so the cohorts pair by subject id. The `acq` filter matches the value exactly and refuses files without an `acq` entity, so `acq = '800'` leaves out CuBIDS variant groups such as `acq-800VARIANTNumVolumes` (`acq_variants = 'include'` keeps them). `subject_list` names a text file of subject labels to convert (one per line; the log reports only counts). TR, per run: a numeric `RepetitionTime` (or 1/`SamplingFrequency`, when that is a number) in the series sidecar (XCP-D 0.10 writes `SamplingFrequency: "TR"`, which counts as none); else the series step of the CIFTI twin `.ptseries.nii`, read from its header (`bcx_cifti_series_step`, no toolbox); else the run's `desc-denoised_bold.json`, else its `motion.json`; else `params.rdcm.dt` (an error with `require_source_tr = true`). A sidecar and a twin that disagree are an error, and a data TR of exactly 1.0 s is flagged as a likely placeholder. **Empty parcels:** a parcel XCP-D could not fill is NaN for the whole run. `bcx_diagnose_input` runs before `roi_list` is applied and drops such a parcel from every run if any run has it empty, so the policy is set at conversion: `drop_rois` removes named parcels from every run, and `empty_parcels = 'exclude_run'` excludes the runs still left with an empty parcel. `min_volumes` (a number, or `'splithalf'` = 2 × `params.splithalf.min_timepoints`) excludes short runs. **Route:** run the survey first (`params.input.survey = true; s = bcx_convert_xcpd(params)`: counts only, per acq value, TR source, parcel and length, and the runs each policy would exclude), choose the policy, then convert. A conversion returns `data.converter_record` (settings and counts, no ids or paths: the converter and its `version` (`bcx_version`), pipeline 1's `code_commit` and `code_dirty`, the XCP-D version, the source folder's `git_commit` when that folder is a repository's top level, the selection, TR, parcel and run counts), which `bcx_setup` writes as `converter_record.json` next to the input `.mat`, with the final counts. **Censoring guard:** XCP-D's `linc` mode removes high-motion volumes, which corrupts an rDCM fit, so a series with fewer rows than its `*_motion.tsv` is an error. Rerun XCP-D with `--fd-thresh 0` (or an interpolating mode), or set `allow_censored = true` (not recommended). A series with *more* rows than its motion file (the motion file of another run, or a truncated one) is warned and counted (`motionShorter`; the survey counts them too). The censoring and TR-source checks run over every matched run before the exclusions (`empty_parcels`, `min_volumes`), so a run that would be excluded still stops the conversion. The survey counts partly-NaN runs after `drop_rois`, as the conversion checks them (and before). Under the default `empty_parcels = 'keep'`, low-coverage parcels (all NaN) pass and are dropped by `bcx_diagnose_input`. Network labels (from the atlas `dseg.tsv`, or parsed from Schaefer-style names) are returned as `data.network_labels`; `write_network_labels = true` writes them to `params.filenames.network_labels`. When no labels are found it writes nothing and warns (`bcx_convert_xcpd:noNetworkLabels`); a labels file from an earlier run is not deleted, and the QC figures still read it, so the warning names it.

**`bcx_convert_conn`** (CONN). Reads `results/preprocessing/ROI_Subject###_Condition###.mat` with plain `load` (CONN is not needed). It **applies `conditionweights`**: only the condition's volumes are kept (logged as *n of n*), and a kept selection that is not one contiguous block is an error unless `allow_noncontiguous = true`. CONN's non-atlas entries (Grey Matter, White Matter, CSF, first-level covariates such as realignment or QC_ terms, effect-of-condition terms) are dropped by name; `roi_include` (a regular expression) overrides that rule. A multi-column ROI (CONN `dimensions` > 1) is reduced to its first column, with a warning giving the number of such ROIs (`multiColumnROI`): CONN's extraction (`conn_process.m` with `rex.m`'s `'eigenvariate'` summary, `pca = 1` by default) stores the ROI's mean in column 1 and principal components orthogonal to it after it, so column 1 is the series a one-dimension ROI would give. If the project sets `CONN_x.Setup.extractSVD`, column 1 is the first SVD component instead: warned (`svdFirstColumn`) and kept; re-extract such ROIs in CONN for the mean. Kept volumes enter unscaled; a kept condition weight below 1 (a tapered block) is warned (`fractionalWeights`). Ids are `Subject###`, or come from `subject_map` (CSV `Subject###,<id>`); a mapped id must be matched whole by `params.sub_id_pattern`, which the export re-applies, or the conversion stops (`mapIdPattern`) and asks you to set the pattern. The TR, condition names and covariate names come from the project file `conn_<name>.mat` (`CONN_x.Setup.RT`), else `params.rdcm.dt`. Without a project file the log says so, with the number of entries kept as ROIs and of those without an `<atlas>.<label>` name: a first-level covariate you named yourself would be among them (set `project_file` or `roi_include`).

**`bcx_convert_onesubmat`** (one `.mat` per subject). Each file holds the series `var_y` (default `y`, `[T x R]`) and the ROI names `var_names` (default `roi_names`), or the names come from `roi_names_file`; `var_tr` optionally names a TR variable, which must hold one positive number (`badTR`). A missing variable is an error that lists the variables found.

**DataLad inputs.** If your data come from DataLad, run `datalad get` first (on the files, or on the folder). A fresh clone lists files whose content has not been fetched (git-annex symlinks that point at nothing, or small pointer files); every converter checks the files it will read before reading any, and names those without content in one `bcx_convert_<x>:notFetched` error. The XCP-D survey does not stop: it counts them per kind and says how many runs it could not fully check.

**Routes without a converter.**
- **C-PAC:** its `.1D` files have no anatomical names (`Mean_1`, `Mean_2`, ...): use `bcx_convert_tsv` with a `roi_names_file`.
- **CIFTI `.ptseries.nii`:** XCP-D users read the TSV twin with `bcx_convert_xcpd` (the `.ptseries.nii` header supplies only the TR). Other CIFTI users run `wb_command -cifti-convert -to-text` (and `-file-information` for the parcel names), then `bcx_convert_tsv`.
- **fMRIPrep only:** the series still need denoising and parcellation. Run XCP-D on the fMRIPrep output with censoring off (or interpolating), then `bcx_convert_xcpd`; or use nilearn `NiftiLabelsMasker` (with `load_confounds_strategy`), write one TSV per subject with a header, then `bcx_convert_tsv`. Either way: **no volume-dropping scrubbing**, and **the same TR for every subject**.

If none fits, write your own converter to the contract below.

**Converter contract.**

```matlab
function data = my_convert_fn(params)
% Returns a data struct with fields:
%   .Yall          {1 x N_subs} cell of Y structs:
%                    Y.y    [T x R] double, one column per ROI
%                    Y.dt   TR in seconds (this is the TR TAPAS uses)
%                    Y.name {1 x R} ROI names
%                    Y.subj subject ID string
%   .all_roi_names {1 x R} cell of ROI name strings
%   .subject_ids   {1 x N_subs} cell of subject ID strings
% Optional:
%   .params_used.sub_id_pattern / .cond_pattern  (promoted into params)
```

`data.subs` and `data.ROIs` are built by `bcx_diagnose_input`, not by the converter. Nothing downstream checks the following, so the converter must:

1. give every subject the **same columns in the same order**: align them by ROI name (diagnose checks only the column count);
2. take `Y.dt` from the source data and keep it equal to `params.rdcm.dt`;
3. deliver **contiguous, evenly spaced volumes**: rDCM works in the frequency domain, so censored (removed) volumes corrupt the fit;
4. use ROI names that match `params.filenames.roi_list` (names absent from the list are dropped); set `params.filenames.roi_list = ''` to use the converter's own names instead;
5. not return partly-NaN columns (all-NaN ROIs are fine: diagnose drops them).

`bcx_diagnose_input` stops with an error (id `bcx_diagnose_input:<what>`) when any `Y.dt` differs from `params.rdcm.dt` by more than 1 ms, when a column is partly NaN, or when `subject_ids{i}` is not `Yall{i}.subj` (`subjectIdMismatch`). It drops a ROI that is all NaN/Inf, all zero or constant in any subject (`exclude_ROI`; the log gives, per dropped ROI, the number of subjects that flagged it), and warns about near-constant columns (variance below 10⁻¹² × the subject's median ROI variance; `nearConstant`) without dropping them. `T` may differ between subjects: the QC report then gives the minimum, median and maximum and bases the per-region ratio on the shortest run.

---

## ROI Subset Definition

`bcx_setup` calls `bcx_define_roisets` interactively, presenting a list of all ROIs in your dataset. `params.filenames.roi_list` and `params.filenames.network_labels` are relative to `params.dirs.root`, or absolute. A `.csv` list is read as text (its first field per line, so ROI numbers stay names); a first line that is not a ROI name of the data while later lines are is taken as a header line and skipped, with a warning. List names that are not in the data at all are reported apart from the ROIs the data diagnosis excluded. You select one or more subsets (e.g., a default-mode network, a salience network) by name or network label. Each subset is independently estimated, QC'd, and exported. Subset definitions are saved in `roi_subsets.mat` and frozen with the rest of the pipeline configuration.

For a scripted setup, set `params.roi_subsets_preset` (a struct array with `.label` and `.roi_names`, a cell of ROI names or `'all'` for whole-brain) and no prompt is shown:

```matlab
params.roi_subsets_preset = struct('label', {'whole_brain'}, 'roi_names', {'all'});
```

---

## Pipeline Architecture

```
bcx_setup
├── params.convert_input_fn  ← format-specific BOLD converter
├── bcx_diagnose_input      ← flag/trim NaN ROIs or subjects
├── bcx_define_roisets      ← interactive ROI subset selection
└── bcx_build_grid          ← build (roi_subset × subject) job list

bcx_run
└── bcx_pipeline
    ├── bcx_checkpoint            ← resume support
    ├── bcx_rdcm_run_single       ← per-subject rDCM via TAPAS, + fit metrics
    │   └── bcx_rdcm_cosine_sim   ← frequency-domain cosine similarity
    ├── bcx_rdcm_splithalf_single      ← split-half rDCM (A1, A2)
    │   └── bcx_split_halves      ← the split itself (shared with FC)
    ├── bcx_fc_single             ← functional connectivity (Section 6b)
    │   └── bcx_split_halves      ← same halves as A1/A2
    ├── bcx_rdcm_qc_group              ← group-level QC tiers (per ROI set)
    ├── [cross-ROI-set advisory]   ← Adv E: tier discordance across ROI sets
    └── [reporting + export]
        ├── bcx_report_qc              ← group QC summary → TXT
        ├── bcx_report_subject         ← per-subject roster / deep-dive → TXT
        ├── bcx_plot_qc_distributions  ← group QC distribution plots → PDF
        ├── bcx_export_manifest        ← run manifest → TXT
        ├── bcx_export_ec              ← EC matrix + qc_metrics + meta → Parquet/CSV/JSON
        ├── bcx_export_fc              ← FC + both halves → Parquet
        ├── bcx_export_splithalf       ← A1/A2 → Parquet
        └── bcx_visual_qc              ← per-subject PDF figures
```

### Results struct

`bcx_pipeline` returns a `results` struct with the following layout:

```
results.grid        {N_roisets × N_subs}   EC output per subject per ROI set
results.fit         {N_roisets × N_subs}   fit metrics (cosine similarity, R²)
results.sh          {N_roisets × N_subs}   split-half EC matrices (A1, A2)
results.fc          {N_roisets × N_subs}   functional connectivity (FC, FC1, FC2)
results.qc          {N_roisets × 1}        group QC summary per ROI set
results.params                              params as used (with run_id, log paths)
results.data_meta                           data.subs and data.ROIs metadata
```

### Functional connectivity

FC is a Pearson correlation over the same ROI timeseries rDCM was fitted to,
computed in a dedicated pass (Section 6b) after the grid loop rather than
inside it. It does not depend on rDCM, so writing it into the per-cell `.mat`
files would invalidate every existing checkpoint for something that costs
milliseconds to recompute.

Half-session FC uses `bcx_split_halves` — the same function
`bcx_rdcm_splithalf_single` uses, including its odd-length trim — so `FC1`/`FC2`
and `A1`/`A2` come from exactly the same timepoints and the EC/FC comparison is
like-for-like. Full-session `FC` is computed on the **untrimmed** timeseries,
matching full-session EC. A session too short to split keeps its full-session
`FC`, with `FC1`/`FC2` absent (NaN rows in `fc1_`/`fc2_`), as it keeps its EC
without `A1`/`A2`.

Raw `r` is stored and exported, never Fisher-z. The transform belongs at the
point of averaging across connections or subjects, matching the existing
`icc_fisher_mean` convention in `bcx_rdcm_qc_group`.

---

## Quality Control

QC is applied per subject within each ROI subset using split-half reliability (ICC), not raw fit alone. **The between-ROI and self-connection partitions are tiered independently.** They can correlate only weakly across subjects, and many subjects then tier differently in the two, so pooling them would discard a nearly independent measurement. Each partition gets its own tier (`tier_offdiag`, `tier_diag` on the qc struct; `qc_tier_offdiag`, `qc_tier_diag` in `qc_metrics_<label>.csv`) and its own inclusion vectors.

**Reliability has a floor, and every figure is referenced to it.** Split-half ICC does *not* start at zero: pairing one subject's first half with a *different* subject's second half shares the parcellation geometry, the prior, and the shrinkage pattern, and still scores well above zero, by an amount that depends on partition and dataset. So each subject's split-half ICC is compared against its own **mismatched-pair null** — 2(N−1) stranger-pairings — and the headline figure is the **chance-corrected reliability**

```
cc = (ICC − null) / (1 − null)      0 = chance, 1 = perfect
```

which is the only reliability figure comparable across partitions and datasets. The decision flow runs in stages:

**Stage 1 — Hard gates** (Tier 0: no usable estimate exists):
- Gate 1a: `cosine_sim_mean < 0` — model inversion failed
- Gate 1b: no reliability estimate in *either* partition (split-half or connection mask unavailable)

Tier 0 is a whole-subject failure and drops the subject from *every* inclusion vector, `include_all` among them. **Scoring at chance is not a hard gate** — see Tier 1.

**Stage 2 — Tier, assigned separately per partition** against that partition's own null:

| Tier | Label | Criterion (null percentile) | Usable for |
|---|---|---|---|
| 3 | **Pass** | ICC ≥ **95th** percentile of its null (p < 0.05) | group + individual |
| 2 | **Marginal** | above the null median, below the 95th (p ≥ 0.05) | group only |
| 1 | **Unreliable** | ≤ **50th** percentile (no better than a stranger-pairing) | nothing — `include_all` only |
| 0 | **Fail** | Gate 1a or 1b triggered, or this partition cannot be scored (see [Known limitations](#known-limitations-in-010)) | nothing at all |

The 95th percentile reads as p < 0.05 only with a null pool of 11 or more subjects: a pool of N gives 2(N−1) stranger pairings, so the percentile moves in steps of 1/(2(N−1)), and under 11 a Pass means the subject beat *every* stranger pairing (about p = 0.20 at N = 3, 0.09 at N = 6). The run logs a warning per partition and ROI set when the pool is that small.

**What tier 2 admits.** Tier 2 means the subject's split-half agreement is above the median of its mismatched-pair (stranger) null but below its 95th percentile. A subject whose two halves are unrelated scores like a stranger pairing, so its null percentile is roughly uniform: it lands in tier 1 or tier 2 about equally often (tier 3 about 5% of the time), and when it lands in tier 2 the group inclusion vector (`include_group_offdiag`, `include_group_diag`: tier ≥ 2) admits it. To keep only subjects reliably better than strangers, use the tier-3 inclusion `include_individual_offdiag` / `include_individual_diag` (in brainconnx-analyze, restrict the bundle to those subjects with `subset_bundle` before the run).

Per-partition counts are on the qc struct as `qc.N_pass_partition` / `_marginal_partition` / `_unreliable_partition` / `_fail_partition`, each a `[between-ROI self]` pair. `qc.subject_tier` retains `min(tier_offdiag, tier_diag)` for a combined analysis that mixes partitions, but nothing in the pipeline uses it by default.

The tier is a **significance** statement — is this subject above chance? It does not, by itself, say whether individual-level analysis is *viable*: on a high-signal cohort every subject can clear the 95th percentile, saturating the tier. So the report adds two figures that do not saturate — a **cohort-level reliability statement** from mean `cc`, and each subject's **`cc` rank within its cohort** — and announces saturation explicitly when most subjects sit in the top percentile bin, rather than printing a column of identical values.

Tier 1 exists so that `include_all` stays a meaningful denominator — the subjects whose full-session fit *and* split halves both succeeded: a subject scoring at chance still produced a valid EC matrix, and hard-excluding it would be a stronger claim than the data supports. Only a failed inversion, or no reliability estimate in either partition (Gate 1b, which also catches halves too short to split), earns Tier 0 for the whole subject.

**Per-connection `ICC_c` describes the usable group, not the cohort.** It is computed over the between-ROI group set (`include_group_offdiag`, tier ≥ 2), subjects selected for low half-to-half disagreement, which lowers the error term; its permutation null is formed on the same subjects and does not undo that selection. This is intended: `ICC_c` answers how reliable each connection is in the group that would be analysed. The self-connection `ICC_c` (`qc.icc_c_diag`) is computed the same way over the self-connection group set (`include_group_diag`), whenever that set has 3 or more subjects.

The absolute thresholds `params.qc.icc_floor` and `params.qc.icc_s_pass` are **obsolete** — the tier is now the null percentile — and setting them logs a warning with no effect. (Per-*connection* `ICC_c` keeps its absolute Cicchetti cuts, for a separate and measured reason given in the report appendix.)

**Stage 3 — Advisory flags** (never change the tier, but accumulate toward `review_recommended`):
- Adv A: `logF` anomalously low (> 2 SD below the reference-set mean)
- Adv B: robust-z outlier on chance-corrected reliability `cc_offdiag`, low tail (`z < -params.qc.outlier_z`)
- Adv C: bias index (`icc_offdiag_masked − pearson_r_masked`) below `params.qc.bias_threshold`
- Adv D: EC matrix Mahalanobis outlier (PCA-reduced)
- Adv E: cross-ROI-set tier discordance, set by `bcx_pipeline` after all ROI sets complete

**Best-determined connection mask.** Some ICC variants are computed on a subset of connections. Connections are ranked by the **mean-shift component of KL(posterior‖prior)**, which within a partition ranks identically to `|posterior mean − prior mean|`. The full KL is *not* used: in an underdetermined fit it is dominated by variance shrinkage, which tracks source-region signal and collinearity rather than connection strength, and the resulting mask came out anti-correlated with between-subject reliability.

**The diagonal is never masked.** Masking monotonically destroys self-connection reliability while it monotonically improves off-diagonal reliability. Selecting top connections attenuates ICC by restriction of range and adds small-sample noise; only the off-diagonal offsets that by shedding a large mass of noise-dominated near-zero connections.

**Mask size is a convention, not an estimate.** Even the largest values of `|μ − μ0|/σ` are far below 1 in a typical fit, so hardly a connection is distinguishable from its prior on any absolute standard, and adaptive thresholding does not help — the distribution is unimodal, so Otsu keeps most connections, far more than the mask sizes at which ICC peaks. The 15% default sits on the plateau of the ICC-vs-size curve for both a large whole-brain and a small ROI set. Do not re-tune it per dataset.

**Between-ROI and self-connections are never pooled into one ICC.** A pooled figure is pinned near 1.00 for every subject — the bimodal prior (−0.5 vs 0) supplies nearly all its between-item variance, so it measures "the diagonal is still on the diagonal". Off-diagonal is also the only partition FC has a counterpart for.

**Group reference set.** Every group-relative statistic a subject is judged against — the robust-z centre and scale, the Adv A `logF` mean/SD, the Adv D PCA basis and the FC-quality flag's centre and scale — is computed over `qc.ref_set`: non-hard-gated subjects that are *also* not below chance in either partition. Tier 1 subjects (at or below chance) are scored against that reference but do not define it, so known-bad estimates cannot widen the distribution and mask genuine outliers.

Two subjects can differ in classification purely because reliability, not fit, drives inclusion — a subject with excellent cosine similarity can still be Marginal if split-half ICC is low.

QC outputs (reports, figures, `qc_metrics_<label>.csv`) are listed under [Outputs](#outputs).

Each visual QC page is ordered verdict → decision → evidence: a partitioned **QC STATUS** header (between-ROI and self tiers, coloured by the stricter); a **reliability row** of two panels showing the cohort's `cc` distribution per partition with this subject marked (coloured by that partition's tier, annotated with `cc`, its null percentile, and its within-cohort rank); a **fit-metric line** (cosine similarity, `corr(sym EC, FC)`, `logF`, each flagged when its advisory fires); and a **matrix row** with the full-session EC beside the functional-connectivity matrix (same network-sorted order, RdBu colormap, network dividers). Subjects flagged Tier 1 in either partition or carrying `review_recommended` also get a **conditional review page** with the split-half EC and FC thumbnail pairs and the EC-vs-FC scatter.

---

## Known limitations in 0.1.0

Each is stated here rather than fixed before the release, because fixing it would change exported values; the fixes come after 0.1.0.

- **Fixed split-half minimum.** `params.splithalf.min_timepoints` (50 per half) is the same whatever the ROI count, although each region's regression has one parameter per ROI, so a large ROI set is fitted from fewer timepoints per parameter.
- **Negative ICCs are stepped up too.** The Spearman-Brown step-up 2r/(1+r) is applied to negative raw ICCs as well, where it is unbounded towards raw −1. An `ICC_c` (or split-half ICC) below 0 therefore has no meaning as a size, and the Fisher-z MEAN of `ICC_c` (`icc_c_mean_offdiag` and its variants) is pulled down at small group sizes; read the median of `qc.icc_c` instead. The `ICC_c` null is likewise centred below zero, with a wide spread, in small groups.
- **Failed inversions still shape others' figures.** Gate-1a subjects (cosine below 0) still enter the other subjects' leave-one-out masks and mismatched-pair null pools, and still receive a `cc` rank (exported in `qc_metrics_<label>.csv`).
- **What Advisory C detects.** `bias_index` subtracts an unstepped Pearson r from a stepped-up ICC. With equal-spread halves it is never negative, so the −0.10 cut flags a between-half SCALE mismatch (one half's spread several times the other's), and how large a mismatch it takes depends on r.
- **Tier 0 is not only a hard gate.** A partition that cannot be scored (no ICC or percentile, or a null pool under 3) also gets tier 0, although the subject is not hard-gated: it stays in `include_all`, can enter the reference set, and counts in `N_fail_partition` and the pooled `N_fail`. The reports and the visual QC label such a partition **NO ICC** (FAIL is the hard gate only) and list the subject under SUBJECTS TO CHECK.
- **Advisory D under-flags reference subjects.** Reference-set subjects are scored against a mean, PCA basis and covariance estimated from themselves (in sample), so they are flagged well below the nominal rate; effectively only tier-1 subjects are tested. Advisory only.
- **Advisory A can flag short scans.** `logF` grows with the number of data points, so where scan length varies (volumes kept after scrubbing) a low `logF` may mark a short scan rather than a poor fit.
- **`directionality_nontrivial` is optimistic.** It is true when at least one connection pair survives Benjamini-Hochberg among the `mask_c` pairs, and `mask_c` selects pairs by group-mean strength, which favours large forward-minus-reverse differences.
- **Untested options.** Sparse rDCM (`params.rdcm.est_method = 2`) and the structural prior argument of `bcx_rdcm_run_single` (`A_prior`) are untested; `A_prior` is not reachable from params (no pipeline caller passes it).

---

## Outputs

All outputs are written to `params.dirs.output/export/`:

```
export/
├── ec_<label>.parquet       ← EC matrix (subjects × connections, float64)
├── fc_<label>.parquet       ← full-session FC (same layout as ec_)
├── fc1_<label>.parquet      ← FC first half
├── fc2_<label>.parquet      ← FC second half
├── a1_<label>.parquet       ← split-half 1 EC
├── a2_<label>.parquet       ← split-half 2 EC
├── ec_<label>_labels.csv    ← connection labels (ROIj->ROIi, column-major)
├── qc_metrics_<label>.csv   ← per-subject QC (tiers, inclusion, cc, sh_available)
├── <label>_meta.json        ← consolidated bundle provenance
├── qc_report_<run_id>.txt   ← group QC text report
├── subject_roster_<label>_<run_id>.txt        ← per-subject roster (if enabled)
├── subject_report_<sub_id>_<label>_<run_id>.txt ← deep-dive (deep_dive_ids)
├── features_<label>_<offdiag|self>_<group|individual>.csv ← feature sets per partition
├── manifest_<run_id>.txt    ← run manifest (provenance summary)
└── qc_figures/
    ├── qc_dist_<label>_<run_id>.png   ← group-level QC distributions
    └── qc_<sub_id>_<run_id>.pdf       ← per-subject visual QC
```

**One file-name rule.** In every name above, `<label>` is `matlab.lang.makeValidName` of the ROI-set label (`net-a` → `net_a`, `7net` → `x7net`) and `<sub_id>` is the subject's bundle `subject_id` (`bcx_subject_id`, below) with any character outside `[A-Za-z0-9_-]` replaced by `_`, so a figure, roster, deep-dive or PDF names the same ROI set and subject as the bundle files. Labels and ids that already satisfy both (`whole_brain`, `DMN`, `sub-01`) are used as they are. The `subject_id` column of the `features_` CSVs is the bundle's `subject_id` too.

The manifest's header records the code version: `Code version : brainconnx-estimate <version>` (from `bcx_version`, so it holds without git), then the full git commit of the folder holding `bcx_pipeline.m` and whether that tree has uncommitted changes (`Code dirty : yes` also when an untracked `bcx_*.m` sits in that folder, since it runs; other untracked files such as `set_params.m` do not count). The manifest is meant to be shared: its parameters section prints paths relative to `params.dirs.root` (by folder name when outside it) and subject-id lists (`include_subs`, `report.deep_dive_ids`) by their count. Both git lines read `unavailable` when git is missing or that folder is not the top level of a repository (a release download, or the code copied into another repository). It also records the TAPAS version (from TAPAS's own version function) and the rDCM version (the first version line of the rDCM `CHANGELOG.md`), each `unknown` when it cannot be read.

`results_<run_id>.mat` is saved before the reports and figures, so a run that crashes while plotting keeps its results.

**Matrix format & convention.** The six feature matrices are Parquet, subjects × connections, native float64 — lossless, so there is no export-precision convention. Columns are ordered column-major, source-grouped: column `k` corresponds to label `k`, `ROIj->ROIi` where `A(i,j)` = source `j` → target `i`, matching the vectorisation `A(:)'` applied to TAPAS output.

**FC layout is identical to EC**, so column `k` of any FC file (`fc_`/`fc1_`/`fc2_`) and column `k` of `ec_` are the same ROI pair. FC is symmetric, so the `N²` layout stores every connection twice — reader parity with EC is worth more than the disk. FC diagonals are self-correlation `= 1`.

**Row alignment.** `ec_`, `fc_`, `fc1_`, `fc2_`, `a1_`, `a2_` and `qc_metrics_` share subject order, subject count, and subject-ID derivation, so they join on `subject_id` or by position. A subject whose EC, FC or split-half is unavailable keeps its row and carries `NaN` across the connection columns, never a dropped or reordered row. `qc_metrics_<label>.csv` carries `sh_available` so consumers can test a flag rather than probe for `NaN`.

**Subject IDs** come from `params.sub_id_pattern`, applied by `bcx_subject_id` (one rule for all three exporters). If the pattern does not match, `bcx_extract_subid` falls back to the filename stem up to the first underscore; a run logs one warning with the number of such subjects at its start (the ids at `params.verbose` ≥ 2). The pattern drops a condition suffix on purpose (`sub-01_condB` → `sub-01`), so the bundles of two conditions join on the same `subject_id`. With `params.input.ses_in_id = true` the id keeps the session (`sub-01_ses-2`), so two sessions of one subject are two rows; such ids pair only with runs that also set `ses_in_id`. To pair one subject's sessions across runs (one run per session), leave `ses_in_id` false. The untruncated string is preserved as the `subject_id_raw` column in `qc_metrics_<label>.csv`.

**Refused before the run starts.** `bcx_pipeline` checks the configuration before it computes anything, so a run is not lost to a configuration error (decision D38): two subjects that would share an export `subject_id` (`bcx_pipeline:duplicateSubjectId`), two ROI sets whose labels give the same export file name after `matlab.lang.makeValidName` (`DMN 1` and `DMN1`, `a-b` and `a_b`; `bcx_pipeline:roiSetFileCollision`), and a ROI name containing `->`, the separator of the connection labels (`bcx_pipeline:roiNameArrow`). The exporters refuse duplicate ids too (`bcx_subject_id:duplicateId`), before writing a file.

**A malformed cell is one subject's error.** A cell the exporter cannot read (an EC cell without `A`, an FC or split-half matrix of the wrong size, `A1` without `A2`) gets a `WARNING` line in the pipeline log naming the ROI set and row, and a NaN row in that matrix; the export goes on and the run summary lists the rows. Its `qc_metrics_` row is unchanged (QC runs before the export), so `sh_available` can read 1 beside NaN `a1_` / `a2_` rows; pipeline 2 drops non-finite rows by value.

### Drawing the plots later

A run with `params.report.skip_plots = true` (the cluster template's setting) writes no figures. To draw them afterwards from the run folder:

```matlab
S = load('<run folder>/results_<run_id>.mat');
r = load('<run folder>/roi_subsets.mat');
bcx_visual_qc(S.results, S.results.params, r.roi_subsets);
bcx_plot_qc_distributions(S.results, S.results.params, r.roi_subsets);
```

`roi_subsets.mat` is the name in `params.filenames.roi_subsets`. The figures go to `export/qc_figures/` under `S.results.params.dirs.output`; if the run folder has moved since the run, set that field to its new place first. `bcx_visual_qc` also reads the network labels (`params.filenames.network_labels`) and the ROI list (`params.filenames.roi_list`) relative to `S.results.params.dirs.root`: if the workspace has moved, set `dirs.root` too, or the network-sorted blocks are skipped (with a warning).

---

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `params.rdcm.dt` | *(required)* | TR in seconds |
| `params.rdcm.est_method` | `1` | `1` = ridge regression, `2` = sparse rDCM (**untested in 0.1.0**: no test runs it) |
| `params.splithalf.min_timepoints` | `50` | Minimum timepoints per half for reliability |
| `params.splithalf.exclude_diagonal` | `false` | Reserved; has no effect in 0.1.0 (nothing reads it; the between-ROI and self-connection partitions are always scored separately, see Quality Control) |
| `params.splithalf.store_half_fits` | `false` | Reserved; has no effect in 0.1.0 (nothing stores the half fits, so the deep-dive reports' half-session section says they are not stored) |
| `params.qc.icc_floor` | *(obsolete)* | Removed: the subject tier is now the null percentile, not an absolute cut. Setting it warns and has no effect. |
| `params.qc.icc_s_pass` | *(obsolete)* | Removed: see `icc_floor`. |
| `params.qc.icc_c_fail` | `0.40` | Per-connection `ICC_c` Fail threshold (absolute cuts retained here — see report appendix) |
| `params.qc.icc_c_pass` | `0.60` | Per-connection `ICC_c` Pass threshold |
| `params.qc.bias_threshold` | `-0.10` | Advisory C bias index threshold |
| `params.qc.outlier_z` | `3.5` | Robust z-score cut on `cc_offdiag`, low tail (Adv B) |
| `params.qc.adv_d_pca_variance` | `0.90` | PCA variance retained for Advisory D |
| `params.qc.adv_d_alpha` | `0.025` | Mahalanobis chi² tail for Advisory D |
| `params.qc.mask_method` | `'top_quartile'` | `'top_k'` or `'top_quartile'` connection masking |
| `params.qc.mask_k` | `1000` | Connections retained when `mask_method = 'top_k'` |
| `params.qc.mask_p` | `0.85` | Keeps the top `1-p` (15%) of between-ROI connections |
| `params.qc.mask_min_connections` | `20` | Minimum connections retained by the mask |
| `params.export.include_marginal` | `true` | Unused in 0.1.0: not read by the exporters: every subject is exported, with its tiers and inclusion flags in `qc_metrics_<label>.csv` |
| `params.filenames.network_labels` | *(unset: no labels)* | Network label per ROI (one per line, in the order of the full ROI list), relative to `params.dirs.root` or absolute; sorts the visual-QC matrices into network blocks. `bcx_convert_xcpd` can write it (`write_network_labels`) |
| `params.report.skip_plots` | `false` | Skip figure generation (for headless cluster nodes; `true` in the cluster template) |
| `params.report.subject_roster` | `true` | Write per-subject roster via `bcx_report_subject` |
| `params.report.deep_dive_ids` | `{}` | Subject IDs for single-subject deep-dive reports |
| `params.report.pdf_content` | `'image'` | Visual-QC PDF pages as images (`'image'`, about a second a page) or vector graphics (`'vector'`; review pages then slow with the ROI count, about 12 s a page at 100 ROIs) |
| `params.report.pdf_dpi` | `150` | Resolution of image PDF pages |
| `params.roi_subsets_preset` | *(unset)* | ROI subsets for a scripted setup (no prompt); see ROI Subset Definition |
| `params.diagnose_ROIs` | `'exclude_ROI'` | `'exclude_ROI'` or `'exclude_sub'` for bad ROI handling |
| `params.include_subs` | `{}` | Subject ID whitelist — **not yet wired up**; no code reads it |
| `params.verbose` | `2` | Log verbosity level (0–3) |
| `params.log_mode` | `'both'` | `'console'`, `'file'`, or `'both'` |

---

## Cluster Resumption

The checkpoint system (`bcx_checkpoint.m`) writes a log of completed job tokens (`rs<i>_sub<j>`) to `logs/checkpoint_<run_id>.log`. On resubmission, completed tokens are skipped automatically and their results read from `cells/<token>.mat`; a token marked complete whose `.mat` file is missing is logged as a warning and estimated again, and so is a loaded cell whose subject or ROI count is not its job's (the `run_id` stays the same). To force a clean restart, delete the checkpoint file:

```bash
rm /scratch/youruser/bcx-output/logs/checkpoint_<run_id>.log
```

The fresh run starts a new `pipeline_<run_id>.log` and keeps the old one as `pipeline_<run_id>_<yyyymmdd_HHMMSS>.log` (its last-modified time); it never overwrites a log.

The `run_id` (`bcx_build_grid.m`) is a short hash of three things: the ROI subset labels (sorted), the estimation method (`params.rdcm.est_method`) and the subject ids (sorted). Changing any of them generates a new `run_id` and a fresh checkpoint. Nothing else enters the hash: changing which ROIs a subset label holds, or any other setting, keeps the same `run_id`, so delete the checkpoint file (above) before resubmitting such a change. A loaded cell with another subject or another ROI count is re-estimated, but a same-sized subset with other ROIs, or a re-conversion with another TR or `min_timepoints`, is not detected: completed jobs from the old configuration are then skipped.

---

## File Index

| File | Role |
|---|---|
| `set_params_TEMPLATE.m` | Parameter template — copy and fill in as `set_params.m` |
| `set_params.m` | Your local parameters — you create it from the template (git-ignored; not in the repo) |
| `set_params_pipeline_TEMPLATE.m` | Cluster override template (logging, verbosity, plotting; no paths) |
| `bcx_setup.m` | Phase 1 setup script (run locally, interactive unless `params.roi_subsets_preset` is set) |
| `bcx_run.m` | Phase 2 runner (run on cluster or locally) |
| `bcx_pipeline.m` | Main estimation loop |
| `bcx_build_grid.m` | Job grid constructor |
| `bcx_rdcm_run_single.m` | Single-subject rDCM wrapper (also computes the fit metrics) |
| `bcx_rdcm_splithalf_single.m` | Split-half rDCM estimation (A1, A2) |
| `bcx_split_halves.m` | The timeseries split — shared by split-half and FC |
| `bcx_fc_single.m` | Functional connectivity (full session + both halves) |
| `bcx_rdcm_qc_group.m` | Group-level QC tiering |
| `bcx_checkpoint.m` | Checkpoint read/write for cluster resumption |
| `bcx_export_ec.m` | EC matrix → Parquet; also writes `qc_metrics_` CSV and the consolidated `_meta.json` |
| `bcx_export_fc.m` | FC full session + both halves → Parquet |
| `bcx_export_splithalf.m` | Split-half A1/A2 → Parquet |
| `bcx_write_conn_parquet.m` | Shared subjects × connections Parquet writer used by all three exporters |
| `bcx_export_manifest.m` | Run manifest writer (provenance summary) |
| `bcx_report_qc.m` | Group QC text report writer |
| `bcx_report_subject.m` | Per-subject roster and deep-dive report writer |
| `bcx_plot_qc_distributions.m` | Group-level QC distribution plots |
| `bcx_visual_qc.m` | Per-subject visual QC PDF generator |
| `bcx_network_sort.m` | Sorts ROIs into contiguous network blocks for the visual-QC plots |
| `bcx_define_roisets.m` | Interactive ROI subset selector |
| `bcx_diagnose_input.m` | NaN/missing ROI diagnostic and trimmer |
| `bcx_connection_labels.m` | Connection label generator |
| `bcx_rdcm_cosine_sim.m` | Frequency-domain cosine similarity of the rDCM fit |
| `bcx_convert_tsv.m` | Input converter: one ROI-timeseries table per subject (TSV / CSV / `.1D`) |
| `bcx_convert_xcpd.m` | Input converter: XCP-D parcellated series, with the censoring guard |
| `bcx_convert_conn.m` | Input converter: CONN toolbox ROI files, applying `conditionweights` |
| `bcx_convert_onesubmat.m` | Input converter: one `.mat` file per subject |
| `bcx_convert_common.m` | Shared reader and checks of the four converters |
| `bcx_cifti_series_step.m` | Header-only CIFTI-2 reader: the series step (TR) of a `.ptseries.nii`, for `bcx_convert_xcpd` |
| `bcx_version.m` | The brainconnx-estimate version (`'0.1.0'`), for the manifest and the converter record |
| `bcx_code_version.m` | Git commit and dirty flag of the pipeline code (or of a source folder), for the manifest and the converter record; only for a repository's top level |
| `bcx_path_guard.m` | Lets SPM12's FieldTrip `compat/matlablt*` folders remove themselves from the path when they shadow MATLAB functions the pipeline and its figures use (other copies of those names are left alone) |
| `bcx_check_roiset_labels.m` | Refuses ROI sets whose export file labels collide; run by `bcx_setup` and at `bcx_pipeline`'s start |
| `bcx_read_roi_list.m` | Reads `params.filenames.roi_list` (names as text, a header line skipped with a warning), for `bcx_define_roisets` and `bcx_visual_qc` |
| `bcx_extract_subid.m` | Subject ID extraction utility |
| `bcx_subject_id.m` | The export's subject-id rule (pattern, plus the session with `ses_in_id`), shared by the three exporters; refuses duplicate ids |
| `bcx_log.m` | Logging utility |
| `brainconnx-analyze/` | brainconnx-analyze, the Python half: reads the `export/` folders this pipeline writes — see [brainconnx-analyze/README.md](brainconnx-analyze/README.md) |
| `LICENSE`, `CITATION.cff`, `CHANGELOG.md` | Licence (GPL-3.0-or-later), citation metadata for both pipelines, release notes |
| `tests/matlab/bcx_smoke.m` | Synthetic end-to-end smoke run (needs TAPAS on the path) |
| `tests/matlab/bcx_smoke_convert.m` | The smoke run's synthetic input converter (also used by the QC-figures tests) |
| `tests/matlab/test_*.m` | `matlab.unittest` suite on synthetic fixtures (`bcx_test_fixtures.m`): the four converters, setup's input checks and converter record, the version and code-commit provenance, the FieldTrip path guard, the visual-QC PDF options, the results save before plotting, the manifest's version lines, and the run-robustness guards (`test_bcx_run_guards`: refused overrides, the resume banner, a missing cell file, the kept log, the small-null-pool warning), the QC-summary value fixes of 0.1.0 (`test_bcx_qc_value_fixes`: triangle pairing, the diagonal ICC_c and posterior means, FC for a session too short to split), and the export fixes of 0.1.0 (`test_bcx_export_fixes`: the subject-id rule and `ses_in_id`, the run-start refusals, NaN rows for malformed cells, the dirty flag), and the input fixes of 0.1.0 (`test_bcx_input_fixes`: ragged and numeric-header tables, the ROI-list and label paths, the converter checks, the setup and override refusals, the resume cell check). Run `runtests('tests/matlab')` from the repo root; `test_bcx_qc_figures` skips its pipeline-run tests without TAPAS on the path |

---

## Renamed before 0.1

Every pipeline-1 function was renamed on 2026-10-23, with no compatibility aliases: the old names stop working. Functions that call TAPAS or compute on rDCM posteriors and priors are `bcx_rdcm_*`; the rest are `bcx_*`. Warning and error identifiers changed with their functions (for example `rdcm_qc_group:staleCells` → `bcx_rdcm_qc_group:staleCells`), so update any `warning('off', …)` in your scripts. The files pipeline 2 reads (`export/`) keep their names.

| Old | New |
|---|---|
| `rdcm_setup` | `bcx_setup` |
| `run_rdcm_pipeline` | `bcx_run` |
| `rdcm_pipeline` | `bcx_pipeline` |
| `rdcm_run_single` | `bcx_rdcm_run_single` |
| `rdcm_splithalf_single` | `bcx_rdcm_splithalf_single` |
| `rdcm_cosine_sim` | `bcx_rdcm_cosine_sim` |
| `rdcm_qc_group` | `bcx_rdcm_qc_group` |
| `rdcm_<name>` (every other function, e.g. `rdcm_log`, `rdcm_extract_subid`) | `bcx_<name>` |
| `rdcm_fitmetrics_single`, `rdcm_export_csv`, `set_params_cluster_TEMPLATE` | removed (no callers) |
| `rdcm_input.mat`, `rdcm_grid.mat`, `rdcm_params.mat` | `bcx_input.mat`, `bcx_grid.mat`, `bcx_params.mat` (template defaults; `bcx_run` still finds `rdcm_params.mat`) |
| `rdcm_manifest_<timestamp>.txt` | `manifest_<run_id>.txt` |
| `logs/rdcm_setup_<timestamp>.log` | `logs/setup_<timestamp>.log` |
| default output folder `rdcm-output` | `bcx-output` |

`set_params_TEMPLATE.m` and `set_params_pipeline_TEMPLATE.m` keep their names: the code finds your `set_params.m` and `set_params_pipeline.m` by file name.

---

## Citation

Cite brainconnx with the metadata in [CITATION.cff](CITATION.cff), and also cite the TAPAS rDCM toolbox papers it builds on:

- Frässle, S. et al. (2017). Regression DCM for fMRI. *NeuroImage*, 155, 406–421.
- Frässle, S. et al. (2018). A generative model of whole-brain effective connectivity. *NeuroImage*, 179, 505–529.
- Frässle, S. et al. (2021). Regression dynamic causal modeling for resting-state fMRI. *Human Brain Mapping*, 42(7), 2159–2180. https://doi.org/10.1002/hbm.25357

---

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later); see [LICENSE](LICENSE). This is consistent with the TAPAS toolbox license terms.
