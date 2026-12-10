function params = set_params() %#ok<FNDEF> renamed to set_params.m when copied
%% set_params — brainconnx-estimate (rDCM) configuration
%{
INSTRUCTIONS: Copy set_params_TEMPLATE.m and save the copy as set_params.m
Add set_params.m to your .gitignore. Edit set_params.m with your real paths
and settings. Never edit set_params_TEMPLATE.m directly.

set_params.m is the single source of truth for a pipeline run. It is called
by bcx_setup, which saves a frozen copy (bcx_params.mat) into the output
directory. bcx_run loads that frozen copy, then optionally patches
cluster paths by looking for set_params_pipeline.m.
%}

%% ===================================================================
% SECTION 0: ROOT FOLDER & COMMON INPUTS
%% ===================================================================

% Root folder--must contain:
% - BOLD data folder
% - ROI list ordered as per BOLD data (TSV or CSV), unless roi_list is ''
params.dirs.root = '/path/to/your/workspace';

% ROI list (TXT or CSV). Set to '' to use the ROI names the converter
% returns (e.g. an atlas TSV header).
params.filenames.roi_list = 'your_roi_labels.csv';

% Network/community labels for each ROI, same order as roi_list.
% Used for network-sorted QC figures. Leave as '' if not available.
params.filenames.network_labels = 'your_network_labels.csv';

%% ===================================================================
% SECTION 1: INPUT CONVERSION
%% ===================================================================

% Name of the input conversion function to call during bcx_setup: one of
% the four shipped converters below, or your own (on the MATLAB path, with
% the signature data = my_convert_fn(params), returning Yall,
% all_roi_names, subject_ids; see README "Input Converters").
% Converter options go in params.input; paths are relative to
% params.dirs.root (or absolute). Uncomment ONE block.
params.convert_input_fn = 'bcx_convert_tsv';

% --- bcx_convert_tsv: one table per subject (BIDS *_timeseries.tsv, CSV,
% C-PAC .1D). TR from the JSON sidecar, else params.rdcm.dt.
params.input.dir     = 'timeseries';
params.input.pattern = '**/*_timeseries.tsv';   % .tsv | .csv | .1D | .txt
% params.input.roi_names_file = 'roi_names.txt'; % no header / C-PAC Mean_1 ...
% params.input.ses_in_id = false;               % true: id gets _ses-<x>

% --- bcx_convert_xcpd: XCP-D output (refuses censored series). Run the
% survey first (survey = true; s = bcx_convert_xcpd(params) prints counts
% only), choose drop_rois / empty_parcels / min_volumes, then convert one
% session per run folder.
% params.convert_input_fn = 'bcx_convert_xcpd';
% params.input.dir   = 'derivatives/xcp_d';
% params.input.atlas = '4S256Parcels';          % required: the atlas entity
% params.input.task  = 'rest';
% params.input.ses   = '1';                     % one session per run folder
% params.input.run   = '';  params.input.space = '';
% params.input.acq   = '';                      % exact; '800' refuses acq-800VARIANT*
% params.input.acq_variants = 'exclude';        % 'include': keep acq-<acq>VARIANT*
% params.input.subject_list = '';               % text file, one label per line
% params.input.require_source_tr = false;       % true: no TR in the data -> error
% params.input.drop_rois = {};                  % e.g. {'Cerebellum_1'}: dropped from every run
% params.input.empty_parcels = 'keep';          % 'exclude_run': drop runs with an empty parcel
% params.input.min_volumes = [];                % N, or 'splithalf': shorter runs excluded
% params.input.survey = false;                  % true: counts only, nothing converted
% params.input.allow_censored = false;          % not recommended
% params.input.write_network_labels = false;    % true: write network labels to
%                                               % params.filenames.network_labels
% params.input.ses_in_id = false;               % true: id gets _ses-<x>

% --- bcx_convert_conn: CONN toolbox project (applies conditionweights)
% params.convert_input_fn = 'bcx_convert_conn';
% params.input.dir       = 'conn_project';      % the conn_<name>/ folder
% params.input.condition = 1;                   % index, or a condition name
% params.input.project_file = '';               % default: conn_<name>.mat next to dir
% params.input.subject_map = '';                % CSV Subject###,<id>; set
%                                               % params.sub_id_pattern to match the ids whole
% params.input.roi_include = '';                % regexp: keep only these entries
% params.input.allow_noncontiguous = false;     % not recommended

% --- bcx_convert_onesubmat: one .mat per subject
% params.convert_input_fn = 'bcx_convert_onesubmat';
% params.input.dir       = 'mats';
% params.input.pattern   = '*.mat';
% params.input.var_y     = 'y';                 % [T x R]
% params.input.var_names = 'roi_names';         % or params.input.roi_names_file
% params.input.var_tr    = '';                  % optional TR variable (seconds)
% params.input.roi_names_file = '';             % wins over var_names
% params.input.ses_in_id = false;               % true: id gets _ses-<x>

% Subject ids are matched in file names by this pattern (tsv, xcpd,
% onesubmat; CONN uses Subject###):
params.sub_id_pattern = 'sub-[A-Za-z0-9]+';

%% ===================================================================
% SECTION 2: OUTPUT DIRECTORIES
%% ===================================================================

% Root output directory. All pipeline outputs go here.
params.dirs.output = fullfile(params.dirs.root, 'bcx-output');

% Logs and checkpoint files (default: subdirectory of output).
params.dirs.logs = fullfile(params.dirs.output, 'logs');

%% ===================================================================
% SECTION 3: OUTPUT FILENAMES
% (relative to params.dirs.output — do not include the full path)
%% ===================================================================

params.filenames.data_mat    = 'bcx_input.mat';
params.filenames.roi_subsets = 'roi_subsets.mat';
params.filenames.grid_mat    = 'bcx_grid.mat';
params.filenames.params_mat  = 'bcx_params.mat';  % bcx_run looks for this name

%% ===================================================================
% SECTION 4: rDCM ESTIMATION SETTINGS
%% ===================================================================

% TR in seconds — must match your BOLD data: bcx_setup stops if any
% subject's TR (Y.dt, the one TAPAS uses) differs from it by more than 1 ms.
params.rdcm.dt = 0.0; % <-- SET THIS: your acquisition TR in seconds

% Estimation method:
% 1 = ridge regression rDCM (faster)
% 2 = sparse rDCM (slower, optimises sparsity; UNTESTED in 0.1.0)
params.rdcm.est_method = 1;

%% ===================================================================
% SECTION 5: SUBJECT FILTERING (applied at grid-build time)
%% ===================================================================

% Subjects to include in this pipeline run.
% Set to {} to include all subjects in data.Yall.
% Set to a cell array of subject ID strings to restrict the run:
% params.include_subs = {'sub-01', 'sub-02'};
% This is the soft-exclusion mechanism — it does not require re-running
% the input conversion step.
%
% WARNING: not yet wired up. No code currently reads params.include_subs;
% bcx_build_grid enumerates every subject in data.Yall regardless. Setting
% it has no effect until grid construction honours it.
params.include_subs = {};

%% ===================================================================
% SECTION 6: ROI DIAGNOSIS STRATEGY
%% ===================================================================

% What to do when a subject has non-numeric/NaN values in one or more ROIs:
% 'exclude_ROI' Remove the problem ROI(s) from all subjects (default)
% 'exclude_sub' Remove the problem subject(s) from the dataset
params.diagnose_ROIs = 'exclude_ROI';

%% ===================================================================
% SECTION 7: SPLIT-HALF RELIABILITY SETTINGS
%% ===================================================================

params.splithalf.exclude_diagonal = false; % reserved; has no effect in 0.1.0
params.splithalf.min_timepoints   = 50;
params.splithalf.store_half_fits  = false; % reserved; has no effect in 0.1.0
                                           % (nothing stores the half fits)

%% ===================================================================
% SECTION 8: QC THRESHOLDS
%% ===================================================================

% --- Hard gates (Tier 0) ---------------------------------------------
% Two conditions hard-gate a subject, i.e. drop it from EVERY inclusion
% vector including include_all. Neither is user-configurable:
%   Gate 1a: full-session cosine_sim_mean < 0  (model inversion failed)
%   Gate 1b: no reliability estimate in EITHER partition (between-ROI and
%            self-connection ICC_s both NaN); one partition alone being
%            unavailable does not hard-gate
% Scoring at chance (null percentile <= 50%) is NOT a hard gate — that is
% Tier 1, below.

% --- Best-determined connection mask ---------------------------------
% Selects which connections enter the "masked" ICC variants. Connections are
% ranked by the mean-shift component of KL(posterior||prior), which within a
% partition is equivalent to ranking by |posterior mean - prior mean|: high
% when the data moved the estimate far from where the prior put it.
%
% The CRITERION is not user-configurable — see MASK CRITERION in
% bcx_rdcm_qc_group.m for why the mean-shift term alone rather than the full KL,
% and why not |mu|/sigma. Only the size and shape of the mask are set here.
%
% Diagonal and off-diagonal are ranked and sized within their own
% partitions, never pooled, so the large off-diagonal pool cannot starve
% the N-entry diagonal pool.

% 'top_k'        — keep the top K connections. Set params.qc.mask_k
%                  (default: 1000, per Frässle & Stephan 2022).
% 'top_quartile' — keep the top (1 - mask_p) fraction.
%
% SIZE IS A CONVENTION, not an estimate. No absolute cut exists: even the
% largest values of |mu - mu0|/sigma are far below 1, i.e. hardly a
% connection in a typical resting-state fit is distinguishable from its
% prior. Adaptive thresholding does not help — the distribution is unimodal,
% so Otsu keeps most connections, far more than the sizes at which ICC peaks.
% The 15% default sits on the plateau of the ICC-vs-size curve for both a
% large whole-brain and a small ROI set. Treat it as a fixed convention;
% re-tuning it per dataset optimises the statistic you report.
%
% The DIAGONAL IS NEVER MASKED, whatever is set here — masking it destroys
% self-connection reliability rather than improving it. See MASK SCOPE in
% bcx_rdcm_qc_group.m.

% For per-subject ICC (ICC_s): mask is built from the individual
% subject's full-session A matrix.
% For per-connection ICC (ICC_c): mask is built from the group-mean
% full-session A matrix (include_group subjects only). The mask is
% used only when computing a summary mean ICC_c; individual
% per-connection ICC values are computed for all connections regardless.
params.qc.mask_method          = 'top_quartile'; % 'top_k' | 'top_quartile'
params.qc.mask_k               = 1000;  % used only when method='top_k'
params.qc.mask_p               = 0.85;  % keep the top 15% — see note above
params.qc.mask_min_connections = 20;

% --- Per-subject ICC thresholds (ICC_s) ------------------------------
% ICC_s is the Spearman-Brown-corrected ICC(3,1) between the two split-half
% A matrices. Six variants are computed per subject: {all, offdiag, diag}
% x {unmasked, best-determined}; the diagonal pair are identical because the
% diagonal is never masked. Tiers use the best-determined (masked) variants:
% ICC_offdiag_masked for the between-ROI tier, ICC_diag_masked for the
% self-connection tier, each against its own null (below). The two are never
% pooled into one number.

% Tier assignment — NULL-REFERENCED, and computed separately per partition.
% There is nothing to configure here. Split-half ICC has a floor of roughly
% 0.4-0.7 (pairing one subject's first half with a DIFFERENT subject's second
% half scores that high), and the floor varies by partition and by ROI set, so
% an absolute threshold means different things in different places. Each
% subject is scored against its own mismatched-pair null instead:
%
%   pct <= 50%  -> Tier 1 (UNRELIABLE in that partition; include_all only)
%   pct <  95%  -> Tier 2 (MARGINAL — above chance, not significantly)
%   pct >= 95%  -> Tier 3 (PASS — above chance at p < 0.05)
%
% Between-ROI connections and self-connections get INDEPENDENT tiers: they
% correlate only weakly across subjects, and a subject unreliable in one is
% not thereby unreliable in the other.
%
% params.qc.icc_floor and params.qc.icc_s_pass are OBSOLETE. They were
% Cicchetti test-retest bands, which assume a floor of zero. bcx_rdcm_qc_group
% logs a warning if they are still set, and ignores them.

% Inclusion vectors produced by bcx_rdcm_qc_group:
% include_all                          — every subject with a valid inversion.
%                                        Use as a denominator, NOT as a sample.
% include_group_offdiag / _diag        — Tier 2 + 3, per partition
% include_individual_offdiag / _diag   — Tier 3 only, per partition

% --- Per-connection ICC thresholds (ICC_c) ---------------------------
% ICC_c is the ICC(3,1) computed per connection across include_group
% subjects, with Spearman-Brown correction. Computed for all off-diagonal
% connections; best-determined mask applied only to the summary mean ICC_c.
% Tier assignment is stored and reported only — does not affect subject
% inclusion.

% ICC_c < icc_c_fail                  -> connection unreliable
% icc_c_fail <= ICC_c < icc_c_pass    -> connection marginal
% ICC_c >= icc_c_pass                 -> connection reliable
params.qc.icc_c_fail = 0.40;
params.qc.icc_c_pass = 0.60;

% --- Advisory flag thresholds -----------------------------------------
% Advisories never change a subject's tier. Advisory B is an alias of the
% robust-z outlier test below; it no longer caps a subject at Tier 2.
params.qc.bias_threshold    = -0.10; % Advisory C: bias index threshold
params.qc.outlier_z         = 3.5;   % Robust z on cc_offdiag, low tail (Adv B)
params.qc.adv_d_pca_variance = 0.90; % Advisory D: PCA variance retained
params.qc.adv_d_alpha        = 0.025;% Advisory D: Mahalanobis chi-squared tail

% NOTE: group statistics behind Advisories A, B and D are computed over
% qc.ref_set — non-hard-gated subjects that are ALSO not below chance in
% either partition (not Tier 1) — so that known-unreliable subjects cannot
% widen the reference distribution and mask genuine outliers.

% NOTE: there is no motion gate. bcx_rdcm_qc_group.m does not read
% params.qc.fd_threshold or fd_prop_threshold; setting them has no effect.
% Filter on motion before conversion (leave those runs out of the input, or
% for XCP-D input list the subjects to keep in params.input.subject_list);
% params.include_subs is not wired up (SECTION 5).

%% ===================================================================
% SECTION 9: EXPORT SETTINGS
%% ===================================================================

% Not read by the exporters: every subject is exported, with its tiers and
% inclusion flags in qc_metrics_<label>.csv; filter on those.
params.export.include_marginal = true;   % UNUSED in 0.1.0: nothing reads it

%% ===================================================================
% SECTION 10: REPORTING SETTINGS
%% ===================================================================

params.report.skip_plots      = false; % true on headless cluster nodes
params.report.subject_roster  = true;  % write per-subject roster
params.report.deep_dive_ids   = {};    % subject IDs for deep-dive reports
params.report.pdf_content     = 'image'; % visual-QC PDF pages: 'image' (fast) or 'vector' (slow)
params.report.pdf_dpi         = 150;   % image page resolution (pdf_content = 'image')

%% ===================================================================
% SECTION 11: LOGGING AND VERBOSITY
%% ===================================================================

params.verbose  = 2;
params.log_mode = 'both';

end