function [results, run_status] = bcx_pipeline(params, data, roi_subsets, grid)
%% bcx_pipeline
%{
Outer pipeline loop for the rDCM effective connectivity + reliability
analysis. This is the main entry point for both local and cluster runs.

The pipeline iterates over a 2-level grid:
  Level 1: ROI subsets
  Level 2: Subjects (data.Yall)

For each (ROI subset, subject) combination, the pipeline:
  1. Extracts the subject BOLD timeseries for the current ROI subset
  2. Runs full-session rDCM via bcx_rdcm_run_single [RESTING-STATE]
  3. Computes model fit metrics (inside bcx_rdcm_run_single)
  4. Runs split-half reliability via bcx_rdcm_splithalf_single
  5. Saves per-cell results to disk (params.dirs.output/cells/)
  6. Marks the grid index as complete in the checkpoint file

After the full grid is complete:
  Section 6b — Functional conn.: bcx_fc_single per cell (see below)
  Section 7 — Group QC       : bcx_rdcm_qc_group per ROI set
  Section 8 — Cross-net flags : Adv E (cross-ROI-set tier discordance)
  Section 9 — Save results    : results_<run_id>.mat, before any figure,
                                so a crash while plotting keeps the results
  Section 10 — Reporting      : bcx_report_qc, bcx_report_subject,
                                bcx_plot_qc_distributions
  Section 11 — Export         : bcx_export_manifest, bcx_export_ec,
                                bcx_export_fc, bcx_export_splithalf,
                                bcx_visual_qc
  Section 12 — Run summary    : every step that failed, or none

A failed report or export step logs one WARNING line and the run goes on;
Section 12 lists every such failure (and every cell that could not be
estimated, and every malformed cell an exporter wrote as a NaN row) at the
end of the log, and run_status carries the list to bcx_run, which prints it
in place of a bare "Outputs written to".

Configuration errors are refused in Section 1, before the checkpoint, the
log or any estimate (D38: one subject's error gives a NaN row; an error that
is not one subject's stops the run before it starts):
  bcx_pipeline:duplicateSubjectId  two subjects get the same export
      subject_id (bcx_subject_id: params.sub_id_pattern, plus the session
      when params.input.ses_in_id is true); the exporters refuse the same
      as a backstop (bcx_subject_id:duplicateId)
  bcx_pipeline:roiSetFileCollision two ROI sets whose labels give the same
      export file label (matlab.lang.makeValidName, as the exporters name
      their files), e.g. 'DMN 1' and 'DMN1', or 'a-b' and 'a_b'
      (bcx_check_roiset_labels; bcx_setup runs the same check)
  bcx_pipeline:roiNameArrow        a ROI name of a ROI set contains '->',
      the separator of the export's connection labels
They sit here, not in the converters or bcx_define_roisets, because every
route into a run passes here (bcx_run, a direct call, a custom converter, a
roi_subsets file written by hand), and nothing has been computed yet.
The same pass counts the subjects whose id params.sub_id_pattern does not
match (their export id is a fallback): one WARNING line with the count once
the run's log is open (the ids at params.verbose >= 2), and the per-row
bcx_extract_subid:noMatch warnings are off for the rest of the run.

Section 6b is a separate pass rather than a step inside the grid loop:
FC does not depend on rDCM, so computing it in the loop would put it in
the per-cell .mat files and invalidate every existing checkpoint for
something that costs milliseconds to recompute.

FUTURE (task_mode): For task-based rDCM, add a driving-input extraction
step before bcx_rdcm_run_single and pass U alongside Y. Other
hyperparameters may become meaningful grid axes at that point.

Cluster / wall-time resumption:
  On startup, bcx_checkpoint checks whether a checkpoint file exists
  for this run. Completed cells are loaded from cells/<token>.mat and
  skipped; a cell marked complete whose .mat file is missing is logged as
  a WARNING and estimated again, and so is a loaded cell whose subject or
  ROI count is not its job's (the input or the ROI sets changed under the
  same run_id; a same-sized set with other ROIs is not caught, as a cell
  holds no ROI names). Re-submit unchanged after wall-time
  expiry (bcx_run refuses an override that changes an estimation
  setting, so a resumed run cannot mix fits). To force a clean restart,
  delete the checkpoint file (params.log.ck_file); the fresh run keeps the
  previous pipeline_<run_id>.log under a timestamped name.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
params := struct — pipeline configuration. Key fields:

  Logging:
    .verbose      integer 0-3 (default: 2)
    .log_mode     'console'|'file'|'both' (default: 'both')

  Directories:
    .dirs.output  char — root output directory (created if absent)
    .dirs.logs    char — log/checkpoint directory

  rDCM settings:
    .rdcm.est_method  integer 1=ridge / 2=sparse (default: 1). Sparse
                      rDCM is untested in 0.1.0.
    .rdcm.dt          scalar  — TR in seconds (must match data)

  Split-half:
    .splithalf.exclude_diagonal    logical (default: false)
                                   Reserved; has no effect in 0.1.0
                                   (nothing reads it).
    .splithalf.min_timepoints      integer (default: 50)
    .splithalf.store_half_fits     logical (default: false)
                                   Reserved; has no effect in 0.1.0:
                                   nothing writes results.fit{i_rs,i_sub}
                                   .sh_h1/.sh_h2, so bcx_report_subject
                                   Section 6 reports them as not stored.

  QC thresholds:
    (icc_floor / icc_s_pass are obsolete — tiering is referenced to each
     partition's mismatched-pair null. See bcx_rdcm_qc_group TIERING.)
    .qc.icc_c_fail scalar (default: 0.40)
    .qc.icc_c_pass scalar (default: 0.60)
    .qc.bias_threshold scalar (default: -0.10)
    .qc.outlier_z scalar (default: 3.5) — robust z on chance-corrected
                  between-ROI reliability (low tail); Advisory B only
    .qc.mask_method 'top_k'|'top_quartile' (default: 'top_quartile')
    .qc.mask_k integer (default: 1000)
    .qc.mask_p scalar in [0,1] (default: 0.85 — keeps the top 15%)
    .qc.mask_min_connections integer (default: 20)

  Reporting:
    .report.skip_plots     logical (default: false)
                           Set true on headless cluster nodes without display.
    .report.subject_roster logical (default: true)
                           Write per-subject roster via bcx_report_subject.
    .report.deep_dive_ids  cell of char (default: {})
                           Subject IDs to run single-subject deep-dive reports.
    .report.pdf_content    'image' | 'vector' (default: 'image')
                           Visual-QC PDF pages as images (fast, small) or
                           vector graphics (slow on review pages).
    .report.pdf_dpi        scalar (default: 150) — image page resolution.

data := struct — BOLD timeseries data loaded from params.filenames.data_mat
  .Yall         {1 x N_subs} cell of subject Y structs
  .subs         struct with subject metadata
  .ROIs         struct with ROI metadata
  .subject_ids  {1 x N_subs} cell of subject ID strings

roi_subsets := struct array from bcx_define_roisets
grid        := struct from bcx_build_grid
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
results := struct with fields:
  .grid     cell(N_roisets, N_subs)  — EC matrices per cell
  .fit      cell(N_roisets, N_subs)  — fit metrics per cell
  .sh       cell(N_roisets, N_subs)  — split-half metrics per cell
  .fc       cell(N_roisets, N_subs)  — functional connectivity per cell
                                       (full session + both halves)
  .qc       cell(N_roisets, 1)       — QC summaries from bcx_rdcm_qc_group
  .params   struct                   — params as used
  .data_meta struct                  — data.subs and data.ROIs (no timeseries)
  (.tier_matrix_offdiag / .tier_matrix_diag when there is more than one
   ROI set: Section 8)

run_status := struct, not saved with results:
  .failed_steps  {k x 1} cell of char — one line per failed step or group
                 of failed cells; empty when nothing failed
  .log_file      char — the pipeline log that holds the details
%}

%% ===================================================================
% SECTION 1: Parameter Defaults and Validation
%% ===================================================================

if ~isfield(params, 'verbose'),  params.verbose  = 2;      end
if ~isfield(params, 'log_mode'), params.log_mode = 'both'; end

if ~isfield(params, 'dirs') || ~isfield(params.dirs, 'output')
    error('bcx_pipeline: params.dirs.output is required.');
end
if ~isfield(params.dirs, 'logs')
    params.dirs.logs = fullfile(params.dirs.output, 'logs');
end

if ~isfield(params, 'rdcm'), params.rdcm = struct(); end
if ~isfield(params.rdcm, 'est_method'), params.rdcm.est_method = 1; end
if ~isfield(params.rdcm, 'dt')
    error('bcx_pipeline: params.rdcm.dt (TR in seconds) is required.');
end

if nargin < 3 || isempty(roi_subsets)
    error('bcx_pipeline: roi_subsets is required (run bcx_setup first).');
end
if nargin < 4 || isempty(grid)
    error('bcx_pipeline: grid is required (run bcx_setup first).');
end

% Configuration errors: refused before anything is computed (D38).
id_no_match = check_run_config(params, data, roi_subsets);

% Subject ids the pattern does not match: one logged warning (Section 4),
% not one per row per exporter per ROI set.
w_nomatch = warning('off', 'bcx_extract_subid:noMatch');
restore_nomatch = onCleanup(@() warning(w_nomatch));

if ~isfield(params, 'splithalf'), params.splithalf = struct(); end
% exclude_diagonal and store_half_fits are reserved (no effect in 0.1.0); their
% defaults stay so the manifest lists them.
if ~isfield(params.splithalf, 'exclude_diagonal'),  params.splithalf.exclude_diagonal  = false; end
if ~isfield(params.splithalf, 'min_timepoints'),    params.splithalf.min_timepoints    = 50;    end
if ~isfield(params.splithalf, 'store_half_fits'),   params.splithalf.store_half_fits   = false; end

if ~isfield(params, 'qc'), params.qc = struct(); end
if ~isfield(params.qc, 'icc_c_fail'), params.qc.icc_c_fail = 0.40; end
if ~isfield(params.qc, 'icc_c_pass'), params.qc.icc_c_pass = 0.60; end
if ~isfield(params.qc, 'bias_threshold'), params.qc.bias_threshold = -0.10; end
if ~isfield(params.qc, 'outlier_z'), params.qc.outlier_z = 3.5; end
if ~isfield(params.qc, 'mask_method'), params.qc.mask_method = 'top_quartile'; end
if ~isfield(params.qc, 'mask_k'), params.qc.mask_k = 1000; end
if ~isfield(params.qc, 'mask_p'), params.qc.mask_p = 0.85; end
if ~isfield(params.qc, 'mask_min_connections'), params.qc.mask_min_connections = 20; end

if ~isfield(params, 'report'), params.report = struct(); end
if ~isfield(params.report, 'skip_plots'),     params.report.skip_plots     = false; end
if ~isfield(params.report, 'subject_roster'), params.report.subject_roster = true;  end
if ~isfield(params.report, 'deep_dive_ids'),  params.report.deep_dive_ids  = {};    end
if ~isfield(params.report, 'pdf_content'),    params.report.pdf_content    = 'image'; end
if ~isfield(params.report, 'pdf_dpi'),        params.report.pdf_dpi        = 150;   end

%% ===================================================================
% SECTION 2: Directory Setup
%% ===================================================================

for d = {params.dirs.output, params.dirs.logs}
    if ~isfolder(d{1}), mkdir(d{1}); end
end

%% ===================================================================
% SECTION 3: Run ID and Log File Paths
%% ===================================================================

run_id = grid.run_id;

params.log.run_id   = run_id;
params.log.ck_file  = fullfile(params.dirs.logs, sprintf('checkpoint_%s.log', run_id));
params.log.log_file = fullfile(params.dirs.logs, sprintf('pipeline_%s.log',   run_id));

% Steps that failed, for the Section 12 summary and bcx_run's last line.
failed_steps = {};

%% ===================================================================
% SECTION 4: Checkpoint Init
%% ===================================================================
%  Before anything writes to pipeline_<run_id>.log: a fresh init starts that
%  file (keeping an older one under a timestamped name).

completed = bcx_checkpoint(params, 'init', '');

if ~isempty(id_no_match)
    pat = 'sub-[A-Za-z0-9]+';
    if isfield(params, 'sub_id_pattern') && ~isempty(params.sub_id_pattern)
        pat = params.sub_id_pattern;
    end
    bcx_log(params, 1, ['WARNING: params.sub_id_pattern "%s" does not match %d of %d subject ' ...
        'id(s); their export subject_id is the text before the first "_" or "." ' ...
        '(params.verbose = 2 lists them).\n'], pat, numel(id_no_match), numel(data.Yall));
    bcx_log(params, 2, '  ids the pattern does not match: %s\n', strjoin(id_no_match, ', '));
end

% FieldTrip compat folders (SPM12) shadowing flip etc. break the QC figures;
% bcx_run has usually cleared them already, so this logs only on a direct call.
bcx_path_guard(params);

%% ===================================================================
% SECTION 5: Grid Summary
%% ===================================================================

N_roisets = grid.N_roisets;
N_subs    = grid.N_subs;

bcx_log(params, 1, 'Grid: %d ROI sets x %d subjects = %d total jobs\n', ...
    N_roisets, N_subs, grid.N_jobs);
bcx_log(params, 1, 'run_id: %s\n', run_id);

cell_EC  = cell(N_roisets, N_subs);
cell_fit = cell(N_roisets, N_subs);
cell_sh  = cell(N_roisets, N_subs);

saved_cells_dir = fullfile(params.dirs.output, 'cells');
if ~isfolder(saved_cells_dir), mkdir(saved_cells_dir); end

% Cells that could not be estimated, by cause (tokens), for Section 12.
cells_missing_roi = {};
cells_rdcm_failed = {};
cells_sh_failed   = {};

%% ===================================================================
% SECTION 6: Main Grid Loop
%% ===================================================================

bcx_log(params, 1, '\n===== rDCM PIPELINE: MAIN LOOP START =====\n');

for i_rs = 1:N_roisets
    for i_sub = 1:N_subs

        %% --- Token and checkpoint query ----------------------------
        token = sprintf('rs%d_sub%02d', i_rs, i_sub);

        % Guard: if the map itself was lost (cleared by a recompile), rebuild
        % it from disk. An EMPTY map is the normal state of a fresh run and
        % is not rebuilt: re-running 'init' there found the checkpoint file
        % just written and logged a false RESUME banner.
        if ~isa(completed, 'containers.Map') || ~isvalid(completed)
            completed = bcx_checkpoint(params, 'query', '');
            bcx_log(params, 1, ['WARNING [checkpoint]: in-memory map lost; ' ...
                'rebuilt from disk (%d complete).\n'], completed.Count);
        end

        if isKey(completed, token)
            cell_file = fullfile(saved_cells_dir, [token '.mat']);
            if isfile(cell_file)
                tmp = load(cell_file, 'EC_out', 'fit_out', 'sh_out');
                why = cell_mismatch(tmp, data.Yall{i_sub}, roi_subsets(i_rs));
                if isempty(why)
                    bcx_log(params, 3, '  [skip] %s (already complete)\n', token);
                    cell_EC{i_rs,  i_sub} = tmp.EC_out;
                    cell_fit{i_rs, i_sub} = tmp.fit_out;
                    cell_sh{i_rs,  i_sub} = tmp.sh_out;
                    continue
                end
                % A cell fitted for another job (the input or the ROI sets
                % changed under the same run_id): fit this job afresh.
                bcx_log(params, 1, ['  WARNING [%s]: cells/%s.mat was fitted for another ' ...
                    'job (%s); estimating it again.\n'], token, token, why);
            else
                % Marked complete but its file is gone (deleted, or a copy that
                % left cells/ behind): estimate it again rather than leave a
                % hole that later reads as a failed fit with no reason given.
                bcx_log(params, 1, ['  WARNING [%s]: marked complete in the checkpoint ' ...
                    'but cells/%s.mat is missing; estimating it again.\n'], token, token);
            end
        end

        %% --- Per-cell setup ----------------------------------------
        rs_i   = roi_subsets(i_rs);
        Y_full = data.Yall{i_sub};

        bcx_log(params, 2, '\n[%s] ROI set: %s | Subject: %s\n', ...
            token, rs_i.label, Y_full.subj);

        %% --- Subset BOLD timeseries to current ROI set -------------
        [~, roi_idx] = ismember(rs_i.roi_names, Y_full.name);
        missing = rs_i.roi_names(roi_idx == 0);
        if ~isempty(missing)
            bcx_log(params, 1, ...
                '  WARNING [%s]: %d ROI(s) not found in subject data — skipping.\n', ...
                token, numel(missing));
            bcx_log(params, 2, '  Missing: %s\n', strjoin(missing, ', '));
            cells_missing_roi{end+1} = token; %#ok<AGROW>
            continue
        end

        Y_sub       = Y_full;
        Y_sub.y     = Y_full.y(:, roi_idx);
        Y_sub.name  = rs_i.roi_names;

        %% --- Full-session rDCM [RESTING-STATE] --------------------
        bcx_log(params, 2, '  Running full-session rDCM...\n');
        t_start = tic;

        try
            [EC_out, fit_out] = bcx_rdcm_run_single(Y_sub, params);
        catch ME
            bcx_log(params, 1, ...
                '  ERROR [%s] bcx_rdcm_run_single failed: %s\n', token, ME.message);
            cells_rdcm_failed{end+1} = token; %#ok<AGROW>
            continue
        end

        bcx_log(params, 2, '  Full-session done (%.1fs). cosine=%.3f\n', ...
            toc(t_start), fit_out.cosine_sim_mean);

        %% --- Split-half reliability --------------------------------
        bcx_log(params, 2, '  Running split-half reliability...\n');
        t_sh = tic;

        try
            sh_out = bcx_rdcm_splithalf_single(Y_sub, params);
        catch ME
            bcx_log(params, 1, ...
                '  ERROR [%s] bcx_rdcm_splithalf_single failed: %s\n', token, ME.message);
            cells_sh_failed{end+1} = token; %#ok<AGROW>
            % N_TRs_half and warning are read unconditionally below, so
            % they must exist on the failure struct too — otherwise a
            % single subject's split-half failure kills the whole run
            % from outside any try block, which is the opposite of what
            % this catch is for. A1/A2 are deliberately left ABSENT:
            % bcx_rdcm_qc_group gates on isfield(sh,'A1'), and supplying NaN
            % planes here would push failed subjects down its
            % estimate-exists path instead of skipping them.
            sh_out            = struct();
            sh_out.subj       = Y_sub.subj;
            sh_out.failed     = true;
            sh_out.error      = ME.message;
            sh_out.N_ROIs     = size(Y_sub.y, 2);
            sh_out.N_TRs_half = NaN;
            sh_out.warning    = '';
        end

        bcx_log(params, 2, ' Split-half done (%.1fs). N_TRs_half=%d\n', ...
            toc(t_sh), sh_out.N_TRs_half);
        if ~isempty(sh_out.warning)
            bcx_log(params, 2, ' Split-half warning: %s\n', sh_out.warning);
        end

        %% --- Store and save ----------------------------------------
        cell_EC{i_rs,  i_sub} = EC_out;
        cell_fit{i_rs, i_sub} = fit_out;
        cell_sh{i_rs,  i_sub} = sh_out;

        save(fullfile(saved_cells_dir, [token '.mat']), ...
            'EC_out', 'fit_out', 'sh_out', '-v7.3');

        completed = bcx_checkpoint(params, 'mark', token, completed);

    end % i_sub
end % i_rs

bcx_log(params, 1, '\n===== MAIN LOOP COMPLETE =====\n');

failed_steps = add_cells(failed_steps, cells_rdcm_failed, ...
    'full-session rDCM failed (no estimate)');
failed_steps = add_cells(failed_steps, cells_sh_failed, ...
    'split-half rDCM failed (no reliability estimate)');
failed_steps = add_cells(failed_steps, cells_missing_roi, ...
    'skipped: ROI(s) missing from the subject data');

%% ===================================================================
% SECTION 6b: Functional Connectivity
%  FC is computed from data.Yall and is entirely independent of rDCM,
%  so it is NOT written into the per-cell .mat files. Adding fields
%  there would invalidate every existing checkpoint for no benefit:
%  corrcoef on a [T x N] matrix costs milliseconds, so FC is simply
%  recomputed on every run in a dedicated pass after the grid loop.
%
%  This runs BEFORE Section 7 because the FC-derived QC diagnostics
%  consume it.
%
%  Half-session FC uses bcx_split_halves — the same function
%  bcx_rdcm_splithalf_single uses — so FC1/FC2 and A1/A2 come from exactly
%  the same timepoints and the EC/FC comparison is like-for-like.
%% ===================================================================

bcx_log(params, 1, '\n--- Section 6b: Functional connectivity ---\n');

cell_fc  = cell(N_roisets, N_subs);
n_fc_ok  = 0;
cells_fc_failed = {};

for i_rs = 1:N_roisets

    rs_i = roi_subsets(i_rs);

    for i_sub = 1:N_subs

        token  = sprintf('rs%d_sub%02d', i_rs, i_sub);
        Y_full = data.Yall{i_sub};

        % Same ROI subsetting as the main loop. A ROI set the main loop
        % skipped for missing ROIs is skipped here too, so the FC grid
        % has holes in exactly the same places as the EC grid.
        [~, roi_idx] = ismember(rs_i.roi_names, Y_full.name);
        if any(roi_idx == 0)
            bcx_log(params, 2, ...
                '  [fc %s]: %d ROI(s) not found in subject data — skipping.\n', ...
                token, sum(roi_idx == 0));
            continue
        end

        Y_sub      = Y_full;
        Y_sub.y    = Y_full.y(:, roi_idx);
        Y_sub.name = rs_i.roi_names;

        try
            cell_fc{i_rs, i_sub} = bcx_fc_single(Y_sub, params);
            n_fc_ok = n_fc_ok + 1;
        catch ME
            bcx_log(params, 1, ...
                '  WARNING [fc %s] bcx_fc_single failed: %s\n', ...
                token, ME.message);
            cells_fc_failed{end+1} = token; %#ok<AGROW>
        end

    end % i_sub
end % i_rs

bcx_log(params, 1, '  FC computed for %d / %d cells.\n', ...
    n_fc_ok, N_roisets * N_subs);
failed_steps = add_cells(failed_steps, cells_fc_failed, 'FC (bcx_fc_single) failed');

%% ===================================================================
% SECTION 7: Group QC (per ROI set)
%% ===================================================================

bcx_log(params, 1, '\n--- Section 7: Group QC ---\n');

results.grid      = cell_EC;
results.fit       = cell_fit;
results.sh        = cell_sh;
results.fc        = cell_fc;
results.qc        = cell(N_roisets, 1);
results.params    = params;
results.data_meta = struct('subs', data.subs, 'ROIs', data.ROIs);

for i_rs = 1:N_roisets
    rs_label = roi_subsets(i_rs).label;
    bcx_log(params, 2, '  QC: %s\n', rs_label);

    % fc_storage is the 5th argument — the FC-derived diagnostics (D) need
    % it. Section 6b runs before this for exactly that reason.
    qc_i = bcx_rdcm_qc_group(cell_EC(i_rs,:), cell_fit(i_rs,:), cell_sh(i_rs,:), ...
                         params, cell_fc(i_rs,:));

    % Attach subject IDs from data if available
    if isfield(data, 'subject_ids') && numel(data.subject_ids) == N_subs
        qc_i.subject_ids = data.subject_ids(:)';
    end

    results.qc{i_rs} = qc_i;

    % Counts are per partition: [between-ROI, self-connections]
    bcx_log(params, 1, ...
        ['  QC [%s]: between-ROI pass=%d marg=%d unrel=%d | ' ...
         'self pass=%d marg=%d unrel=%d | hard_gate=%d\n'], ...
        rs_label, qc_i.N_pass_partition(1), qc_i.N_marginal_partition(1), ...
        qc_i.N_unreliable_partition(1), qc_i.N_pass_partition(2), ...
        qc_i.N_marginal_partition(2), qc_i.N_unreliable_partition(2), ...
        sum(qc_i.hard_gate_flag));
end

%% ===================================================================
% SECTION 8: Cross-network Advisory E
%  A subject whose tier in either partition spans two or more tiers
%  across ROI sets (Unreliable in one set, Pass in another) receives
%  Adv E in every set where it is not hard-gated. Tier 0 (Fail) is left
%  out of the comparison on purpose: it becomes NaN below, because a
%  partition with no estimate has nothing to be discordant about. So
%  Unreliable vs Pass is the only discordant pair.
%  This is the only advisory that cannot be computed within a single
%  ROI set and must be set by the orchestrator after all QC structs
%  exist.
%% ===================================================================

bcx_log(params, 1, '\n--- Section 8: Cross-network Advisory E ---\n');

if N_roisets > 1
    % Tier matrices, one per PARTITION — the two are tiered independently, so
    % a subject can be concordant across ROI sets between-ROI and discordant
    % on self-connections. Checking only the pooled tier would miss that.
    % NaN marks tier 0 (hard-gated, or no estimate in that partition),
    % which cannot be discordant.
    tier_mat_off = NaN(N_roisets, N_subs);
    tier_mat_dia = NaN(N_roisets, N_subs);
    for i_rs = 1:N_roisets
        for pp = 1:2
            if pp == 1, tv = results.qc{i_rs}.tier_offdiag(:)';
            else,       tv = results.qc{i_rs}.tier_diag(:)';
            end
            tv_nan = double(tv);
            tv_nan(tv == 0) = NaN;
            if pp == 1, tier_mat_off(i_rs, :) = tv_nan;
            else,       tier_mat_dia(i_rs, :) = tv_nan;
            end
        end
    end

    results.tier_matrix_offdiag = tier_mat_off;
    results.tier_matrix_diag    = tier_mat_dia;

    for i_sub = 1:N_subs
        % Discordant if EITHER partition spans a tier boundary across ROI sets
        discordant = false;
        for pp = 1:2
            if pp == 1, col = tier_mat_off(:, i_sub);
            else,       col = tier_mat_dia(:, i_sub);
            end
            finite = col(isfinite(col));
            if numel(finite) < 2, continue; end
            if (max(finite) - min(finite)) >= 2, discordant = true; end
        end
        if discordant
            for i_rs = 1:N_roisets
                if ~results.qc{i_rs}.hard_gate_flag(i_sub)
                    results.qc{i_rs}.adv_crossnet(i_sub)       = true;
                    % Recompute review_recommended for this subject. Only
                    % review_recommended changes: qc.n_advisories stays the
                    % count of Advisories A-D (bcx_rdcm_qc_group), so with
                    % Adv E set the two can disagree by one.
                    n_adv = sum([ ...
                        results.qc{i_rs}.adv_logF(i_sub), ...
                        results.qc{i_rs}.adv_reliability(i_sub), ...
                        results.qc{i_rs}.adv_bias(i_sub), ...
                        results.qc{i_rs}.adv_ec_outlier(i_sub), ...
                        results.qc{i_rs}.adv_crossnet(i_sub)]);
                    results.qc{i_rs}.review_recommended(i_sub) = n_adv >= 2;
                end
            end
        end
    end

    n_adv_e = sum(cellfun(@(q) sum(q.adv_crossnet), results.qc));
    bcx_log(params, 1, '  Adv E flags set: %d (subject-set instances)\n', n_adv_e);
else
    bcx_log(params, 2, '  Single ROI set — Adv E not applicable.\n');
end

%% ===================================================================
% SECTION 9: Save Results
%% ===================================================================
%  Before the reports and figures: nothing below changes results, and a
%  crash while plotting (a killed job, a graphics fault) must not lose them.

bcx_log(params, 1, '\n--- Section 9: Save Results ---\n');

results_file = fullfile(params.dirs.output, sprintf('results_%s.mat', run_id));
save(results_file, 'results', '-v7.3');

bcx_log(params, 1, 'Results saved to: %s\n', results_file);

%% ===================================================================
% SECTION 10: Reporting
%% ===================================================================

bcx_log(params, 1, '\n--- Section 10: Reporting ---\n');

% 10a — QC group report (text)
try
    bcx_report_qc(results, params, roi_subsets);
catch ME
    bcx_log(params, 1, '  WARNING: bcx_report_qc failed: %s\n', ME.message);
    failed_steps{end+1} = sprintf('bcx_report_qc: %s', ME.message);
end

% 10b — Subject roster
if params.report.subject_roster
    try
        bcx_report_subject(results, params, roi_subsets);
    catch ME
        bcx_log(params, 1, '  WARNING: bcx_report_subject (roster) failed: %s\n', ME.message);
        failed_steps{end+1} = sprintf('bcx_report_subject (roster): %s', ME.message);
    end
end

% 10c — Per-subject deep-dive reports
if ~isempty(params.report.deep_dive_ids)
    for dd = 1:numel(params.report.deep_dive_ids)
        sid = params.report.deep_dive_ids{dd};
        try
            bcx_report_subject(results, params, roi_subsets, sid);
        catch ME
            bcx_log(params, 1, ...
                '  WARNING: bcx_report_subject deep-dive (%s) failed: %s\n', ...
                sid, ME.message);
            failed_steps{end+1} = sprintf('bcx_report_subject deep-dive (%s): %s', ...
                sid, ME.message); %#ok<AGROW>
        end
    end
end

% 10d — QC distribution figures
if ~params.report.skip_plots
    try
        bcx_plot_qc_distributions(results, params, roi_subsets);
    catch ME
        bcx_log(params, 1, '  WARNING: bcx_plot_qc_distributions failed: %s\n', ME.message);
        failed_steps{end+1} = sprintf('bcx_plot_qc_distributions: %s', ME.message);
    end
else
    bcx_log(params, 2, '  Plots skipped (params.report.skip_plots = true).\n');
end

%% ===================================================================
% SECTION 11: Export Manifest, EC Matrices, and Visual QC
%% ===================================================================

bcx_log(params, 1, '\n--- Section 11: Export Manifest ---\n');

try
    bcx_export_manifest(results.qc, ...
    cellfun(@(rs) rs.label, num2cell(roi_subsets), 'UniformOutput', false), ...
    params, ...
    fullfile(params.dirs.output, 'export'));
catch ME
    bcx_log(params, 1, ' WARNING: bcx_export_manifest failed: %s\n', ME.message);
    failed_steps{end+1} = sprintf('bcx_export_manifest: %s', ME.message);
end

% 11a — EC matrix export
try
    exp_ec = bcx_export_ec(results, params, roi_subsets);
    failed_steps = add_malformed(failed_steps, exp_ec, 'bcx_export_ec');
catch ME
    bcx_log(params, 1, ' WARNING: bcx_export_ec failed: %s\n', ME.message);
    failed_steps{end+1} = sprintf('bcx_export_ec: %s', ME.message);
end

% 11b — Functional connectivity export (full session + both halves)
try
    exp_fc = bcx_export_fc(results, params, roi_subsets);
    failed_steps = add_malformed(failed_steps, exp_fc, 'bcx_export_fc');
catch ME
    bcx_log(params, 1, ' WARNING: bcx_export_fc failed: %s\n', ME.message);
    failed_steps{end+1} = sprintf('bcx_export_fc: %s', ME.message);
end

% 11c — Split-half EC export (A1/A2 stacks for within-fold reliability)
try
    exp_sh = bcx_export_splithalf(results, params, roi_subsets);
    failed_steps = add_malformed(failed_steps, exp_sh, 'bcx_export_splithalf');
catch ME
    bcx_log(params, 1, ' WARNING: bcx_export_splithalf failed: %s\n', ME.message);
    failed_steps{end+1} = sprintf('bcx_export_splithalf: %s', ME.message);
end

% 11d — Visual QC PDFs (one per subject, one page per ROI set)
if ~params.report.skip_plots
    try
        bcx_visual_qc(results, params, roi_subsets);
    catch ME
        bcx_log(params, 1, ' WARNING: bcx_visual_qc failed: %s\n', ME.message);
        failed_steps{end+1} = sprintf('bcx_visual_qc: %s', ME.message);
    end
else
    bcx_log(params, 2, ' Visual QC skipped (params.report.skip_plots = true).\n');
end

%% ===================================================================
% SECTION 12: Run summary
%% ===================================================================
%  Each failure above logged one line mid-log; repeat them all at the end,
%  where a user looks first, so a missing export is not missed.

failed_steps = failed_steps(:);
bcx_log(params, 1, '\n--- Section 12: Run summary ---\n');
if isempty(failed_steps)
    bcx_log(params, 1, 'No step failed.\n');
    bcx_log(params, 1, 'Pipeline complete. Run ID: %s\n', run_id);
else
    bcx_log(params, 1, 'WARNING: %d step(s) failed:\n', numel(failed_steps));
    for k = 1:numel(failed_steps)
        bcx_log(params, 1, '  - %s\n', failed_steps{k});
    end
    bcx_log(params, 1, 'Pipeline complete with %d failed step(s). Run ID: %s\n', ...
        numel(failed_steps), run_id);
end

run_status.failed_steps = failed_steps;
run_status.log_file     = params.log.log_file;

end % bcx_pipeline

%% ====================================================================
function no_match = check_run_config(params, data, roi_subsets)
% The run-start refusals of D38 (see the preamble). Messages give counts
% and ROI-set labels, never a subject id. no_match: the raw ids that
% params.sub_id_pattern does not match (their export id is the fallback),
% logged once by the caller.

% --- Export subject ids: one per subject -------------------------------
N = numel(data.Yall);
ids = cell(1, N);
no_match = {};
pat = 'sub-[A-Za-z0-9]+';                         % bcx_subject_id's default
if isfield(params, 'sub_id_pattern') && ~isempty(params.sub_id_pattern)
    pat = params.sub_id_pattern;
end
w = warning('off', 'bcx_extract_subid:noMatch');   % counted here, logged once
restore = onCleanup(@() warning(w));
for i = 1:N
    raw = '';
    if isstruct(data.Yall{i}) && isfield(data.Yall{i}, 'subj'), raw = data.Yall{i}.subj; end
    if isempty(raw) && isfield(data, 'subject_ids') && numel(data.subject_ids) >= i
        raw = data.subject_ids{i};
    end
    if isempty(raw)
        ids{i} = sprintf('MISSING_sub%02d', i);    % bcx_subject_id's placeholder
    else
        ids{i} = bcx_subject_id(raw, params);
        [~, b, e] = fileparts(raw);               % as bcx_extract_subid matches
        if isempty(regexp([b e], pat, 'once')), no_match{end+1} = raw; end %#ok<AGROW>
    end
end
clear restore
[u, ~, j] = unique(ids);
if numel(u) < N
    n = accumarray(j(:), 1);
    error('bcx_pipeline:duplicateSubjectId', ['bcx_pipeline: %d export subject id(s) are ' ...
        'shared by %d of the %d subjects, so the bundle''s subject_id would not be unique. ' ...
        'The export id is the match of params.sub_id_pattern in each subject''s id, plus ' ...
        '"_ses-<x>" when params.input.ses_in_id is true: set the pattern so that it keeps ' ...
        'what tells the subjects apart, set params.input.ses_in_id = true for several ' ...
        'sessions of one subject, or convert each session into its own run. Nothing was ' ...
        'estimated.'], sum(n > 1), sum(n(n > 1)), N);
end

% --- ROI-set export file labels: one per ROI set (shared with bcx_setup) -
bcx_check_roiset_labels(roi_subsets, 'bcx_pipeline');
labels = arrayfun(@(rs) char(rs.label), roi_subsets(:)', 'UniformOutput', false);

% --- ROI names: no '->' (the connection-label separator) ---------------
for r = 1:numel(roi_subsets)
    names = cellstr(roi_subsets(r).roi_names);
    bad = names(contains(names, '->'));
    if ~isempty(bad)
        error('bcx_pipeline:roiNameArrow', ['bcx_pipeline: ROI set "%s" has %d ROI ' ...
            'name(s) containing "->", e.g. "%s"; "->" separates source and target in the ' ...
            'export''s connection labels (ROIj->ROIi), so such a name cannot be read back. ' ...
            'Rename the ROI(s) (in the input, or params.filenames.roi_list), then run ' ...
            'bcx_setup again. Nothing was estimated.'], labels{r}, numel(bad), bad{1});
    end
end
end

function why = cell_mismatch(tmp, Y, rs)
% '' when a loaded cell belongs to this job: its subject is the job's and
% its ROI count is the ROI set's. A cell holds no ROI names, so a same-sized
% set with other ROIs is not caught here (README, Cluster Resumption).
% Fields absent from an older cell are not checked. Never names a subject.
why = '';
parts = {'EC_out', 'sh_out'};
for k = 1:numel(parts)
    if ~isfield(tmp, parts{k}) || ~isstruct(tmp.(parts{k})), continue; end
    c = tmp.(parts{k});
    if isfield(c, 'subj') && isfield(Y, 'subj') && ~isequal(char(c.subj), char(Y.subj))
        why = 'another subject';
        return
    end
    if isfield(c, 'N_ROIs') && ~isequal(c.N_ROIs, numel(rs.roi_names))
        why = sprintf('%d ROIs, the ROI set "%s" has %d', c.N_ROIs, char(rs.label), ...
            numel(rs.roi_names));
        return
    end
end
end

function failed_steps = add_malformed(failed_steps, exp, step)
% One summary line per ROI set in which an exporter wrote malformed cells
% as NaN rows (D38; the WARNING lines in the log say what was wrong).
if ~isstruct(exp) || ~isfield(exp, 'rows_malformed'), return; end
for k = 1:numel(exp)
    rows = exp(k).rows_malformed;
    if isempty(rows), continue; end
    failed_steps{end+1} = sprintf('%s: %d malformed cell(s) written as NaN rows: ROI set "%s", row(s) %s', ...
        step, numel(rows), exp(k).label, strjoin(arrayfun(@num2str, rows, 'UniformOutput', false), ', ')); %#ok<AGROW>
end
end

function failed_steps = add_cells(failed_steps, tokens, what)
% One summary line for a group of cells that failed the same way.
if isempty(tokens), return; end
failed_steps{end+1} = sprintf('%s: %d cell(s): %s', what, numel(tokens), ...
    strjoin(tokens, ', '));
end
