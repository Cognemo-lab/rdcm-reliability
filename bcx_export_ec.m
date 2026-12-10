function export = bcx_export_ec(results, params, roi_subsets)
%% Preamble
%{
Exports EC parameter matrices for the pipeline-2 handoff, one set of files
per ROI subset.

  ec_<label>.parquet     EC matrix, subjects x connections, float64
                         (subject_id + one column per connection).
  ec_<label>_labels.csv  Connection labels, a human-facing sidecar
                         (index,label,source_roi,target_roi); the loader
                         reads meta.roi_names instead.
  qc_metrics_<label>.csv All per-subject QC scalars (one source of truth —
                         the feature matrices carry only subject_id +
                         connections; tiers/inclusion/cc live here).
  <label>_meta.json      Consolidated provenance for every matrix in the
                         bundle. bcx_export_fc / _splithalf no longer write
                         their own meta.

Vectorisation uses A(:)' (column-major, source-grouped) to match the label
order from bcx_connection_labels. Column k always corresponds to label k:
'ROIj->ROIi' where A(i,j) = source j -> target i.

Values are stored as native float64 (lossless) — there is no export-precision
convention. All subjects are exported; a subject with no EC carries a NaN row,
never a dropped or reordered row, so ec_/fc_/a1_/a2_/fc1_/fc2_ and qc_metrics_
join on subject_id or by position. A malformed cell (no A / Ep.A, or A without
N^2 elements) is treated like a failed one: a WARNING line in the run's log
naming the ROI set and row, a NaN row, and the export goes on (D38); its
qc_metrics_ row, computed before the export, is written unchanged.

Subject ids come from bcx_subject_id (shared with bcx_export_fc and
bcx_export_splithalf). Duplicate ids are refused before any file is written.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
results := struct from bcx_pipeline (.grid, .qc, .fit, .sh, .params)
params:=        struct — pipeline params. Key fields:
                  .dirs.output
                  .sub_id_pattern   char regexp (default: 'sub-[A-Za-z0-9]+')
                  .input.ses_in_id  logical (default: false; bcx_subject_id)
                  (.export.include_marginal is not read: every subject is
                   exported, with its inclusion flags in qc_metrics_)
roi_subsets:=   struct array from params.roi_subsets_file
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
export := struct array (one element per ROI subset) with fields:
            .label .parquet_path .labels_path .meta_path .qc_metrics_path
            .N_subs_exported .connection_labels
            .rows_malformed  rows written as NaN for a malformed cell
%}

%% --- Defaults -------------------------------------------------------

if ~isfield(params, 'sub_id_pattern')
    params.sub_id_pattern = 'sub-[A-Za-z0-9]+';
end
if ~isfield(params, 'export'),                  params.export = struct(); end
if ~isfield(params.export, 'include_marginal'), params.export.include_marginal = true; end % not read

N_roisets = numel(roi_subsets);
export    = struct();

% Subject ids of every ROI set first: a duplicate id refuses the export
% (bcx_subject_id:duplicateId) before any file is written.
ids_all = cell(N_roisets, 2);
for i_rs = 1:N_roisets
    [ids_all{i_rs, 1}, ids_all{i_rs, 2}] = ...
        bcx_subject_id(results, i_rs, params, roi_subsets(i_rs).label);
end

export_dir = fullfile(params.dirs.output, 'export');
if ~isfolder(export_dir), mkdir(export_dir); end

%% --- Loop over ROI subsets ------------------------------------------

for i_rs = 1:N_roisets

    rs       = roi_subsets(i_rs);
    rs_label = rs.label;
    rs_field = matlab.lang.makeValidName(rs_label);
    N_ROIs   = numel(rs.roi_names);

    % Connection labels: column-major, source-grouped
    conn_labels = bcx_connection_labels(rs.roi_names);
    N_conn      = numel(conn_labels);   % N_ROIs^2

    % QC info for this cell
    qc_cell = results.qc{i_rs};

    % Which subjects to include
    N_subs = qc_cell.N_subs;

    % Export ALL subjects — the inclusion vectors in qc_metrics let
    % downstream code filter.
    sub_indices = 1:N_subs;
    N_export = N_subs;

    EC_matrix   = nan(N_export, N_conn);
    sub_ids     = ids_all{i_rs, 1};
    sub_ids_raw = ids_all{i_rs, 2};
    rows_malformed = [];
    % Two tiers per subject — the partitions are tiered independently.
    qc_tier_off = zeros(N_export, 1);
    qc_tier_dia = zeros(N_export, 1);

    for k = 1:N_export
        i_sub  = sub_indices(k);
        ec_out = results.grid{i_rs, i_sub};

        % Tier is set unconditionally, before the missing-EC check (the
        % subject id of every row is in sub_ids already). A subject can have
        % a valid QC tier and no EC cell (e.g. a checkpoint whose cell file
        % was deleted), and the row still has to carry its identity so that
        % the other bundle files can be joined to it on subject_id.
        qc_tier_off(k) = qc_cell.tier_offdiag(i_sub);
        qc_tier_dia(k) = qc_cell.tier_diag(i_sub);

        if isempty(ec_out)
            EC_matrix(k,:) = nan(1, N_conn);
            continue
        end

        % Vectorise A column-major (source-grouped) — matches label order.
        % A malformed cell is one subject's error, not the run's (D38): a
        % WARNING in the log, a NaN row, and the export goes on.
        [A, why] = local_get_A(ec_out);
        if isempty(why) && numel(A) ~= N_conn
            why = sprintf('A has %d elements, expected %d (%d x %d)', ...
                numel(A), N_conn, N_ROIs, N_ROIs);
        end
        if ~isempty(why)
            bcx_log(params, 1, ['  WARNING [export ec]: ROI set "%s", row %d: %s; ' ...
                'written as a NaN row.\n'], rs_label, i_sub, why);
            rows_malformed(end+1) = i_sub; %#ok<AGROW>
            continue
        end

        EC_matrix(k, :) = A(:)';

    end

    %% --- Write EC matrix (Parquet) ----------------------------------
    % subjects x connections, float64 (lossless). Tiers are NOT repeated
    % here — they live once in qc_metrics_<label>.csv.

    parquet_path = fullfile(export_dir, sprintf('ec_%s.parquet', rs_field));
    bcx_write_conn_parquet(parquet_path, sub_ids, conn_labels, EC_matrix);

    %% --- Write per-subject QC metrics CSV ---------------------------
    % One source of truth for every per-subject scalar. Reliability
    % metrics come from the qc struct, not from sh_out — the split-half
    % function returns only raw A1/A2; every ICC is computed downstream
    % in bcx_rdcm_qc_group over the full subject pool.

    qc_path = fullfile(export_dir, sprintf('qc_metrics_%s.csv', rs_field));
    fid = fopen(qc_path, 'w');
    if fid == -1
        error('bcx_export_ec: cannot write QC metrics CSV: %s', qc_path);
    end

    fprintf(fid, ['subject_id,subject_id_raw,qc_tier_offdiag,qc_tier_diag,' ...
                  'include_all,include_group_offdiag,include_individual_offdiag,' ...
                  'include_group_diag,include_individual_diag,' ...
                  'cc_offdiag_rank,cc_diag_rank,sh_available,N_TRs_half,' ...
                  'cosine_sim,logF,' ...
                  'ICC_offdiag_masked,null_offdiag,pctile_offdiag,cc_offdiag,' ...
                  'ICC_diag,null_diag,pctile_diag,cc_diag,' ...
                  'pearson_r_masked,bias_index,hard_gate\n']);

    have_sh = isfield(results, 'sh');

    for k = 1:N_export
        i_sub = sub_indices(k);

        fit_k  = results.fit{i_rs, i_sub};

        cos_k  = local_get_scalar(fit_k, 'cosine_sim_mean');
        logF_k = local_qc_val(qc_cell, 'logF',                 i_sub);
        icc_o  = local_qc_val(qc_cell, 'icc_s_offdiag_masked', i_sub);
        nul_o  = local_qc_val(qc_cell, 'null_offdiag_mean',    i_sub);
        pct_o  = local_qc_val(qc_cell, 'null_offdiag_pctile',  i_sub);
        cc_o   = local_qc_val(qc_cell, 'cc_offdiag',           i_sub);
        icc_d  = local_qc_val(qc_cell, 'icc_s_diag_masked',    i_sub);
        nul_d  = local_qc_val(qc_cell, 'null_diag_mean',       i_sub);
        pct_d  = local_qc_val(qc_cell, 'null_diag_pctile',     i_sub);
        cc_d   = local_qc_val(qc_cell, 'cc_diag',              i_sub);
        r_o    = local_qc_val(qc_cell, 'pearson_r_masked',     i_sub);
        bias_k = local_qc_val(qc_cell, 'bias_index',           i_sub);
        hg_k   = qc_cell.hard_gate_flag(i_sub);

        inc_all = local_qc_val(qc_cell, 'include_all',                i_sub);
        inc_go  = local_qc_val(qc_cell, 'include_group_offdiag',      i_sub);
        inc_io  = local_qc_val(qc_cell, 'include_individual_offdiag', i_sub);
        inc_gd  = local_qc_val(qc_cell, 'include_group_diag',         i_sub);
        inc_id  = local_qc_val(qc_cell, 'include_individual_diag',    i_sub);
        rank_o  = local_qc_val(qc_cell, 'cc_offdiag_rank',            i_sub);
        rank_d  = local_qc_val(qc_cell, 'cc_diag_rank',               i_sub);

        sh_avail = 0;
        n_trs_h  = NaN;
        if have_sh
            sh_out = results.sh{i_rs, i_sub};
            if ~isempty(sh_out) && isstruct(sh_out)
                if isfield(sh_out, 'A1'),        sh_avail = 1;                    end
                if isfield(sh_out, 'N_TRs_half'), n_trs_h = sh_out.N_TRs_half;    end
            end
        end

        fprintf(fid, ['%s,%s,%d,%d,' ...
                      '%d,%d,%d,%d,%d,' ...
                      '%g,%g,%d,%g,' ...
                      '%.6f,%.6f,' ...
                      '%.6f,%.6f,%.6f,%.6f,' ...
                      '%.6f,%.6f,%.6f,%.6f,' ...
                      '%.6f,%.6f,%d\n'], ...
            sub_ids{k}, sub_ids_raw{k}, qc_tier_off(k), qc_tier_dia(k), ...
            inc_all, inc_go, inc_io, inc_gd, inc_id, ...
            rank_o, rank_d, sh_avail, n_trs_h, ...
            cos_k, logF_k, ...
            icc_o, nul_o, pct_o, cc_o, ...
            icc_d, nul_d, pct_d, cc_d, ...
            r_o, bias_k, hg_k);
    end
    fclose(fid);

    %% --- Write labels sidecar (.csv) --------------------------------

    labels_path = fullfile(export_dir, sprintf('ec_%s_labels.csv', rs_field));
    fid = fopen(labels_path, 'w');
    if fid == -1
        error('bcx_export_ec: cannot write labels CSV: %s', labels_path);
    end
    fprintf(fid, 'index,label,source_roi,target_roi\n');
    for c = 1:N_conn
        lbl = conn_labels{c};                          % format: 'ROIsrc->ROItgt'
        parts = strsplit(lbl, '->');
        fprintf(fid, '%d,%s,%s,%s\n', c, lbl, parts{1}, parts{2});
    end
    fclose(fid);

    %% --- Write consolidated metadata sidecar (JSON) -----------------
    % One meta per ROI set, describing every matrix in the bundle.

    meta_path = fullfile(export_dir, sprintf('%s_meta.json', rs_field));

    run_id = local_get_run_id(params);

    avail = {'ec'};
    if isfield(results, 'fc'), avail = [avail, {'fc', 'fc1', 'fc2'}]; end %#ok<AGROW>
    if isfield(results, 'sh'), avail = [avail, {'a1', 'a2'}];         end %#ok<AGROW>

    meta = struct();
    meta.format_version   = '1';
    meta.roi_set_label    = rs_label;
    meta.run_id           = run_id;
    meta.est_method       = params.rdcm.est_method;
    meta.N_ROIs           = N_ROIs;
    meta.N_connections    = N_conn;
    meta.N_subs_total     = N_subs;
    meta.available_matrices = avail;
    meta.vectorisation    = 'column-major A(:) source-grouped';
    meta.label_convention = 'ROIj->ROIi = A(i,j) = source_j -> target_i';
    meta.label_file       = sprintf('ec_%s_labels.csv', rs_field);
    meta.measure          = struct('ec',  'rDCM A-matrix (effective connectivity)', ...
                                   'fc',  'Pearson r, raw (not Fisher-z)', ...
                                   'a1',  'split-half 1 EC', ...
                                   'a2',  'split-half 2 EC', ...
                                   'fc1', 'FC half 1', ...
                                   'fc2', 'FC half 2');
    meta.diagonal         = struct('ec', 'self-connection value', ...
                                   'fc', '1.0 (self-correlation), ignore');
    meta.subject_id_pattern = params.sub_id_pattern;
    if isfield(params, 'cond_pattern')
        meta.condition_pattern = params.cond_pattern;
    end
    meta.exported         = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
    meta.roi_names        = rs.roi_names(:)';   % row cell for clean JSON array

    fid = fopen(meta_path, 'w');
    if fid == -1
        error('bcx_export_ec: cannot write meta JSON: %s', meta_path);
    end
    fprintf(fid, '%s\n', jsonencode(meta));
    fclose(fid);

    %% --- Store record -----------------------------------------------

    export(i_rs).label             = rs_label;
    export(i_rs).parquet_path      = parquet_path;
    export(i_rs).labels_path       = labels_path;
    export(i_rs).meta_path         = meta_path;
    export(i_rs).qc_metrics_path   = qc_path;
    export(i_rs).N_subs_exported   = N_export;
    export(i_rs).connection_labels = conn_labels;
    export(i_rs).rows_malformed    = rows_malformed;

    bcx_log(params, 1, 'Exported EC: %s  (%d subs, %d connections)\n', ...
        parquet_path, N_export, N_conn);

end

end

function [A, why] = local_get_A(ec_out)
% The cell's EC matrix; why is '' when found, else what is wrong with the
% cell (the caller writes a NaN row).
    A   = [];
    why = '';
    if ~isstruct(ec_out)
        why = sprintf('the cell is a %s, not a struct', class(ec_out));
    elseif isfield(ec_out, 'A') && ~isempty(ec_out.A)
        A = ec_out.A;
    elseif isfield(ec_out, 'Ep') && isstruct(ec_out.Ep) && isfield(ec_out.Ep, 'A')
        A = ec_out.Ep.A;
    else
        why = 'no connectivity matrix (expected ec_out.A or ec_out.Ep.A)';
    end
end

function run_id = local_get_run_id(params)
    if isfield(params, 'log') && isfield(params.log, 'run_id')
        run_id = params.log.run_id;
    elseif isfield(params, 'run_id')
        run_id = params.run_id;
    else
        run_id = 'unknown';
    end
end

function val = local_get_scalar(s, field)
val = NaN;
if isempty(s) || ~isstruct(s) || ~isfield(s, field), return; end
v = s.(field);
if ~isempty(v), val = v(1); end
end

function val = local_qc_val(qc_cell, field, i_sub)
% Safe read of a per-subject vector from the qc struct.
val = NaN;
if ~isstruct(qc_cell) || ~isfield(qc_cell, field), return; end
v = qc_cell.(field);
if numel(v) >= i_sub, val = v(i_sub); end
end
