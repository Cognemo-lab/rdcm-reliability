function export = bcx_export_splithalf(results, params, roi_subsets)
%% Preamble
%{
Exports the per-subject split-half EC matrices for the pipeline-2 handoff:

  a1_<label>.parquet   first-half EC, subjects x connections, float64
  a2_<label>.parquet   second-half EC

WHY THIS EXISTS. Pipeline 2 recomputes reliability INSIDE each cross-validation
fold — on the training subjects only — because reliability filtering is
data-driven and a full-sample filter leaks across the fold boundary. Recomputing
needs A1 and A2 per subject; the summary ICCs in qc_metrics_<label>.csv are
full-sample scalars and cannot be recomputed on a subset. This is purely an
export of matrices that already exist in results.sh — no re-estimation.

Same layout and column labels as ec_<label>.parquet (subject_id + one column per
connection, column-major A(:)', source-grouped), so a1_/a2_ stay row- and
column-aligned with ec_ and the reliability filter can subset them by fold.
Values are native float64 (lossless).

NaN ROWS MEAN UNAVAILABLE, NOT ZERO. A subject whose split-half estimation
failed keeps its row, filled with NaN across all connection columns.
qc_metrics_<label>.csv carries sh_available (and N_TRs_half); test that flag
rather than probing for NaN. Those per-subject scalars, and the consolidated
<label>_meta.json, are written by bcx_export_ec — not here.

A malformed cell (A1 or A2 missing beside the other, or not N x N) gets NaN
a1 / a2 rows and a WARNING line in the run's log naming the ROI set and row,
and the export goes on (D38). Its sh_available in qc_metrics_ (computed
before the export, from the presence of A1) is not changed.

SUBJECT ROWS ALIGN WITH ec_<label>.parquet by construction: same order, same
count, same subject-ID derivation (bcx_subject_id; duplicate ids are refused
before any file is written).
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
results := struct from bcx_pipeline. Fields read: .sh, .grid, .qc
params  := struct — pipeline params. Key fields:
             .dirs.output
             .sub_id_pattern  char regexp (default: 'sub-[A-Za-z0-9]+')
             .input.ses_in_id logical (default: false; bcx_subject_id)
roi_subsets := struct array from params.roi_subsets_file
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
export := struct array (one element per ROI subset) with fields:
            .label .a1_path .a2_path .N_subs_exported .N_subs_available
            .rows_malformed  rows written as NaN for a malformed cell
%}

%% --- Defaults -------------------------------------------------------

if ~isfield(params, 'sub_id_pattern')
    params.sub_id_pattern = 'sub-[A-Za-z0-9]+';
end

N_roisets = numel(roi_subsets);
export    = struct();

% Subject ids of every ROI set first: a duplicate id refuses the export
% (bcx_subject_id:duplicateId) before any file is written.
ids_all = cell(N_roisets, 1);
for i_rs = 1:N_roisets
    ids_all{i_rs} = bcx_subject_id(results, i_rs, params, roi_subsets(i_rs).label);
end

export_dir = fullfile(params.dirs.output, 'export');
if ~isfolder(export_dir), mkdir(export_dir); end

%% --- Loop over ROI subsets ------------------------------------------

for i_rs = 1:N_roisets

    rs       = roi_subsets(i_rs);
    rs_label = rs.label;
    rs_field = matlab.lang.makeValidName(rs_label);
    N_ROIs   = numel(rs.roi_names);

    conn_labels = bcx_connection_labels(rs.roi_names);
    N_conn      = numel(conn_labels);   % N_ROIs^2

    qc_cell = results.qc{i_rs};
    N_subs  = qc_cell.N_subs;

    A1_mat = nan(N_subs, N_conn);
    A2_mat = nan(N_subs, N_conn);

    subject_ids    = ids_all{i_rs};
    n_avail        = 0;
    rows_malformed = [];

    for i_sub = 1:N_subs

        sh_out = results.sh{i_rs, i_sub};
        if isempty(sh_out) || ~isstruct(sh_out) || ~isfield(sh_out, 'A1')
            continue    % leave NaN rows
        end

        % A malformed cell is one subject's error, not the run's (D38).
        why = local_bad_size(sh_out, N_ROIs);
        if ~isempty(why)
            bcx_log(params, 1, ['  WARNING [export split-half]: ROI set "%s", row %d: %s; ' ...
                'written as NaN a1 and a2 rows.\n'], rs_label, i_sub, why);
            rows_malformed(end+1) = i_sub; %#ok<AGROW>
            continue
        end

        A1_mat(i_sub, :) = sh_out.A1(:)';
        A2_mat(i_sub, :) = sh_out.A2(:)';
        n_avail          = n_avail + 1;

    end

    %% --- Write Parquet ----------------------------------------------

    a1_path = fullfile(export_dir, sprintf('a1_%s.parquet', rs_field));
    a2_path = fullfile(export_dir, sprintf('a2_%s.parquet', rs_field));

    bcx_write_conn_parquet(a1_path, subject_ids, conn_labels, A1_mat);
    bcx_write_conn_parquet(a2_path, subject_ids, conn_labels, A2_mat);

    %% --- Store record -----------------------------------------------

    export(i_rs).label            = rs_label;
    export(i_rs).a1_path          = a1_path;
    export(i_rs).a2_path          = a2_path;
    export(i_rs).N_subs_exported  = N_subs;
    export(i_rs).N_subs_available = n_avail;
    export(i_rs).rows_malformed   = rows_malformed;

    bcx_log(params, 1, ...
        'Exported split-half EC: %s  (%d/%d subs with A1/A2)\n', ...
        a1_path, n_avail, N_subs);

end

end

% --------------------------------------------------------------------------
function why = local_bad_size(sh_out, N_ROIs)
% '' when A1 and A2 are both N_ROIs x N_ROIs; else what is not.
why = '';
for f = {'A1', 'A2'}
    if ~isfield(sh_out, f{1})
        why = sprintf('%s is missing', f{1});
        return
    end
    sz = size(sh_out.(f{1}));
    if ~isequal(sz, [N_ROIs N_ROIs])
        why = sprintf('%s is %s, expected %dx%d', f{1}, ...
            strjoin(arrayfun(@num2str, sz, 'UniformOutput', false), 'x'), N_ROIs, N_ROIs);
        return
    end
end
end
