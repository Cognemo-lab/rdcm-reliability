function export = bcx_export_fc(results, params, roi_subsets)
%% Preamble
%{
Exports functional connectivity for the pipeline-2 handoff, one set of files
per ROI subset:

  fc_<label>.parquet    full-session FC, subjects x connections, float64
  fc1_<label>.parquet   FC first half   (same split as the A1/A2 halves)
  fc2_<label>.parquet   FC second half

All three share the ec_<label> layout exactly — subject_id + one column per
connection, column-major FC(:)', source-grouped, so column k of any FC file
and column k of ec_<label>.parquet are the same ROI pair. FC is symmetric, so
the N^2 layout stores every connection twice; reader parity with EC is worth
more than the disk.

RAW r IS EXPORTED, not Fisher-z. See the bcx_fc_single preamble: the
transform belongs at the point of averaging. Values are native float64
(lossless). The FC diagonal is self-correlation = 1, not zeroed.

Per-subject scalars (tiers, N_TRs_half, subject_id_raw) and the consolidated
<label>_meta.json are written once by bcx_export_ec — not duplicated here.

SUBJECT ROWS ALIGN WITH ec_<label>.parquet by construction: same order, same
count, same subject-ID derivation (bcx_subject_id; duplicate ids are refused
before any file is written). A subject without FC carries NaN rows; one too
short to split has NaN fc1/fc2 rows only. Never dropped or reordered. A
malformed cell (FC, or FC1 / FC2 when present, not N x N) gets NaN fc, fc1
and fc2 rows and a WARNING line in the run's log naming the ROI set and row,
and the export goes on (D38).
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
results := struct from bcx_pipeline. Fields read: .fc, .grid, .qc
params  := struct — pipeline params. Key fields:
             .dirs.output
             .sub_id_pattern  char regexp (default: 'sub-[A-Za-z0-9]+')
             .input.ses_in_id logical (default: false; bcx_subject_id)
roi_subsets := struct array from params.roi_subsets_file
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
export := struct array (one element per ROI subset) with fields:
            .label .fc_path .fc1_path .fc2_path
            .N_subs_exported .N_subs_with_fc
            .rows_malformed  rows written as NaN for a malformed cell
%}

%% --- Defaults -------------------------------------------------------

if ~isfield(params, 'sub_id_pattern')
    params.sub_id_pattern = 'sub-[A-Za-z0-9]+';
end

if ~isfield(results, 'fc')
    error(['bcx_export_fc: results.fc is absent. FC is computed in ' ...
           'bcx_pipeline Section 6b; re-run the pipeline to populate it.']);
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

    FC_mat  = nan(N_subs, N_conn);
    FC1_mat = nan(N_subs, N_conn);
    FC2_mat = nan(N_subs, N_conn);

    subject_ids    = ids_all{i_rs};
    n_with_fc      = 0;
    rows_malformed = [];

    for i_sub = 1:N_subs

        fc_out = results.fc{i_rs, i_sub};
        if isempty(fc_out) || ~isstruct(fc_out) || ~isfield(fc_out, 'FC')
            continue    % leave NaN rows
        end

        % A malformed cell is one subject's error, not the run's (D38).
        why = local_bad_size(fc_out, N_ROIs);
        if ~isempty(why)
            bcx_log(params, 1, ['  WARNING [export fc]: ROI set "%s", row %d: %s; ' ...
                'written as NaN fc, fc1 and fc2 rows.\n'], rs_label, i_sub, why);
            rows_malformed(end+1) = i_sub; %#ok<AGROW>
            continue
        end

        FC_mat(i_sub, :)  = fc_out.FC(:)';
        if isfield(fc_out, 'FC1'), FC1_mat(i_sub, :) = fc_out.FC1(:)'; end
        if isfield(fc_out, 'FC2'), FC2_mat(i_sub, :) = fc_out.FC2(:)'; end
        n_with_fc         = n_with_fc + 1;

    end

    %% --- Write Parquet (full session + both halves) -----------------

    fc_path  = fullfile(export_dir, sprintf('fc_%s.parquet',  rs_field));
    fc1_path = fullfile(export_dir, sprintf('fc1_%s.parquet', rs_field));
    fc2_path = fullfile(export_dir, sprintf('fc2_%s.parquet', rs_field));

    bcx_write_conn_parquet(fc_path,  subject_ids, conn_labels, FC_mat);
    bcx_write_conn_parquet(fc1_path, subject_ids, conn_labels, FC1_mat);
    bcx_write_conn_parquet(fc2_path, subject_ids, conn_labels, FC2_mat);

    %% --- Store record -----------------------------------------------

    export(i_rs).label           = rs_label;
    export(i_rs).fc_path         = fc_path;
    export(i_rs).fc1_path        = fc1_path;
    export(i_rs).fc2_path        = fc2_path;
    export(i_rs).N_subs_exported = N_subs;
    export(i_rs).N_subs_with_fc  = n_with_fc;
    export(i_rs).rows_malformed  = rows_malformed;

    bcx_log(params, 1, ...
        'Exported FC: %s  (%d/%d subs with FC, %d connections)\n', ...
        fc_path, n_with_fc, N_subs, N_conn);

end

end

% --------------------------------------------------------------------------
function why = local_bad_size(fc_out, N_ROIs)
% '' when FC, and FC1 / FC2 where present, are N_ROIs x N_ROIs; else what is not.
why = '';
for f = {'FC', 'FC1', 'FC2'}
    if ~isfield(fc_out, f{1}), continue; end
    sz = size(fc_out.(f{1}));
    if ~isequal(sz, [N_ROIs N_ROIs])
        why = sprintf('%s is %s, expected %dx%d', f{1}, ...
            strjoin(arrayfun(@num2str, sz, 'UniformOutput', false), 'x'), N_ROIs, N_ROIs);
        return
    end
end
end
