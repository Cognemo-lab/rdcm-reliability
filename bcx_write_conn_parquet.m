function bcx_write_conn_parquet(out_path, subject_ids, conn_labels, M)
%BCX_WRITE_CONN_PARQUET  Write a subjects x connections matrix as Parquet.
%
%   Shared writer for the pipeline-2 handoff bundle (ec_/fc_/fc1_/fc2_/a1_/
%   a2_). Builds a table with a leading string 'subject_id' column followed
%   by one float64 column per connection and writes it with parquetwrite.
%
%   Connection columns are POSITIONAL, named c1..c<N_conn> (1-based). They
%   are deliberately NOT named by the semantic 'ROIj->ROIi' labels: MATLAB
%   caps table variable names at namelengthmax (63 chars) and parquetwrite
%   accepts only a table, so descriptive atlas labels (e.g.
%   'FP r (Frontal Pole Right)->IFG tri r (...)') cannot be stored as column
%   names. The authoritative source of the labels is meta.roi_names in
%   <label>_meta.json (interface 1, s1.3): the pipeline-2 loader rebuilds the
%   labels from it and assigns them to columns by position. The sidecar
%   ec_<label>_labels.csv (index,label,source_roi,target_roi), written by
%   bcx_export_ec, is for people; the loader does not read it
%   (brainconnx-analyze/docs/bundle_format.md, s1.3). Its `index` is
%   1..N_conn contiguous and equals the k in ck, and its row order is
%   column-major A(:) (source-grouped), because the sidecar and the
%   conn_labels passed here both come from bcx_connection_labels. conn_labels is used here
%   only to define N_conn and validate the size of M; it is not stored.
%
%   c1..cN are valid MATLAB identifiers, so a MATLAB parquetread needs no
%   'VariableNamingRule' handling and pandas reads the names back verbatim.
%
%   Rows for unavailable subjects carry NaN across all connection columns and
%   are never dropped or reordered, preserving the row alignment shared by
%   ec_/fc_/a1_/a2_/fc1_/fc2_ and qc_metrics_. Values are stored as native
%   float64 -- lossless, so there is no export-precision convention.
%
%   out_path     char           destination .parquet path
%   subject_ids  cell of char   one per row, in the shared subject order
%   conn_labels  cell of char   from bcx_connection_labels (N_conn = N_ROIs^2);
%                               defines N_conn only -- not written to the file
%   M            double         [N_subs x N_conn]

    N_subs = numel(subject_ids);
    N_conn = numel(conn_labels);

    if ~isequal(size(M), [N_subs, N_conn])
        error('bcx_write_conn_parquet:size', ...
              'matrix is %dx%d but expected %dx%d (N_subs x N_conn) for %s', ...
              size(M, 1), size(M, 2), N_subs, N_conn, out_path);
    end

    % Positional column names c1..cN_conn. k matches the labels CSV `index`
    % (1-based) and column k of M is A(:) element k (column-major), exactly
    % the row order bcx_connection_labels produces for the sidecar.
    col_names = arrayfun(@(k) sprintf('c%d', k), 1:N_conn, ...
                         'UniformOutput', false);
    T = array2table(M, 'VariableNames', col_names);

    % Leading identity column.
    T = addvars(T, string(subject_ids(:)), 'Before', 1, ...
                'NewVariableNames', 'subject_id');

    parquetwrite(out_path, T);
end
