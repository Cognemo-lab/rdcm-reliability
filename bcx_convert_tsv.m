function data = bcx_convert_tsv(params)
%% bcx_convert_tsv — input converter: one ROI-timeseries table per subject
%{
The generic converter (set params.convert_input_fn = 'bcx_convert_tsv'). One
text table per subject: rows are volumes, columns are ROIs. Covers BIDS
derivatives `*_timeseries.tsv` (e.g. nilearn NiftiLabelsMasker output),
other pipelines' CSV / text exports, and C-PAC `.1D` files with a names file.

Options (params.input.*; paths relative to params.dirs.root or absolute):
  dir             folder to search (default: params.dirs.root)
  pattern         file pattern, '**' allowed (default '**/*_timeseries.tsv').
                  The extension sets the format: .tsv (tab), .csv (comma),
                  .1D / .txt (whitespace, '#' comments). BIDS 'n/a' = NaN.
  roi_names_file  one ROI name per line, in column order. Use it when the
                  tables have no header or a meaningless one (C-PAC's
                  Mean_1, Mean_2, ...); it wins over the header, and its
                  count must equal the column count. A header that differs
                  from it (other names or order; Mean_<k> aside) is
                  counted in one warning (headerDiffers). With it, a first
                  row of exactly 1, 2, ..., R (ROIs named by number) is a
                  header, dropped with one warning (numericHeader).
  ses_in_id       true: the subject id gets "_ses-<x>" from the file name
                  (one subject, several sessions). Default false.
Also read: params.sub_id_pattern (default 'sub-[A-Za-z0-9]+'), matched in
the file name; params.rdcm.dt.

ROI names come from the header row (or the names file). Columns are aligned
BY NAME to the first file (or the names file); a different name set is an
error. Files that differ in a BIDS entity other than sub- / ses- (two
tasks or atlases under one pattern) give one warning with the counts per
value (mixedEntities). The TR comes from the JSON sidecar with the same stem
(RepetitionTime, or 1 / SamplingFrequency), else params.rdcm.dt; it must be
one TR for all files and equal params.rdcm.dt (1 ms).

DataLad inputs: run `datalad get` first; files listed but not fetched
(git-annex) are named in one notFetched error before anything is read.

Errors (id bcx_convert_tsv:<id>): noFolder, noFiles, notFetched, badExtension,
emptyTable, nonNumeric, noHeader, namesFileCount, noNamesFile, noSubjectId,
duplicateSubject, duplicateROINames, roiNameMismatch, partialNaN, noTR,
trMismatch, trParams. Warnings (bcx_convert_tsv:<id>, all logged): shortSeries,
placeholderTR, numericHeader, headerDiffers, mixedEntities.

Output: the converter contract (README "Input Converters") plus
data.params_used.sub_id_pattern.
%}

tag = 'bcx_convert_tsv';
id_pattern = 'sub-[A-Za-z0-9]+';
if isfield(params, 'sub_id_pattern') && ~isempty(params.sub_id_pattern)
    id_pattern = params.sub_id_pattern;
end

[files, folder, pattern] = bcx_convert_common('files', params, tag, '**/*_timeseries.tsv');
names_file = bcx_convert_common('opt', params, 'roi_names_file', '');
sidecars = regexprep(files, '\.[^.\\/]*$', '.json');
check = [files, sidecars];
if ~isempty(names_file), check{end+1} = bcx_convert_common('path', params, names_file); end
bcx_convert_common('require_fetched', params, tag, check, folder);
ref = {};
if ~isempty(names_file)
    ref = bcx_convert_common('read_names', params, names_file, tag);
end

N = numel(files);
bcx_log(params, 1, '%s: %d file(s) match "%s" in %s\n', tag, N, pattern, folder);
recs = struct('y', cell(1, N), 'names', [], 'dt', [], 'subj', [], 'label', []);
n_sidecar = 0;
n_numeric_header = 0;     % R71: a first row 1..R read as data, dropped
n_header_differs = 0;     % R74: a header that differs from the names file
for k = 1:N
    label = bcx_convert_common('label', params, files{k}, k, N);
    [y, header] = bcx_convert_common('read_table', files{k}, tag, label);
    if ~isempty(ref)
        if size(y, 2) ~= numel(ref)
            error('bcx_convert_tsv:namesFileCount', ['bcx_convert_tsv: %s has %d columns but ' ...
                'params.input.roi_names_file lists %d names.'], label, size(y, 2), numel(ref));
        end
        if isempty(header) && size(y, 1) > 1 && isequal(y(1, :), 1:size(y, 2))
            % ROIs named 1, 2, ..., R: the header reads as numbers
            y(1, :) = [];
            n_numeric_header = n_numeric_header + 1;
        elseif ~isempty(header) && ~isequal(reshape(header, 1, []), ref) ...
                && ~all(~cellfun(@isempty, regexp(header, '^Mean_[0-9]+$', 'once')))
            % (C-PAC's Mean_1, Mean_2, ... carry no names: not counted)
            n_header_differs = n_header_differs + 1;
        end
        names = ref;
    elseif isempty(header)
        error('bcx_convert_tsv:noHeader', ['bcx_convert_tsv: %s has no header row of ROI ' ...
            'names: set params.input.roi_names_file (one name per line, in column order).'], label);
    else
        names = header;
    end
    [p, b] = fileparts(files{k});
    recs(k).y     = y;
    recs(k).names = names;
    recs(k).dt    = bcx_convert_common('read_tr_json', fullfile(p, [b '.json']));
    recs(k).subj  = bcx_convert_common('subid', params, files{k}, tag, id_pattern, label);
    recs(k).label = label;
    n_sidecar = n_sidecar + ~isnan(recs(k).dt);
end
bcx_log(params, 1, '%s: TR from a JSON sidecar for %d of %d file(s)\n', tag, n_sidecar, N);
if n_numeric_header > 0
    warn(params, 'numericHeader', ['bcx_convert_tsv: in %d of %d file(s) the first row is ' ...
        '1, 2, ..., %d: read as a header of numeric ROI names and dropped (the names come ' ...
        'from params.input.roi_names_file).'], n_numeric_header, N, numel(ref));
end
if n_header_differs > 0
    warn(params, 'headerDiffers', ['bcx_convert_tsv: %d of %d file(s) have a header that ' ...
        'differs from params.input.roi_names_file (other names or another order); the names ' ...
        'file wins and labels the columns by position. Check that it belongs to these files.'], ...
        n_header_differs, N);
end
mixed_entities(params, files);

ctx = struct('folder', folder, 'pattern', pattern, 'ref_names', {ref});
data = bcx_convert_common('finish', params, recs, tag, ctx);
data.params_used.sub_id_pattern = id_pattern;

end

%% ===================================================================
%  LOCAL HELPERS
%% ===================================================================

function warn(params, id, fmt, varargin)
% A MATLAB warning bcx_convert_tsv:<id>, also logged.
msg = sprintf(fmt, varargin{:});
warning(['bcx_convert_tsv:' id], '%s', msg);
bcx_log(params, 1, 'WARNING: %s\n', msg);
end

function mixed_entities(params, files)
% R75: the matched files differ in a BIDS entity other than sub- / ses-
% (task-, atlas-, run-, ...): one cohort may mix tasks or atlases. Counts
% per entity value; sub- and ses- values are never shown.
N = numel(files);
vals = containers.Map();
for k = 1:N
    [~, b] = fileparts(files{k});
    tok = regexp(b, '(?:^|_)([a-zA-Z]+)-([a-zA-Z0-9]+)', 'tokens');
    for t = 1:numel(tok)
        key = tok{t}{1};
        if any(strcmp(key, {'sub', 'ses'})), continue; end
        if ~isKey(vals, key), vals(key) = repmat({'(none)'}, 1, N); end
        v = vals(key);
        v{k} = tok{t}{2};
        vals(key) = v;
    end
end
parts = {};
keys_ = keys(vals);
for k = 1:numel(keys_)
    [u, ~, j] = unique(vals(keys_{k}));
    if numel(u) < 2, continue; end
    n = accumarray(j(:), 1);
    parts{end+1} = sprintf('%s-: %s', keys_{k}, strjoin(arrayfun(@(i) ...
        sprintf('%s %d', u{i}, n(i)), 1:numel(u), 'UniformOutput', false), ', ')); %#ok<AGROW>
end
if ~isempty(parts)
    warn(params, 'mixedEntities', ['bcx_convert_tsv: the %d matched files differ in BIDS ' ...
        'entities other than sub- / ses- (files per value: %s). One run should hold one ' ...
        'task and one atlas: narrow params.input.pattern if this is not intended.'], ...
        N, strjoin(parts, '; '));
end
end
