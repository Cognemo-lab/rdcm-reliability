function data = bcx_convert_onesubmat(params)
%% bcx_convert_onesubmat — input converter: one .mat file per subject
%{
Set params.convert_input_fn = 'bcx_convert_onesubmat'. Each subject's
series is one variable [T x R] (rows = volumes, columns = ROIs) in its own
.mat file.

Options (params.input.*; paths relative to params.dirs.root or absolute):
  dir             folder to search (default: params.dirs.root)
  pattern         file pattern, '**' allowed (default '*.mat')
  var_y           the series variable (default 'y')
  var_names       the ROI-names variable, a cell / string array of R names
                  (default 'roi_names'); not needed with roi_names_file
  roi_names_file  one ROI name per line, in column order; wins over
                  var_names
  var_tr          optional: a variable holding the TR in seconds, one
                  positive number (default: params.rdcm.dt)
  ses_in_id       true: the subject id gets "_ses-<x>" (default false)
Also read: params.sub_id_pattern (default 'sub-[A-Za-z0-9]+'), matched in
the file name; params.rdcm.dt.

Columns are aligned by name to the first file (or the names file). One TR
for all files, equal to params.rdcm.dt (1 ms).

DataLad inputs: run `datalad get` first; files listed but not fetched
(git-annex) are named in one notFetched error before anything is read.

Errors (id bcx_convert_onesubmat:<id>): noFolder, noFiles, notFetched,
missingVariable (lists the variable names found), notMatrix,
namesCount, badTR, noNamesFile, noSubjectId, and the shared ones
(duplicateSubject, duplicateROINames, roiNameMismatch, partialNaN, noTR,
trMismatch, trParams). Warnings (bcx_convert_onesubmat:<id>): shortSeries,
placeholderTR.
%}

tag = 'bcx_convert_onesubmat';
id_pattern = 'sub-[A-Za-z0-9]+';
if isfield(params, 'sub_id_pattern') && ~isempty(params.sub_id_pattern)
    id_pattern = params.sub_id_pattern;
end
var_y     = char(bcx_convert_common('opt', params, 'var_y', 'y'));
var_names = char(bcx_convert_common('opt', params, 'var_names', 'roi_names'));
var_tr    = char(bcx_convert_common('opt', params, 'var_tr', ''));

[files, folder, pattern] = bcx_convert_common('files', params, tag, '*.mat');
names_file = bcx_convert_common('opt', params, 'roi_names_file', '');
check = files;
if ~isempty(names_file), check{end+1} = bcx_convert_common('path', params, names_file); end
bcx_convert_common('require_fetched', params, tag, check, folder);
ref = {};
if ~isempty(names_file)
    ref = bcx_convert_common('read_names', params, names_file, tag);
end

N = numel(files);
bcx_log(params, 1, '%s: %d file(s) match "%s" in %s\n', tag, N, pattern, folder);
recs = struct('y', cell(1, N), 'names', [], 'dt', [], 'subj', [], 'label', []);
for k = 1:N
    label = bcx_convert_common('label', params, files{k}, k, N);
    info = whos('-file', files{k});
    vars = {info.name};
    need = {var_y};
    if isempty(ref), need{end+1} = var_names; end %#ok<AGROW>
    if ~isempty(var_tr), need{end+1} = var_tr; end %#ok<AGROW>
    if ~all(ismember(need, vars))
        error('bcx_convert_onesubmat:missingVariable', ['bcx_convert_onesubmat: %s lacks %s ' ...
            '(variables found: %s). Set params.input.var_y / var_names / var_tr, or ' ...
            'params.input.roi_names_file.'], label, strjoin(setdiff(need, vars), ', '), strjoin(vars, ', '));
    end
    L = load(files{k}, need{:});

    y = L.(var_y);
    if ~isnumeric(y) || ~ismatrix(y)
        error('bcx_convert_onesubmat:notMatrix', ...
            'bcx_convert_onesubmat: %s: variable "%s" is not a 2-D numeric matrix.', label, var_y);
    end
    if isempty(ref)
        names = reshape(strtrim(cellstr(L.(var_names))), 1, []);
    else
        names = ref;
    end
    if size(y, 2) ~= numel(names)
        error('bcx_convert_onesubmat:namesCount', ['bcx_convert_onesubmat: %s: "%s" has %d ' ...
            'columns but there are %d ROI names.'], label, var_y, size(y, 2), numel(names));
    end
    dt = NaN;
    if ~isempty(var_tr)
        tr = L.(var_tr);
        if ~isnumeric(tr) || ~isscalar(tr) || ~isreal(tr) || ~(tr > 0) || ~isfinite(tr)
            if isnumeric(tr) && isscalar(tr)
                found = sprintf('%g', tr);
            else
                found = sprintf('a %s of size %s', class(tr), mat2str(size(tr)));
            end
            error('bcx_convert_onesubmat:badTR', ['bcx_convert_onesubmat: %s: variable "%s" ' ...
                '(params.input.var_tr) must hold the TR in seconds as one positive number ' ...
                '(found %s).'], label, var_tr, found);
        end
        dt = double(tr);
    end

    recs(k).y     = y;
    recs(k).names = names;
    recs(k).dt    = dt;
    recs(k).subj  = bcx_convert_common('subid', params, files{k}, tag, id_pattern, label);
    recs(k).label = label;
end

ctx = struct('folder', folder, 'pattern', pattern, 'ref_names', {ref});
data = bcx_convert_common('finish', params, recs, tag, ctx);
data.params_used.sub_id_pattern = id_pattern;

end
