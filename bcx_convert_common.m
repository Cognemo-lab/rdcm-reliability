function varargout = bcx_convert_common(action, varargin)
%% bcx_convert_common — shared helpers of the bcx_convert_* input converters
%{
Not a converter. The four converters (bcx_convert_tsv, bcx_convert_xcpd,
bcx_convert_conn, bcx_convert_onesubmat) call it for the work they share.
Every error it raises carries the calling converter's id prefix (tag), e.g.
'bcx_convert_tsv:noFiles'.

Actions:
  v = bcx_convert_common('opt', params, field, default)
      params.input.<field>, or default when absent or empty.
  p = bcx_convert_common('path', params, p)
      p as given when absolute, else relative to params.dirs.root.
  [files, folder, pattern] = bcx_convert_common('files', params, tag, default_pattern)
      Files matching params.input.pattern (default: default_pattern; '**'
      allowed) under params.input.dir. Error <tag>:noFolder / <tag>:noFiles.
  label = bcx_convert_common('label', params, file, k, N)
      How messages name a file: its name at params.verbose >= 2, else
      "file k of N" (file names carry subject ids).
  id = bcx_convert_common('subid', params, file, tag, pattern, label)
      The subject id matched by pattern in the file name, plus "_ses-<x>"
      when params.input.ses_in_id is true. Error <tag>:noSubjectId.
  [y, names] = bcx_convert_common('read_table', file, tag, label)
      A numeric table, one row per volume: .tsv (tab), .csv (comma), .1D /
      .txt (whitespace, '#' comments). BIDS 'n/a' and empty fields are NaN.
      names = the header row, {} when there is none (a .1D header may be
      its last '#' comment line before the data). Every data row must have
      as many fields as the first row (<tag>:nonNumeric names the row; with
      a quoted header it says a quoted name may hold the delimiter).
  names = bcx_convert_common('read_names', params, file, tag)
      One ROI name per line (first field of a .csv / .tsv line).
  dt = bcx_convert_common('read_tr_json', file)
      RepetitionTime (or 1 / SamplingFrequency) from a JSON sidecar; NaN
      when the file or both fields are missing.
  [bad, n_listed] = bcx_convert_common('unfetched', paths)
      The paths (a cell; '' entries skipped) that are listed in their
      folder but have no content, as a DataLad / git-annex clone leaves a
      file it has not fetched: (a) a symlink whose target does not exist,
      found as an entry that dir lists but that is neither a file nor a
      folder to isfile / isfolder (both follow the link); (b) a file under
      1 KB whose first line starts with /annex/objects/ (an unlocked-mode
      pointer; only its first bytes are read). A path that is missing
      entirely is not returned (n_listed counts the paths present, with
      content or not). One isfile per path, fopen only for files.
  bcx_convert_common('require_fetched', params, tag, paths, root)
      Error <tag>:notFetched when any of paths is unfetched: the count,
      the first 10 paths relative to root (at params.verbose >= 2; file
      names carry subject ids), and how to fetch them.
  data = bcx_convert_common('finish', params, recs, tag, ctx)
      The checks every converter needs, then the converter contract.
      recs: struct array with .y [T x R], .names {1 x R}, .dt (NaN = not in
      the source), .subj, .label. ctx: .folder, .pattern, .ref_names ({} =
      the first file's names), .dup_hint (how to narrow the file match).
      Errors: <tag>:duplicateSubject, :duplicateROINames, :roiNameMismatch,
      :partialNaN, :noTR, :trMismatch, :trParams (its message names the
      case of a data TR of exactly 1.0 s, a common placeholder). Warnings
      <tag>:shortSeries, <tag>:placeholderTR (a source TR of exactly 1.0 s
      while params.rdcm.dt is not set), both also logged.
%}

switch action
    case 'opt',          varargout{1} = opt(varargin{:});
    case 'path',         varargout{1} = resolve_path(varargin{:});
    case 'files',        [varargout{1:3}] = find_files(varargin{:});
    case 'label',        varargout{1} = file_label(varargin{:});
    case 'subid',        varargout{1} = subject_id(varargin{:});
    case 'read_table',   [varargout{1:2}] = read_table(varargin{:});
    case 'read_names',   varargout{1} = read_names(varargin{:});
    case 'read_tr_json', varargout{1} = read_tr_json(varargin{:});
    case 'unfetched',    [varargout{1:max(1, nargout)}] = unfetched(varargin{:});
    case 'require_fetched', require_fetched(varargin{:});
    case 'finish',      varargout{1} = finish(varargin{:});
    otherwise
        error('bcx_convert_common:unknownAction', ...
            'bcx_convert_common: unknown action "%s".', action);
end
end

%% ===================================================================
%  OPTIONS, PATHS, FILES
%% ===================================================================

function v = opt(params, field, default)
v = default;
if isfield(params, 'input') && isfield(params.input, field) && ~isempty(params.input.(field))
    v = params.input.(field);
end
end

function p = resolve_path(params, p)
p = char(p);
is_abs = startsWith(p, {'/', '\', '~'}) || ~isempty(regexp(p, '^[A-Za-z]:[\\/]', 'once'));
if ~is_abs
    root = '';
    if isfield(params, 'dirs') && isfield(params.dirs, 'root'), root = params.dirs.root; end
    p = fullfile(root, p);
end
end

function [files, folder, pattern] = find_files(params, tag, default_pattern)
folder  = resolve_path(params, opt(params, 'dir', ''));
pattern = char(opt(params, 'pattern', default_pattern));
if ~isfolder(folder)
    error([tag ':noFolder'], '%s: params.input.dir is not a folder:\n  %s', tag, folder);
end
d = dir(fullfile(folder, pattern));
d = d(~[d.isdir] & ~startsWith({d.name}, '.'));
files = sort(fullfile({d.folder}, {d.name}));
if isempty(files)
    error([tag ':noFiles'], ['%s: 0 files match pattern "%s" in folder:\n  %s\n' ...
        'Set params.input.dir and params.input.pattern.'], tag, pattern, folder);
end
end

function label = file_label(params, file, k, N)
verbose = 2;
if isfield(params, 'verbose'), verbose = params.verbose; end
if verbose >= 2
    [~, b, e] = fileparts(file);
    label = ['file ' b e];
else
    label = sprintf('file %d of %d (params.verbose = 2 names it)', k, N);
end
end

function id = subject_id(params, file, tag, pattern, label)
[~, b, e] = fileparts(file);
name = [b e];
id = regexp(name, pattern, 'match', 'once');
if isempty(id)
    error([tag ':noSubjectId'], ['%s: the subject id pattern "%s" (params.sub_id_pattern) ' ...
        'matches nothing in the name of %s.'], tag, pattern, label);
end
if opt(params, 'ses_in_id', false)
    ses = regexp(name, 'ses-[A-Za-z0-9]+', 'match', 'once');
    if ~isempty(ses), id = [id '_' ses]; end
end
end

%% ===================================================================
%  READERS
%% ===================================================================

function [y, names] = read_table(file, tag, label)
[~, ~, ext] = fileparts(file);
switch lower(ext)
    case '.tsv',          delim = sprintf('\t'); ws = false;
    case '.csv',          delim = ',';           ws = false;
    case {'.1d', '.txt'}, delim = ' ';           ws = true;
    otherwise
        error([tag ':badExtension'], ...
            '%s: %s: extension "%s" is not .tsv, .csv, .1D or .txt.', tag, label, ext);
end

lines = regexp(fileread(file), '\r?\n', 'split');
names = {};
first_data = 1;
last_comment = [];
if ws
    is_comment = startsWith(strtrim(lines), '#');
    first_data = find(~is_comment & ~cellfun(@isempty, strtrim(lines)), 1);
    last_comment = find(is_comment(1:first_data - 1), 1, 'last');
    rows = lines(~is_comment);
else
    rows = lines;
end
rows = rows(~cellfun(@isempty, strtrim(rows)));
if ws && isempty(first_data), rows = {}; end
if isempty(rows)
    error([tag ':emptyTable'], '%s: %s has no rows.', tag, label);
end

% Header: a first row that is not all numbers
fields1 = split_row(rows{1}, delim, ws);
[~, ok1] = parse_row(rows{1}, delim, ws, numel(fields1));
quoted_header = false;
if ~ok1
    names = clean_names(fields1);
    quoted_header = contains(rows{1}, '"');
    rows(1) = [];
elseif ws && ~isempty(last_comment)
    cand = split_row(regexprep(strtrim(lines{last_comment}), '^#+', ''), delim, ws);
    if numel(cand) == numel(fields1), names = clean_names(cand); end
end
nC = numel(fields1);
if isempty(rows)
    error([tag ':emptyTable'], '%s: %s has a header but no data rows.', tag, label);
end

% Fast path: the whole body at once. Every row must have nC fields first:
% a short row next to a long one keeps the total count and would shift the
% later values into the wrong columns.
[parts, n_fields] = cellfun(@(r) normalise_row(r, delim, ws), rows, 'UniformOutput', false);
n_fields = [n_fields{:}];
bad_row = find(n_fields ~= nC, 1);
if ~isempty(bad_row)
    field_count_error(tag, label, bad_row, n_fields(bad_row), nC, quoted_header, delim);
end
v = sscanf(strjoin(parts, ' '), '%f');
if numel(v) == nC * numel(rows)
    y = reshape(v, nC, numel(rows))';
    return
end
for r = 1:numel(rows)
    f = split_row(rows{r}, delim, ws);
    [~, ok] = parse_row(rows{r}, delim, ws, nC);
    if ~ok
        bad = find(cellfun(@(s) isnan(str2double(s)) && ~is_nan_token(s), f), 1);
        error([tag ':nonNumeric'], '%s: %s, data row %d, column %d is not a number.', ...
            tag, label, r, bad);
    end
end
error([tag ':nonNumeric'], '%s: %s could not be read as numbers.', tag, label);
end

function f = split_row(row, delim, ws)
if ws
    f = regexp(strtrim(row), '\s+', 'split');
else
    f = strsplit(row, delim, 'CollapseDelimiters', false);
end
end

function [s, n] = normalise_row(row, delim, ws)
% n/a and empty fields -> NaN; delimiters -> spaces. n: the field count.
f = split_row(row, delim, ws);
n = numel(f);
f(cellfun(@is_nan_token, f)) = {'NaN'};
s = strjoin(f, ' ');
end

function field_count_error(tag, label, r, n, nC, quoted_header, delim)
% A data row whose field count differs from the first row's (R70, R72).
if quoted_header
    error([tag ':nonNumeric'], ['%s: %s, data row %d has %d fields but the header row has %d: ' ...
        'the header has quoted names, and a quoted name containing the delimiter (%s) is split at it ' ...
        '(rename that ROI, or set a names file).'], tag, label, r, n, nC, ...
        strrep(delim, sprintf('\t'), 'a tab'));
end
error([tag ':nonNumeric'], '%s: %s, data row %d has %d fields; the first row has %d.', ...
    tag, label, r, n, nC);
end

function [v, ok] = parse_row(row, delim, ws, nC)
v  = sscanf(normalise_row(row, delim, ws), '%f');
ok = numel(v) == nC;
end

function tf = is_nan_token(s)
tf = any(strcmpi(strtrim(s), {'', 'n/a', 'nan', 'na'}));
end

function names = clean_names(f)
names = strtrim(regexprep(f, '^"(.*)"$', '$1'));
names = reshape(names, 1, []);
end

function names = read_names(params, file, tag)
path = resolve_path(params, file);
if ~isfile(path)
    error([tag ':noNamesFile'], '%s: params.input.roi_names_file not found:\n  %s', tag, path);
end
lines = strtrim(regexp(fileread(path), '\r?\n', 'split'));
lines = lines(~cellfun(@isempty, lines));
names = cellfun(@(s) strtrim(regexprep(regexprep(s, '[,\t].*$', ''), '^"(.*)"$', '$1')), ...
    lines, 'UniformOutput', false);
names = reshape(names, 1, []);
if isempty(names)
    error([tag ':noNamesFile'], '%s: params.input.roi_names_file is empty:\n  %s', tag, path);
end
end

function dt = read_tr_json(file)
dt = NaN;
if ~isfile(file), return; end
try
    s = jsondecode(fileread(file));
catch
    return
end
if isfield(s, 'RepetitionTime') && isnumeric(s.RepetitionTime) && isscalar(s.RepetitionTime)
    dt = double(s.RepetitionTime);
elseif isfield(s, 'SamplingFrequency') && isnumeric(s.SamplingFrequency) && isscalar(s.SamplingFrequency)
    dt = 1 / double(s.SamplingFrequency);
end
end

%% ===================================================================
%  UNFETCHED FILES (DataLad / git-annex content not present)
%% ===================================================================

function [bad, n_listed] = unfetched(paths)
% n_listed: the paths that are present at all (with content or not)
paths = cellstr(paths);
paths = unique(paths(~cellfun(@isempty, paths)), 'stable');
is_bad = false(size(paths));
n_listed = 0;
for k = 1:numel(paths)
    p = paths{k};
    if isfile(p)
        n_listed = n_listed + 1;
        is_bad(k) = is_annex_pointer(p);
    elseif ~isfolder(p)
        % listed by dir, but stat fails: a symlink whose target is absent
        is_bad(k) = ~isempty(dir(p));
        n_listed = n_listed + is_bad(k);
    end
end
bad = reshape(paths(is_bad), 1, []);
end

function tf = is_annex_pointer(p)
% A git-annex pointer file: under 1 KB, first line /annex/objects/...
tf = false;
fid = fopen(p, 'r');
if fid < 0, return; end
fseek(fid, 0, 'eof');
n = ftell(fid);
if n > 0 && n < 1024
    frewind(fid);
    head = fread(fid, [1 n], 'uint8=>char');
    tf = startsWith(head, '/annex/objects/');
end
fclose(fid);
end

function require_fetched(params, tag, paths, root)
[bad, n_listed] = unfetched(paths);
if isempty(bad), return; end
n = numel(bad);
verbose = 2;
if isfield(params, 'verbose'), verbose = params.verbose; end
if verbose >= 2
    shown = cellfun(@(p) relative_path(p, root), bad(1:min(n, 10)), 'UniformOutput', false);
    list = sprintf('\n  %s', shown{:});
    if n > 10, list = sprintf('%s\n  (and %d more)', list, n - 10); end
    where = sprintf(' (paths relative to the input folder):%s', list);
else
    where = ' (params.verbose = 2 lists them; file names carry subject ids).';
end
error([tag ':notFetched'], ['%s: %d of the %d file(s) this conversion reads %s no content%s\n' ...
    'These look like DataLad / git-annex files whose content has not been fetched: run ' ...
    '`datalad get` on them (or on the folder) and run again.'], ...
    tag, n, n_listed, plural(n, 'has', 'have'), where);
end

function r = relative_path(p, root)
% p relative to root, with ../ for a file outside it; p itself when the
% two share no first folder (another drive).
a = strsplit(strrep(char(p), '\', '/'), '/');
b = strsplit(regexprep(strrep(char(root), '\', '/'), '/+$', ''), '/');
c = 0;
while c < min(numel(a) - 1, numel(b)) && strcmp(a{c + 1}, b{c + 1}), c = c + 1; end
if c == 0 || (c == 1 && isempty(a{1}) && numel(b) > 1)
    r = char(p);
    return
end
r = strjoin([repmat({'..'}, 1, numel(b) - c), a(c + 1:end)], '/');
end

function s = plural(n, one, many)
if n == 1, s = one; else, s = many; end
end

%% ===================================================================
%  FINISH: the shared checks, then the converter contract
%% ===================================================================

function data = finish(params, recs, tag, ctx)
N = numel(recs);
if ~isfield(ctx, 'dup_hint') || isempty(ctx.dup_hint)
    ctx.dup_hint = 'narrow params.input.pattern with task-/run-/atlas-, or set params.input.ses_in_id = true';
end

% --- One file per subject id -------------------------------------------
[ids, ~, j] = unique({recs.subj});
n_per_id = accumarray(j(:), 1);
if any(n_per_id > 1)
    error([tag ':duplicateSubject'], ['%s: %d subject id(s) matched more than one file ' ...
        '(%d files for %d ids; folder %s, pattern "%s"): %s.'], ...
        tag, sum(n_per_id > 1), N, numel(ids), ctx.folder, ctx.pattern, ctx.dup_hint);
end

% --- ROI names: no duplicates, one name set, columns aligned by name ---
ref = {};
if isfield(ctx, 'ref_names'), ref = ctx.ref_names; end
if isempty(ref), ref = recs(1).names; end
ref = reshape(ref, 1, []);
check_unique_names(ref, tag, 'the reference names');
n_reordered = 0;
for i = 1:N
    nm = reshape(recs(i).names, 1, []);
    check_unique_names(nm, tag, recs(i).label);
    missing = setdiff(ref, nm, 'stable');
    extra   = setdiff(nm, ref, 'stable');
    if ~isempty(missing) || ~isempty(extra)
        error([tag ':roiNameMismatch'], ['%s: %s has a different set of ROI names than %s ' ...
            '(%d missing, %d extra; e.g. %s). Every subject needs the same ROIs.'], ...
            tag, recs(i).label, ref_source(ctx, recs), numel(missing), numel(extra), ...
            first_of(missing, extra));
    end
    [~, idx] = ismember(ref, nm);
    if ~isequal(idx, 1:numel(ref)), n_reordered = n_reordered + 1; end
    recs(i).y = double(recs(i).y(:, idx));
end

% --- NaN: partly-NaN columns are an error, all-NaN ones pass ----------
n_partial_files = 0; n_partial_cols = 0; first_partial = '';
n_allnan = zeros(1, N);
for i = 1:N
    nonfin  = ~isfinite(recs(i).y);
    partial = any(nonfin, 1) & ~all(nonfin, 1);
    n_allnan(i) = sum(all(nonfin, 1));
    if any(partial)
        n_partial_files = n_partial_files + 1;
        n_partial_cols  = n_partial_cols + sum(partial);
        if isempty(first_partial)
            first_partial = sprintf('ROI "%s" in %s', ref{find(partial, 1)}, recs(i).label);
        end
    end
end
if n_partial_files > 0
    error([tag ':partialNaN'], ['%s: %d column(s) in %d of %d file(s) are partly NaN/Inf ' ...
        '(first: %s). rDCM needs complete series: fix the series upstream or drop the ROI.'], ...
        tag, n_partial_cols, n_partial_files, N, first_partial);
end

% --- TR: from the source, else params.rdcm.dt; one TR, equal to params -
pdt = NaN;
if isfield(params, 'rdcm') && isfield(params.rdcm, 'dt') && ~isempty(params.rdcm.dt) ...
        && params.rdcm.dt > 0
    pdt = params.rdcm.dt;
end
dts = [recs.dt];
from_source = ~isnan(dts);
if any(~from_source)
    if isnan(pdt)
        error([tag ':noTR'], ['%s: %d of %d file(s) carry no TR (no sidecar / project RT) ' ...
            'and params.rdcm.dt is not set: set params.rdcm.dt to the TR in seconds.'], ...
            tag, sum(~from_source), N);
    end
    dts(~from_source) = pdt;
end
if max(dts) - min(dts) > 1e-3
    [u, ~, jj] = unique(round(dts * 1000) / 1000);
    parts = arrayfun(@(k) sprintf('%d file(s) at %g s', sum(jj == k), u(k)), 1:numel(u), ...
        'UniformOutput', false);
    error([tag ':trMismatch'], '%s: the TR differs between files: %s. One run needs one TR.', ...
        tag, strjoin(parts, ', '));
end
if ~isnan(pdt) && abs(dts(1) - pdt) > 1e-3
    hint = '';
    if is_one_second(dts(1))
        hint = [' The data TR is exactly 1.0 s: 1.0 s is a common placeholder TR written by ' ...
            'some pipelines, so check the TR the scan used before changing params.rdcm.dt.'];
    end
    error([tag ':trParams'], ['%s: the data TR is %g s but params.rdcm.dt is %g s ' ...
        '(differ by more than 1 ms): set params.rdcm.dt to the data TR.%s'], tag, dts(1), pdt, hint);
end
if isnan(pdt) && any(from_source & is_one_second(dts))
    msg = sprintf(['%s: %d of %d file(s) give a TR of exactly 1.0 s and params.rdcm.dt is not ' ...
        'set: 1.0 s is a common placeholder TR written by some pipelines; check the TR the ' ...
        'scan used and set params.rdcm.dt to it.'], tag, sum(from_source & is_one_second(dts)), N);
    warning([tag ':placeholderTR'], '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
end

% --- Short series -------------------------------------------------------
T = arrayfun(@(r) size(r.y, 1), recs);
min_tp = 50;
if isfield(params, 'splithalf') && isfield(params.splithalf, 'min_timepoints')
    min_tp = params.splithalf.min_timepoints;
end
if any(T < 2 * min_tp)
    msg = sprintf(['%s: %d of %d series have fewer than %d volumes ' ...
        '(2 x params.splithalf.min_timepoints): the split halves will be short.'], ...
        tag, sum(T < 2 * min_tp), N, 2 * min_tp);
    warning([tag ':shortSeries'], '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
end

% --- Contract -------------------------------------------------------------
Yall = cell(1, N);
for i = 1:N
    Y.y    = recs(i).y;
    Y.dt   = dts(i);
    Y.name = ref;
    Y.subj = recs(i).subj;
    Yall{i} = Y;
    bcx_log(params, 2, '  %s: %d volumes x %d ROIs\n', recs(i).subj, T(i), numel(ref));
end
data.Yall          = Yall;
data.all_roi_names = ref;
data.subject_ids   = {recs.subj};

if all(from_source), tr_src = 'from the source';
elseif any(from_source), tr_src = 'from the source, else params.rdcm.dt';
else, tr_src = 'params.rdcm.dt';
end
bcx_log(params, 1, '%s: %d subjects, %d ROIs, %d-%d volumes, TR %g s (%s)\n', ...
    tag, N, numel(ref), min(T), max(T), dts(1), tr_src);
if n_reordered > 0
    bcx_log(params, 1, '%s: columns reordered by ROI name in %d of %d files\n', tag, n_reordered, N);
end
if any(n_allnan)
    bcx_log(params, 1, ['%s: %d file(s) have all-NaN ROIs (%d-%d per file); ' ...
        'bcx_diagnose_input drops them under exclude_ROI\n'], ...
        tag, sum(n_allnan > 0), min(n_allnan(n_allnan > 0)), max(n_allnan));
end
end

function tf = is_one_second(dt)
% A TR of exactly 1.0 s (within 1 microsecond): a common placeholder value.
tf = abs(dt - 1) < 1e-6;
end

function check_unique_names(names, tag, where)
[u, ~, j] = unique(names);
if numel(u) < numel(names)
    n = accumarray(j(:), 1);
    error([tag ':duplicateROINames'], '%s: %s has %d duplicate ROI name(s), e.g. "%s".', ...
        tag, where, sum(n > 1), u{find(n > 1, 1)});
end
end

function s = ref_source(ctx, recs)
if isfield(ctx, 'ref_names') && ~isempty(ctx.ref_names)
    s = 'params.input.roi_names_file';
else
    s = recs(1).label;
end
end

function s = first_of(missing, extra)
parts = {};
if ~isempty(missing), parts{end+1} = sprintf('missing "%s"', missing{1}); end
if ~isempty(extra),   parts{end+1} = sprintf('extra "%s"', extra{1}); end
s = strjoin(parts, ', ');
end
