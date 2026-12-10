function names = bcx_read_roi_list(path, known, params, caller, what)
%% bcx_read_roi_list — read params.filenames.roi_list (one ROI name per line), or network_labels
%{
  names = bcx_read_roi_list(path, known, params, caller)
  labels = bcx_read_roi_list(path, {}, params, caller, 'network_labels')

path    the list file, already resolved (bcx_convert_common('path', ...))
known   ROI names of the data ({} = unknown: no header check)
params  for the log (bcx_log)
caller  'bcx_define_roisets' or 'bcx_visual_qc': the prefix of the warning
        id and messages
what    'roi_list' (default) or 'network_labels'

Returns a {1 x N} cell of names, blank lines dropped:
  .csv  the first comma-separated field of each line, as TEXT (a list of ROI
        numbers stays a list of names); a quoted first field ("a, b") is kept
        whole without its quotes; blanks around a name are trimmed
  .txt  each whole line, trimmed
Any other extension is an error.

A header line: when the first name is not one of the known names while a
later one is, the first line is read as a header (e.g. "roi_name") and
skipped, with the warning <caller>:roiListHeader (also logged), so it
neither shows as an ROI nor shifts the positional alignment of
params.filenames.network_labels. One reader for setup (bcx_define_roisets)
and the visual-QC figures (bcx_visual_qc), so both read the same list.

what = 'network_labels': params.filenames.network_labels, one label per line
in the order of the full ROI list. Returns a {1 x N} cell of TEXT labels: the
first comma-separated field of each line (a quoted field kept whole without
its quotes), trimmed, for any text file (.csv, .txt, ...; a spreadsheet is an
error). Numeric labels stay text ("1" .. "7"), and " DMN" is "DMN". Only
blank lines are dropped (a line whose first field is empty keeps its place,
as ''), and the first line is never taken for a header, so the positions
are those the earlier readtable read gave for every text file of labels it
read without a blank line inside. Used by setup and the figures alike.
%}

if nargin >= 5 && strcmp(what, 'network_labels')
    names = read_labels(path, caller);
    return
end

[~, ~, ext] = fileparts(path);
switch lower(ext)
    case '.csv'
        names = csv_first_column(path);
    case '.txt'
        fid = fopen(path, 'r');
        raw = textscan(fid, '%s', 'Delimiter', '\n', 'Whitespace', '');
        fclose(fid);
        names = strtrim(raw{1})';
    otherwise
        error('%s: roi_list must be .csv or .txt (got "%s").', caller, ext);
end
names = reshape(names(~cellfun(@isempty, names)), 1, []);   % drop blank lines

known = as_cell(known);
if numel(names) >= 2 && ~isempty(known) ...
        && ~ismember(names{1}, known) && any(ismember(names(2:end), known))
    msg = sprintf(['%s: the first line of params.filenames.roi_list ("%s") is not a ROI ' ...
        'name of the data while later lines are: it is read as a header line and skipped ' ...
        '(the list then has %d names).'], caller, names{1}, numel(names) - 1);
    warning([caller ':roiListHeader'], '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
    names(1) = [];
end
end

function labels = read_labels(path, caller)
[~, ~, ext] = fileparts(path);
if ismember(lower(ext), {'.xls', '.xlsx', '.xlsm', '.xlsb', '.ods'})
    error('%s: network_labels must be a text file, one label per line (got "%s").', ...
        caller, ext);
end
[labels, blank] = csv_first_column(path);
labels = reshape(labels(~blank), 1, []);   % drop blank lines only
end

function [names, blank] = csv_first_column(path)
lines = regexp(fileread(path), '\r?\n', 'split');
blank = cellfun(@(l) isempty(strtrim(l)), lines);
names = cell(1, numel(lines));
for k = 1:numel(lines)
    q = regexp(lines{k}, '^\s*"([^"]*)"', 'tokens', 'once');
    if ~isempty(q)
        names{k} = strtrim(q{1});
    else
        names{k} = strtrim(regexprep(lines{k}, ',.*$', ''));
    end
end
end

function c = as_cell(x)
if isempty(x), c = {}; else, c = reshape(cellstr(x), 1, []); end
end
