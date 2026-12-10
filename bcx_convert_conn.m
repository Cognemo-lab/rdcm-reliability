function data = bcx_convert_conn(params)
%% bcx_convert_conn — input converter: CONN toolbox ROI files
%{
Set params.convert_input_fn = 'bcx_convert_conn'. Reads the ROI series the
CONN toolbox stores per subject and condition,
  <conn project>/results/preprocessing/ROI_Subject###_Condition###.mat
with plain `load` (CONN itself is not needed). Of each file it loads only
data, names and conditionweights.

Options (params.input.*; paths relative to params.dirs.root or absolute):
  dir             the CONN project folder (conn_<name>/, holding results/),
                  or the results/preprocessing folder itself
  project_file    the project file (default: <dir>.mat, i.e. conn_<name>.mat
                  next to the folder, if it exists). Gives the TR
                  (CONN_x.Setup.RT), the condition names and the first-level
                  covariate names.
  condition       condition index (default 1) or name (needs the project
                  file: CONN_x.Setup.conditions.names)
  roi_include     regular expression: keep exactly the entries whose name
                  matches (overrides the default drop list below)
  subject_map     CSV of "Subject###,<id>" lines: the subject ids to use
                  (default: the Subject### from the file name). Every
                  mapped id must be matched whole by params.sub_id_pattern
                  (the export re-applies it), else mapIdPattern
  allow_noncontiguous  true: a kept-volume selection with gaps passes with a
                  warning (default false; not recommended)
Also read: params.rdcm.dt; params.sub_id_pattern (with subject_map).

VOLUMES. conditionweights{1} holds the condition's weight per volume; the
volumes kept are those with a weight > 0 (logged as n of n), unscaled:
a kept weight below 1 (a tapered block) is warned (fractionalWeights). Ignoring it
feeds every condition the same volumes. rDCM needs evenly spaced volumes,
so a kept selection that is not one contiguous block (sessions joined, or
scrubbed volumes) is an error unless params.input.allow_noncontiguous.

ROIs. The ROI files also hold CONN's non-atlas entries; they are dropped by
name: Grey Matter, White Matter, CSF, the first-level covariates (the
project's covariate names, and names starting realignment, scrubbing or
QC_) and the effect-of-condition terms ("Effect of <condition>"). Every other
entry is kept; params.input.roi_include replaces this rule. Without a
project file the covariate names are unknown: the log says so (level 1),
with the number of kept entries and of those without an <atlas>.<label>
name. A ROI with several columns (CONN dimensions > 1) is reduced to its
first column (warning multiColumnROI, with the number of such
ROIs). CONN's own extraction (conn_process.m step 4: rex 'eigenvariate'
with dims = dimensions, pca = 1 by default; rex.m) stores the ROI's mean in
column 1 and principal components orthogonal to it after it, so column 1
is used (it is the series a 1-dimension ROI would give). With
CONN_x.Setup.extractSVD (project file) column 1 is the first SVD
component instead: warned (svdFirstColumn) and kept.

TR: CONN_x.Setup.RT (one value, or one per subject), else params.rdcm.dt;
one TR for all subjects, equal to params.rdcm.dt (1 ms).

DataLad inputs: run `datalad get` first; files listed but not fetched
(git-annex) are named in one notFetched error before anything is read.

Errors (id bcx_convert_conn:<id>): noFolder, noFiles, badProject,
unknownCondition, missingVariable, weightsLength, noVolumes, noncontiguous,
noROIs, noSubjectMap, subjectMapMissing, mapIdPattern, notFetched, and the
shared ones (duplicateSubject, duplicateROINames, roiNameMismatch,
partialNaN, noTR, trMismatch, trParams). Warnings (all logged):
multiColumnROI, svdFirstColumn, fractionalWeights, noncontiguous (when allowed),
shortSeries, placeholderTR.
%}

tag = 'bcx_convert_conn';

%% --- Folders and the project file -------------------------------------

folder = bcx_convert_common('path', params, bcx_convert_common('opt', params, 'dir', ''));
folder = regexprep(folder, '[\\/]+$', '');
roi_dir = fullfile(folder, 'results', 'preprocessing');
if ~isfolder(roi_dir), roi_dir = folder; end
if ~isfolder(roi_dir)
    error('bcx_convert_conn:noFolder', 'bcx_convert_conn: params.input.dir is not a folder:\n  %s', folder);
end

pf = bcx_convert_common('opt', params, 'project_file', '');
if isempty(pf)
    % the default <dir>.mat, if it is there (with content or not yet fetched)
    if isfile([folder '.mat']) || ~isempty(bcx_convert_common('unfetched', {[folder '.mat']}))
        pf = [folder '.mat'];
    end
else
    pf = bcx_convert_common('path', params, pf);
end
if ~isempty(pf) && ~isfile(pf) && isempty(bcx_convert_common('unfetched', {pf}))
    error('bcx_convert_conn:badProject', 'bcx_convert_conn: project file not found:\n  %s', pf);
end
map_file = bcx_convert_common('opt', params, 'subject_map', '');
mp = '';
if ~isempty(map_file), mp = bcx_convert_common('path', params, map_file); end

%% --- Condition -----------------------------------------------------------

% A condition given by name needs the project file before its ROI files are
% known; an unfetched project file is then reported with the ROI files of
% every condition.
cond = bcx_convert_common('opt', params, 'condition', 1);
by_name = ischar(cond) || isstring(cond);
RT = []; cond_names = {}; cov_names = {};
is_svd = false;               % CONN_x.Setup.extractSVD (column 1 is then no mean)
if by_name
    if ~isempty(pf)
        if ~isempty(bcx_convert_common('unfetched', {pf}))
            bcx_convert_common('require_fetched', params, tag, ...
                [{pf, mp}, roi_files(roi_dir, 'ROI_Subject*_Condition*.mat')], folder);
        end
        [RT, cond_names, cov_names, is_svd] = read_project(pf);
    end
    c = find(strcmp(cond_names, char(cond)), 1);
    if isempty(c)
        if isempty(cond_names), have = 'no project file with condition names';
        else, have = ['conditions: ' strjoin(cond_names, ', ')]; end
        error('bcx_convert_conn:unknownCondition', ...
            'bcx_convert_conn: condition "%s" not found (%s).', char(cond), have);
    end
    cond = c;
end
pattern = sprintf('ROI_Subject*_Condition%03d.mat', cond);
files = roi_files(roi_dir, pattern);
if isempty(files)
    error('bcx_convert_conn:noFiles', ['bcx_convert_conn: 0 files match pattern "%s" in folder:\n  %s\n' ...
        'Set params.input.dir (the CONN project folder) and params.input.condition.'], pattern, roi_dir);
end

% Every file this conversion reads, in one pass, before reading the ROI files
bcx_convert_common('require_fetched', params, tag, [{pf, mp}, files], folder);
if ~by_name && ~isempty(pf), [RT, cond_names, cov_names, is_svd] = read_project(pf); end
N = numel(files);
bcx_log(params, 1, '%s: %d subject file(s) for condition %d in %s\n', tag, N, cond, roi_dir);

%% --- Subject ids ---------------------------------------------------------

id_map = containers.Map();
if ~isempty(map_file)
    if ~isfile(mp)
        error('bcx_convert_conn:noSubjectMap', 'bcx_convert_conn: params.input.subject_map not found:\n  %s', mp);
    end
    lines = strtrim(regexp(fileread(mp), '\r?\n', 'split'));
    for k = 1:numel(lines)
        f = strtrim(strsplit(lines{k}, ','));
        if numel(f) >= 2 && ~isempty(regexp(f{1}, '^Subject[0-9]+$', 'once'))
            id_map(f{1}) = f{2};
        end
    end
end

%% --- Read each subject ---------------------------------------------------

roi_include = bcx_convert_common('opt', params, 'roi_include', '');
allow_gaps  = bcx_convert_common('opt', params, 'allow_noncontiguous', false);
recs = struct('y', cell(1, N), 'names', [], 'dt', [], 'subj', [], 'label', []);
kept = zeros(1, N); total = zeros(1, N);
n_gaps = 0; n_multi = 0; dropped = {}; n_unmapped = 0;
multi_names = {};          % R82: ROIs with more than one column
n_frac = 0;                % R80: subjects with a kept weight below 1
kept_names = {};
for k = 1:N
    label = bcx_convert_common('label', params, files{k}, k, N);
    info = whos('-file', files{k});
    vars = {info.name};
    need = {'data', 'names', 'conditionweights'};
    if ~all(ismember(need, vars))
        error('bcx_convert_conn:missingVariable', ['bcx_convert_conn: %s lacks %s ' ...
            '(variables found: %s).'], label, strjoin(setdiff(need, vars), ', '), strjoin(vars, ', '));
    end
    L = load(files{k}, need{:});

    % Volumes: weight > 0 in conditionweights{1}
    w = L.conditionweights;
    if iscell(w), w = w{1}; end
    w = double(w(:));
    keep = find(w > 0);
    total(k) = numel(w);
    kept(k)  = numel(keep);
    n_frac = n_frac + any(w(keep) < 1);
    if isempty(keep)
        error('bcx_convert_conn:noVolumes', ...
            'bcx_convert_conn: %s: conditionweights{1} keeps no volume (all weights <= 0).', label);
    end
    if any(diff(keep) ~= 1)
        n_gaps = n_gaps + 1;
        if ~allow_gaps
            error('bcx_convert_conn:noncontiguous', ['bcx_convert_conn: %s: the volumes ' ...
                'kept by conditionweights{1} (%d of %d) are not one contiguous block. rDCM ' ...
                'needs evenly spaced volumes: one session per condition, no scrubbing; or set ' ...
                'params.input.allow_noncontiguous = true (not recommended).'], label, kept(k), total(k));
        end
    end

    % ROIs: drop CONN's non-atlas entries (or keep roi_include)
    names = cellstr(L.names);
    names = reshape(strtrim(names), 1, []);
    if ~isempty(roi_include)
        use = ~cellfun(@isempty, regexp(names, roi_include, 'once'));
    else
        use = ~non_atlas(names, cov_names, cond_names);
    end
    if ~any(use)
        error('bcx_convert_conn:noROIs', 'bcx_convert_conn: %s: no ROI entry is left after %s.', ...
            label, ternary(isempty(roi_include), 'dropping the non-atlas entries', 'params.input.roi_include'));
    end
    dropped = union(dropped, names(~use));
    kept_names = union(kept_names, names(use));
    idx = find(use);
    y = zeros(kept(k), numel(idx));
    for r = 1:numel(idx)
        x = double(L.data{idx(r)});
        if size(x, 1) ~= total(k)
            error('bcx_convert_conn:weightsLength', ['bcx_convert_conn: %s: ROI "%s" has %d ' ...
                'volumes but conditionweights{1} has %d.'], label, names{idx(r)}, size(x, 1), total(k));
        end
        if size(x, 2) > 1
            % CONN (rex 'eigenvariate', pca = 1): column 1 is the ROI mean,
            % the later columns principal components orthogonal to it
            x = x(:, 1);
            n_multi = n_multi + 1;
            multi_names{end+1} = names{idx(r)}; %#ok<AGROW>
        end
        y(:, r) = x(keep);
    end

    % Subject id and TR
    tok = regexp(files{k}, 'Subject([0-9]+)_Condition[0-9]+\.mat$', 'tokens', 'once');
    subj = ['Subject' tok{1}];
    num  = str2double(tok{1});
    if ~isempty(map_file)
        if isKey(id_map, subj), subj = id_map(subj); else, n_unmapped = n_unmapped + 1; end
    end
    dt = NaN;
    if isscalar(RT), dt = RT;
    elseif num >= 1 && num <= numel(RT), dt = RT(num);
    end

    recs(k).y     = y;
    recs(k).names = names(idx);
    recs(k).dt    = dt;
    recs(k).subj  = subj;
    recs(k).label = label;
    bcx_log(params, 2, '  %s: kept %d of %d volumes\n', subj, kept(k), total(k));
end
if n_unmapped > 0
    error('bcx_convert_conn:subjectMapMissing', ['bcx_convert_conn: %d of %d subject(s) ' ...
        'are not in params.input.subject_map.'], n_unmapped, N);
end
if ~isempty(map_file)
    check_mapped_ids(params, {recs.subj});
end

%% --- Log -------------------------------------------------------------------

if all(kept == kept(1)) && all(total == total(1))
    bcx_log(params, 1, '%s: conditionweights applied: kept %d of %d volumes in all %d subjects\n', ...
        tag, kept(1), total(1), N);
else
    bcx_log(params, 1, '%s: conditionweights applied: kept %d-%d of %d-%d volumes per subject\n', ...
        tag, min(kept), max(kept), min(total), max(total));
end
bcx_log(params, 1, '%s: %d non-atlas entr%s dropped\n', tag, numel(dropped), ternary(isscalar(dropped), 'y', 'ies'));
bcx_log(params, 2, '  dropped: %s\n', strjoin(dropped, ', '));
if n_gaps > 0
    msg = sprintf(['bcx_convert_conn: the kept volumes are not contiguous in %d of %d ' ...
        'subject(s) (allowed by params.input.allow_noncontiguous).'], n_gaps, N);
    warning('bcx_convert_conn:noncontiguous', '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
end
if n_multi > 0
    n_rois_multi = numel(unique(multi_names));
    if is_svd
        what = 'their first column was used';
    elseif isempty(pf)
        what = ['their first column (CONN''s ROI mean) was used; without a project file ' ...
            'CONN_x.Setup.extractSVD cannot be checked (with it, column 1 is the first SVD ' ...
            'component, not the mean)'];
    else
        what = 'their first column (CONN''s ROI mean) was used';
    end
    msg = sprintf(['bcx_convert_conn: %d ROI(s) had several columns (CONN dimensions > 1; ' ...
        '%d series over %d subject(s)); %s.'], n_rois_multi, n_multi, N, what);
    warning('bcx_convert_conn:multiColumnROI', '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
    bcx_log(params, 2, '  multi-column ROIs: %s\n', strjoin(unique(multi_names), ', '));
    if is_svd
        msg = sprintf(['bcx_convert_conn: the project sets CONN_x.Setup.extractSVD, so column 1 ' ...
            'of the %d multi-column ROI(s) is the first SVD component of the ROI''s voxels, ' ...
            'not the ROI mean; column 1 is kept. For the mean, re-extract them in CONN with ' ...
            'extractSVD off (or dimensions = 1).'], n_rois_multi);
        warning('bcx_convert_conn:svdFirstColumn', '%s', msg);
        bcx_log(params, 1, 'WARNING: %s\n', msg);
    end
end
if n_frac > 0
    msg = sprintf(['bcx_convert_conn: in %d of %d subject(s) some kept volumes have a ' ...
        'condition weight between 0 and 1 (a tapered or partial condition block); they are ' ...
        'kept at full weight (unscaled).'], n_frac, N);
    warning('bcx_convert_conn:fractionalWeights', '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
end
if ~isempty(RT)
    bcx_log(params, 1, '%s: TR from the project file (CONN_x.Setup.RT)\n', tag);
end
if isempty(pf)
    % No project file: first-level covariate names are unknown, so a
    % covariate the user named (other than realignment / scrubbing / QC_)
    % is kept as a ROI. CONN names atlas ROIs <file>.<label> (atlas.*,
    % networks.*): count the kept entries without such a prefix.
    no_prefix = kept_names(~contains(kept_names, '.'));
    bcx_log(params, 1, ['%s: no project file (params.input.project_file, or <dir>.mat next ' ...
        'to the folder): the TR, condition names and first-level covariate names are unknown; ' ...
        '%d entr%s kept as ROIs, %d without an <atlas>.<label> name (a covariate named by the ' ...
        'user would be among these: set params.input.project_file or roi_include)\n'], ...
        tag, numel(kept_names), ternary(isscalar(kept_names), 'y', 'ies'), numel(no_prefix));
    if ~isempty(no_prefix)
        bcx_log(params, 2, '  kept without an <atlas>.<label> name: %s\n', strjoin(no_prefix, ', '));
    end
end

ctx = struct('folder', roi_dir, 'pattern', pattern, 'ref_names', {{}}, ...
    'dup_hint', 'check params.input.subject_map (two Subject### map to one id)');
data = bcx_convert_common('finish', params, recs, tag, ctx);
data.params_used = struct();
if isempty(map_file)
    data.params_used.sub_id_pattern = 'Subject[0-9]+';   % mapped ids keep params.sub_id_pattern
end

end

%% ===================================================================
%  LOCAL HELPERS
%% ===================================================================

function check_mapped_ids(params, ids)
% R84: the export re-applies params.sub_id_pattern to every id
% (bcx_subject_id) and falls back to the text before the first '_' or '.'
% when it does not match, so a mapped id must be matched WHOLE by it.
pattern = 'sub-[A-Za-z0-9]+';
if isfield(params, 'sub_id_pattern') && ~isempty(params.sub_id_pattern)
    pattern = params.sub_id_pattern;
end
whole = cellfun(@(id) strcmp(regexp(id, pattern, 'match', 'once'), id), ids);
if all(whole), return; end
verbose = 2;
if isfield(params, 'verbose'), verbose = params.verbose; end
if verbose >= 2
    eg = sprintf(' (e.g. "%s")', ids{find(~whole, 1)});
else
    eg = ' (params.verbose = 2 names one)';
end
error('bcx_convert_conn:mapIdPattern', ['bcx_convert_conn: %d of %d subject id(s) from ' ...
    'params.input.subject_map are not matched whole by params.sub_id_pattern "%s"%s. The ' ...
    'export re-applies that pattern to every id, so such ids would be cut short or merged. ' ...
    'Set params.sub_id_pattern to a pattern that matches the whole mapped ids (e.g. ' ...
    '''[A-Za-z0-9_-]+''), or map to ids of the form sub-<label>.'], ...
    sum(~whole), numel(ids), pattern, eg);
end

function tf = non_atlas(names, cov_names, cond_names)
% CONN's entries that are not atlas ROIs.
tissue = ismember(lower(names), {'grey matter', 'gray matter', 'white matter', 'csf'});
covar  = ismember(names, cov_names) | ...
         ~cellfun(@isempty, regexpi(names, '^(realignment|scrubbing|QC_)', 'once'));
effect = ~cellfun(@isempty, regexpi(names, '^effect of ', 'once'));
if ~isempty(cond_names)
    effect = effect | ismember(lower(names), lower(strcat('effect of', {' '}, cond_names(:)')));
end
tf = tissue | covar | effect;
end

function [RT, cond_names, cov_names, is_svd] = read_project(pf)
% TR, condition names, first-level covariate names and the extractSVD flag
% from CONN_x.Setup.
RT = []; cond_names = {}; cov_names = {}; is_svd = false;
S = load(pf, 'CONN_x');
if ~isfield(S, 'CONN_x') || ~isfield(S.CONN_x, 'Setup')
    error('bcx_convert_conn:badProject', ...
        'bcx_convert_conn: the project file holds no CONN_x.Setup:\n  %s', pf);
end
Setup = S.CONN_x.Setup;
if isfield(Setup, 'RT'), RT = double(Setup.RT(:))'; end
if isfield(Setup, 'extractSVD') && ~isempty(Setup.extractSVD)
    is_svd = logical(Setup.extractSVD(1));
end
if isfield(Setup, 'conditions') && isfield(Setup.conditions, 'names')
    cond_names = cellstr(Setup.conditions.names);
end
if isfield(Setup, 'l1covariates') && isfield(Setup.l1covariates, 'names')
    cov_names = cellstr(Setup.l1covariates.names);
end
cond_names = cond_names(~cellfun(@isempty, cond_names) & ~strcmp(cond_names, ' '));
cov_names  = cov_names(~cellfun(@isempty, cov_names) & ~strcmp(cov_names, ' '));
end

function files = roi_files(roi_dir, pattern)
d = dir(fullfile(roi_dir, pattern));
d = d(~[d.isdir] & ~startsWith({d.name}, '.'));
files = sort(fullfile({d.folder}, {d.name}));
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
