function results = bcx_run(output_dir)
%% bcx_run
%{
Phase 2 pipeline runner — submit to the cluster or run locally after
bcx_setup has completed successfully.

This script is intentionally non-interactive. It:
  1. Loads frozen params from bcx_params.mat (or, in a workspace set up
     before the rename, rdcm_params.mat)
  2. Applies cluster overrides from set_params_pipeline.m (if present):
     logging, reporting and plotting settings only. It stops with an error
     if the override changes params.dirs.* (bcx_run sets the output and log
     folders from the folder it was called with), an estimation setting
     frozen at setup (params.rdcm.*, params.splithalf.min_timepoints; every
     cell already fitted was made with them), or any field outside its
     allowlist: params.verbose, params.log_mode, params.log.*,
     params.report.*, params.filenames.network_labels
     (bcx_run:overrideNotAllowed, naming the field)
  3. Loads pre-built input data, roi_subsets, and job grid
  4. Runs bcx_pipeline (rDCM estimation, split-half reliability, QC)
  5. Exports EC matrices and writes QC report, then prints either where the
     outputs are or which steps failed

Usage:
  bcx_run('/path/to/bcx-output')   — recommended: explicit path
  bcx_run()                        — fallback: uses current directory

On cluster (SLURM example):
  matlab -nodisplay -nosplash \
    -r "bcx_run('/scratch/youruser/bcx-output'); exit"

On wall-time expiry: resubmit unchanged — checkpoint file ensures
completed jobs are skipped automatically.
%}

%% ===================================================================
% STEP 0: Resolve output_dir and load frozen params
%% ===================================================================

% SPM12's FieldTrip compat folders shadow flip, isfile, ...: let them remove
% themselves before anything calls those names (logged once the log exists).
path_notes = bcx_path_guard();

if nargin < 1 || isempty(output_dir)
    output_dir = pwd;
    dir_source = 'fallback';
else
    dir_source = 'explicit';
end

% bcx_params.mat since the rename; rdcm_params.mat is what bcx_setup wrote
% before it, so an existing workspace still resumes (its other file names
% are frozen in params.filenames).
params_path = fullfile(output_dir, 'bcx_params.mat');
params_fallback = false;
if ~isfile(params_path) && isfile(fullfile(output_dir, 'rdcm_params.mat'))
    params_path = fullfile(output_dir, 'rdcm_params.mat');
    params_fallback = true;
end
if ~isfile(params_path)
    error(['bcx_run: bcx_params.mat (or rdcm_params.mat) not found in:\n  %s\n' ...
           'Run bcx_setup first and transfer the output folder here.\n' ...
           'Or call with the correct output path:\n' ...
           '  bcx_run(''/path/to/bcx-output'')'], output_dir);
end

loaded = load(params_path, 'params');
params = loaded.params;
params.dirs.output = output_dir;
params.dirs.logs   = fullfile(output_dir, 'logs');
if ~isfolder(params.dirs.logs), mkdir(params.dirs.logs); end

% Bootstrap log for early messages. Always a fresh file under this output
% folder's logs/: the frozen params carry the setup log's absolute path from
% the setup machine, which need not exist here (e.g. on a cluster).
% bcx_pipeline switches to its own pipeline_<run_id>.log once it starts.
setup_log_file = '';
if isfield(params, 'log') && isfield(params.log, 'log_file')
    setup_log_file = params.log.log_file;
end
params.log.log_file = fullfile(params.dirs.logs, ...
    sprintf('run_pipeline_%s.log', datestr(now, 'yyyymmdd_HHMMSS'))); %#ok<TNOW1,DATST>
params.log.run_id = 'pipeline';

fprintf('\n=== bcx_run ===\n');
if ~isempty(setup_log_file)
    bcx_log(params, 1, 'Setup log (written by bcx_setup, for reference): %s\n', setup_log_file);
end

% Log the directory source
if strcmp(dir_source, 'fallback')
    msg = sprintf(['WARNING: no output directory was provided to bcx_run.\n' ...
                   'Falling back to current directory as output path:\n' ...
                   '  %s\n' ...
                   'To suppress this warning, call: ' ...
                   'bcx_run(''%s'')\n'], output_dir, output_dir);
    say_once(params, msg);
else
    say_once(params, sprintf('Output directory: %s\n', output_dir));
end
if params_fallback
    say_once(params, sprintf(['bcx_params.mat not found; loaded rdcm_params.mat ' ...
        '(workspace set up before the rename).\n']));
end
for k = 1:numel(path_notes)
    bcx_log(params, 1, '%s\n', path_notes{k});
end

%% Apply cluster overrides if set_params_pipeline.m is present in output_dir

set_params_pipeline_path = fullfile(output_dir, 'set_params_pipeline.m');
if isfile(set_params_pipeline_path)
    addpath(output_dir);
    params_frozen = params;
    params = set_params_pipeline(params);
    check_override(params_frozen, params, set_params_pipeline_path);
    say_once(params, sprintf('Cluster overrides applied from:\n  %s\n', set_params_pipeline_path));
else
    bcx_log(params, 1, 'No set_params_pipeline.m found — using frozen params as-is.\n');
end

%% ===================================================================
% STEP 1: Load pre-built setup files
%% ===================================================================

required = { ...
    params.filenames.data_mat,    'Input data (run bcx_setup first)'; ...
    params.filenames.roi_subsets, 'ROI subsets (run bcx_setup first)'; ...
    params.filenames.grid_mat,    'Job grid (run bcx_setup first)'};

for f = 1:size(required, 1)
    fpath = fullfile(output_dir, required{f,1});
    if ~isfile(fpath)
        error('bcx_run: missing file — %s\n  Expected at: %s', ...
            required{f,2}, fpath);
    end
end

loaded_data = load(fullfile(output_dir, params.filenames.data_mat),    'data');
loaded_rs   = load(fullfile(output_dir, params.filenames.roi_subsets), 'roi_subsets');
loaded_grid = load(fullfile(output_dir, params.filenames.grid_mat),    'grid');

data        = loaded_data.data;
roi_subsets = loaded_rs.roi_subsets;
grid        = loaded_grid.grid;

bcx_log(params, 1, 'Setup files loaded.\n');
fprintf('  Subjects   : %d\n',   numel(data.Yall));
fprintf('  ROI sets   : %d\n',   numel(roi_subsets));
fprintf('  Total jobs : %d  (run_id: %s)\n\n', grid.N_jobs, grid.run_id);

%% ===================================================================
% STEP 2: Run pipeline
%% ===================================================================

[results, run_status] = bcx_pipeline(params, data, roi_subsets, grid);

fprintf('\n=== bcx_run complete ===\n');
if isempty(run_status.failed_steps)
    fprintf('Outputs written to: %s\n\n', fullfile(params.dirs.output, 'export'));
else
    fprintf('bcx_run finished with %d failed step(s):\n', numel(run_status.failed_steps));
    fprintf('  - %s\n', run_status.failed_steps{:});
    fprintf('Outputs (check what the failures above left out) in: %s\n', ...
        fullfile(params.dirs.output, 'export'));
    fprintf('Details in the log: %s\n\n', run_status.log_file);
end

end

function check_override(before, after, src)
% set_params_pipeline.m may change logging, reporting and plotting settings
% only. Stop on anything that would split the workspace or mix cells fitted
% under different settings.
%
% params.dirs.*: bcx_run has already pointed params.dirs.output / .logs at the
% folder it was called with; an override pointing elsewhere would split inputs
% and outputs across two folders. Rejected, never silently re-asserted.
%
% Estimation settings: every cells/<token>.mat was made under setup's values
% (the run_id holds only est_method of them, bcx_build_grid), so a changed
% value would mix fits on a resume and write a fresh run under a run_id that
% names the old settings. Rejected on
% every run, fresh or resumed. The cells read params.rdcm.* (est_method; dt is
% the TR the data were checked against) and params.splithalf.min_timepoints.
dirs_b = getf(before, 'dirs', struct());
dirs_a = getf(after,  'dirs', struct());
fn = union(fieldnames(dirs_b), fieldnames(dirs_a));
for k = 1:numel(fn)
    if ~isequal(getf(dirs_b, fn{k}), getf(dirs_a, fn{k}))
        error('bcx_run:dirsOverride', ...
            ['bcx_run: %s changes params.dirs.%s.\n' ...
             'bcx_run sets the output and log folders from the folder it is ' ...
             'called with:\n  bcx_run(''/path/to/bcx-output'')\n' ...
             'Remove every params.dirs line from set_params_pipeline.m.'], ...
            src, fn{k});
    end
end

% {struct, field, value when absent}: est_method and min_timepoints default
% downstream (1, 50), so absent and the default are the same setting.
rd_b = getf(before, 'rdcm', struct());
rd_a = getf(after,  'rdcm', struct());
names = union(fieldnames(rd_b), fieldnames(rd_a));
checks = cell(numel(names), 3);
for k = 1:numel(names)
    checks(k, :) = {'rdcm', names{k}, []};
    if strcmp(names{k}, 'est_method'), checks{k, 3} = 1; end
end
checks(end+1, :) = {'splithalf', 'min_timepoints', 50};
for k = 1:size(checks, 1)
    v_b = getf(getf(before, checks{k,1}), checks{k,2}, checks{k,3});
    v_a = getf(getf(after,  checks{k,1}), checks{k,2}, checks{k,3});
    if ~isequaln(v_b, v_a)
        error('bcx_run:estimationOverride', ...
            ['bcx_run: %s changes params.%s.%s (setup: %s, override: %s).\n' ...
             'Estimation settings are frozen at setup: every cell already fitted ' ...
             'was made with them, so changing them here would mix ' ...
             'fits made under different settings.\nRemove the line, or change ' ...
             'the setting in set_params.m and run bcx_setup again.'], ...
            src, checks{k,1}, checks{k,2}, show(v_b), show(v_a));
    end
end

% Everything else: an ALLOWLIST. The override may change only
%   params.verbose, params.log_mode, params.log.*   logging
%   params.report.*                                 reports and figures
%   params.filenames.network_labels                 figures only (bcx_visual_qc)
% Any other field it adds, removes or changes is refused by name: params.qc.*
% would change the QC values and the manifest's params_used, and
% params.sub_id_pattern / params.input.ses_in_id the export's subject_id
% (bcx_subject_id re-applies them), with nothing in the log to say so.
allowed = {'verbose', 'log_mode', 'log', 'report'};
fb = fieldnames(before); fa = fieldnames(after);
top = union(fb, fa, 'stable');
for k = 1:numel(top)
    f = top{k};
    if any(strcmp(f, [allowed, {'dirs', 'rdcm'}])), continue; end   % dirs, rdcm: above
    v_b = getf(before, f, []);
    v_a = getf(after, f, []);
    if strcmp(f, 'filenames')
        v_b = rm_field(v_b, 'network_labels');
        v_a = rm_field(v_a, 'network_labels');
    end
    if ~isfield(before, f) || ~isfield(after, f) || ~isequaln(v_b, v_a)
        where = first_difference(v_b, v_a, ['params.' f], isfield(before, f), isfield(after, f));
        error('bcx_run:overrideNotAllowed', ...
            ['bcx_run: %s changes %s.\n' ...
             'set_params_pipeline.m may change only logging (params.verbose, ' ...
             'params.log_mode, params.log.*), reports and figures (params.report.*) and ' ...
             'params.filenames.network_labels. Other settings are frozen at setup (QC ' ...
             'thresholds and subject-id settings change the results). Remove the line, ' ...
             'or change the setting in set_params.m and run bcx_setup again.'], src, where);
    end
end
end

function s = rm_field(s, f)
if isstruct(s) && isfield(s, f), s = rmfield(s, f); end
end

function where = first_difference(a, b, name, in_a, in_b)
% The dotted name of the first field that differs between a and b.
if ~in_a || ~in_b
    % name the first leaf added (or removed), e.g. params.qc.icc_c_fail
    v = b; tag = ' (added)';
    if ~in_b, v = a; tag = ' (removed)'; end
    while isstruct(v) && isscalar(v) && ~isempty(fieldnames(v))
        fn = fieldnames(v);
        name = [name '.' fn{1}]; %#ok<AGROW> a few levels at most
        v = v.(fn{1});
    end
    where = [name tag];
    return
end
where = name;
if isstruct(a) && isstruct(b) && isscalar(a) && isscalar(b)
    fn = union(fieldnames(a), fieldnames(b), 'stable');
    for k = 1:numel(fn)
        ia = isfield(a, fn{k}); ib = isfield(b, fn{k});
        if ~ia || ~ib || ~isequaln(a.(fn{k}), b.(fn{k}))
            where = first_difference(getf(a, fn{k}), getf(b, fn{k}), ...
                [name '.' fn{k}], ia, ib);
            return
        end
    end
end
end

function v = getf(s, f, dflt)
% Field f of struct s, or dflt ([] unless given) when s is not a struct or
% has no such field.
if nargin < 3, dflt = []; end
if isstruct(s) && isfield(s, f), v = s.(f); else, v = dflt; end
end

function t = show(v)
if isempty(v)
    t = '(not set)';
else
    try
        t = mat2str(v);
    catch
        t = sprintf('<%s>', class(v));
    end
end
end

function say_once(params, msg)
% Print msg once: bcx_log already echoes it to the console in 'console' /
% 'both' mode (at verbose >= 1); print it here only when it does not.
log_mode = 'both';
verbose  = 2;
if isfield(params, 'log_mode'), log_mode = params.log_mode; end
if isfield(params, 'verbose'),  verbose  = params.verbose;  end
bcx_log(params, 1, '%s', msg);
if ~any(strcmpi(log_mode, {'console', 'both'})) || verbose < 1
    fprintf('%s', msg);
end
end
