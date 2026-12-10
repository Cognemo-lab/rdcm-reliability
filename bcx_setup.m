function bcx_setup(root)
%% bcx_setup
%{
Phase 1 setup script — run this ONCE locally before cluster submission.

Steps:
  0. bcx_path_guard (FieldTrip compat folders); set_params.m from root. If
     set_params.m's own params.dirs.root differs from root and it builds
     params.dirs.output or .logs under that other root, setup stops
     (bcx_setup:rootMismatch) rather than read under one root and write
     under the other
  1. Convert input data (format-specific converter)
  2. Diagnose and trim ROIs/subjects (bcx_diagnose_input); when the
     converter returns data.converter_record (bcx_convert_xcpd), write it
     with the final counts as converter_record.json next to the input .mat
  3. Define ROI subsets interactively (bcx_define_roisets); labels whose
     export file names collide are refused (bcx_check_roiset_labels,
     bcx_setup:roiSetFileCollision), as bcx_pipeline refuses them
  4. Build job grid (bcx_build_grid)

After completion, transfer the output folder to the cluster and submit
bcx_run.m.

Usage:
  bcx_setup('/path/to/project')   — recommended: explicit root
  bcx_setup()                     — fallback: uses current directory as root

Prerequisites:
  - set_params.m exists in root (copy from set_params_TEMPLATE.m)
  - The function named in params.convert_input_fn is on the MATLAB path
  - TAPAS rDCM is on the MATLAB path (SPM12 is not needed; bcx_path_guard
    handles its FieldTrip compat folders when it is on the path)
%}

%% ===================================================================
% STEP 0: Resolve root and load parameters
%% ===================================================================

% SPM12's FieldTrip compat folders shadow isfile, startsWith, ...: let them
% remove themselves before setup calls those names (logged once the log
% exists), as bcx_run does.
path_notes = bcx_path_guard();

if nargin < 1 || isempty(root)
    root = pwd;
    root_source = 'fallback';
else
    root_source = 'explicit';
end

set_params_path = fullfile(root, 'set_params.m');
if ~isfile(set_params_path)
    error(['bcx_setup: set_params.m not found in:\n  %s\n' ...
           'Copy set_params_TEMPLATE.m there, fill it in, then re-run.\n' ...
           'Or call bcx_setup with the correct project root:\n' ...
           '  bcx_setup(''/path/to/project'')'], root);
end

addpath(root);
params = set_params();
check_root(params, root, set_params_path);
params.dirs.root = root;

if ~isfolder(params.dirs.output), mkdir(params.dirs.output); end
if ~isfolder(params.dirs.logs),   mkdir(params.dirs.logs);   end

% Set up a bootstrap log before bcx_log is available
if ~isfield(params, 'verbose'),  params.verbose  = 2;      end
if ~isfield(params, 'log_mode'), params.log_mode = 'both'; end
if ~isfield(params, 'log') || ~isfield(params.log, 'log_file')
    params.log.log_file = fullfile(params.dirs.logs, ...
        sprintf('setup_%s.log', datestr(now, 'yyyymmdd_HHMMSS'))); %#ok<TNOW1,DATST>
    params.log.run_id = 'setup';
end

fprintf('\n=== brainconnx-estimate (rDCM) setup ===\n');
if strcmp(root_source, 'fallback')
    msg = sprintf(['WARNING: no root directory was provided to bcx_setup.\n' ...
                   'Falling back to current directory as project root:\n' ...
                   '  %s\n' ...
                   'To suppress this warning, call: bcx_setup(''%s'')\n'], root, root);
    say_once(params, msg);
else
    bcx_log(params, 1, 'Project root: %s\n', root);
end

say_once(params, sprintf('Output directory: %s\n\n', params.dirs.output));
for k = 1:numel(path_notes)
    bcx_log(params, 1, '%s\n', path_notes{k});
end


%% ===================================================================
% STEP 1: Input conversion
%% ===================================================================

fprintf('--- Step 1: Input conversion (%s) ---\n', params.convert_input_fn);

if ~exist(params.convert_input_fn, 'file') && ...
   isempty(which(params.convert_input_fn))
    error(['bcx_setup: convert_input_fn "%s" not found on the MATLAB path.\n' ...
           'Check params.convert_input_fn in set_params.m.'], params.convert_input_fn);
end

% STEP 1a: Convert input
data = feval(params.convert_input_fn, params);
if isfield(data, 'survey')
    error('bcx_setup:survey', ['bcx_setup: params.input.survey is true, so the converter ' ...
        'returned counts, not data. Run the survey by calling %s(params) directly; set ' ...
        'params.input.survey = false to convert.'], params.convert_input_fn);
end

% Promote resolved input-specific params back into params for later use
if isfield(data, 'params_used')
    if isfield(data.params_used, 'sub_id_pattern')
        params.sub_id_pattern = data.params_used.sub_id_pattern;
    end
    if isfield(data.params_used, 'cond_pattern')
        params.cond_pattern = data.params_used.cond_pattern;
    end
end

% STEP 1b: Diagnose and trim
n_runs_in  = numel(data.Yall);
n_rois_in  = numel(data.all_roi_names);
data = bcx_diagnose_input(data, params);

% STEP 1c: The converter's provenance record (when it sets one), with the
% final counts, next to the input .mat
if isfield(data, 'converter_record') && ~isempty(data.converter_record)
    write_converter_record(data, params, n_runs_in, n_rois_in);
end

%% ===================================================================
% STEP 2: Define ROI subsets (interactive)
%% ===================================================================

fprintf('--- Step 2: Define ROI subsets ---\n');
roi_subsets = bcx_define_roisets(params, data.all_roi_names, data.ROIs.ROIs_all.name);
% Labels whose export file names collide: refused here, before the transfer
% to the cluster, by the same check bcx_pipeline runs at run start.
bcx_check_roiset_labels(roi_subsets, 'bcx_setup');

%% ===================================================================
% STEP 3: Build job grid
%% ===================================================================

fprintf('--- Step 3: Build job grid ---\n');
grid = bcx_build_grid(params, data, roi_subsets);

%% ===================================================================
% STEP 4: Save frozen params
%% ===================================================================

% Store data shape metadata for downstream reporting. Runs may differ in
% length (XCP-D, min_volumes, CONN conditions): N_timepoints stays the first
% subject's (as before); the QC report uses the minimum.
T_all = cellfun(@(Y) size(Y.y, 1), data.Yall);
params.data_meta.N_timepoints        = T_all(1);
params.data_meta.N_timepoints_min    = min(T_all);
params.data_meta.N_timepoints_median = median(T_all);
params.data_meta.N_timepoints_max    = max(T_all);
params.data_meta.N_subs       = numel(data.Yall);
if min(T_all) < max(T_all)
    bcx_log(params, 1, 'Volumes per subject: min %d, median %g, max %d\n', ...
        min(T_all), median(T_all), max(T_all));
end
if ~isfield(params.filenames, 'roi_list') || isempty(params.filenames.roi_list)
    % No ROI list file: the converter's names stand in for it (bcx_visual_qc
    % aligns network labels to them)
    params.data_meta.roi_names_all = data.ROIs.ROIs_all.name;
end

params_path = fullfile(params.dirs.output, params.filenames.params_mat);
save(params_path, 'params');
bcx_log(params, 1, 'Params saved to: %s\n', params_path);
fprintf('Params saved to: %s\n', params_path);

%% ===================================================================
% DONE
%% ===================================================================

fprintf('\n=== Setup complete ===\n');
fprintf('  Project root : %s\n', root);
fprintf('  Input data   : %s\n', params.filenames.data_mat);
fprintf('  ROI subsets  : %s\n', params.filenames.roi_subsets);
fprintf('  Grid         : %s\n', params.filenames.grid_mat);
fprintf('  Params       : %s\n', params.filenames.params_mat);
fprintf('  Total jobs   : %d\n', grid.N_jobs);
fprintf('  run_id       : %s\n', grid.run_id);
fprintf('\nTransfer output directory to cluster, then submit bcx_run.\n\n');

end

function check_root(params, root, src)
% bcx_setup(root) with a root other than set_params.m's own params.dirs.root:
% inputs are then read under the given root, but an output or log folder
% that set_params.m built from its own root would still point there. Refuse
% such a folder (one under the old root and not under the new one). Output
% folders given elsewhere (absolute, outside both roots) are left as they
% are.
if ~isfield(params, 'dirs') || ~isfield(params.dirs, 'root') || isempty(params.dirs.root)
    return
end
old_root = canonical(params.dirs.root);
new_root = canonical(root);
if strcmp(old_root, new_root), return; end
for f = {'output', 'logs'}
    if ~isfield(params.dirs, f{1}) || isempty(params.dirs.(f{1})), continue; end
    d = canonical(params.dirs.(f{1}));
    if is_under(d, old_root) && ~is_under(d, new_root)
        error('bcx_setup:rootMismatch', ['bcx_setup: bcx_setup was called with the root\n  %s\n' ...
            'but %s sets params.dirs.root to\n  %s\nand params.dirs.%s under it:\n  %s\n' ...
            'Inputs would be read under the first root and outputs written under the second. ' ...
            'Build params.dirs.output and params.dirs.logs from params.dirs.root in set_params.m ' ...
            'and set params.dirs.root to this root (or call bcx_setup with set_params.m''s root).'], ...
            new_root, src, old_root, f{1}, d);
    end
end
end

function p = canonical(p)
% An absolute path without a trailing separator; symbolic links resolved
% where the path exists (e.g. /var -> /private/var on macOS).
p = char(p);
if ~startsWith(p, {'/', '\\'}) && isempty(regexp(p, '^[A-Za-z]:[\\/]', 'once'))
    p = fullfile(pwd, p);                % Java resolves against its own folder
end
try
    p = char(java.io.File(p).getCanonicalPath());
catch
end
p = regexprep(p, '[\\/]+$', '');
end

function tf = is_under(d, root)
tf = strcmp(d, root) || startsWith(d, [root filesep]) || startsWith(d, [root '/']);
end

function write_converter_record(data, params, n_runs_in, n_rois_in)
% converter_record.json: counts and settings only (no ids, no paths), so
% it can be shared.
rec = data.converter_record;
strategy = 'exclude_ROI';                            % bcx_diagnose_input's default
if isfield(params, 'diagnose_ROIs') && ~isempty(params.diagnose_ROIs)
    strategy = params.diagnose_ROIs;
end
rec.final = struct('n_runs', numel(data.Yall), 'n_parcels', numel(data.all_roi_names), ...
    'diagnose_ROIs', strategy, ...
    'runs_dropped_by_diagnose', n_runs_in - numel(data.Yall), ...
    'parcels_dropped_by_diagnose', n_rois_in - numel(data.all_roi_names));
out_dir = fileparts(fullfile(params.dirs.output, params.filenames.data_mat));
out = fullfile(out_dir, 'converter_record.json');
try
    txt = jsonencode(rec, 'PrettyPrint', true);
catch
    txt = jsonencode(rec);                           % before R2021a
end
fid = fopen(out, 'w');
if fid < 0
    error('bcx_setup:cannotWrite', 'bcx_setup: cannot write the converter record:\n  %s', out);
end
fprintf(fid, '%s\n', txt);
fclose(fid);
bcx_log(params, 1, 'Converter record saved to: %s\n', out);
end

function say_once(params, msg)
% Print msg once: bcx_log already echoes it to the console in 'console' /
% 'both' mode (at verbose >= 1); print it here only when it does not.
bcx_log(params, 1, '%s', msg);
if ~any(strcmpi(params.log_mode, {'console', 'both'})) || params.verbose < 1
    fprintf('%s', msg);
end
end