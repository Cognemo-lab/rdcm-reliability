function ok = bcx_smoke(with_plots)
%% bcx_smoke — synthetic end-to-end smoke run of brainconnx-estimate (bcx-1)
%{
Builds a tiny synthetic workspace under tempname (4 subjects x 6 ROIs x 200
volumes from bcx_smoke_convert, one planted coupling), runs bcx_setup
non-interactively (params.roi_subsets_preset) and bcx_run, then resumes the
same workspace once more with its params file renamed to rdcm_params.mat
(the pre-rename fallback; every cell must come from the checkpoint).

Prints shape-only lines (counts, file names, the manifest's code-version
lines) and "SMOKE OK" or "SMOKE FAILED: ...", and copies that printout to
the clipboard. Reads no data; writes only under tempname, which it deletes
unless the run failed.

Needs TAPAS (rDCM) on the MATLAB path. The pipeline code is added from the
checkout this file sits in.

Usage:
  ok = bcx_smoke();       % figures skipped (params.report.skip_plots)
  ok = bcx_smoke(true);   % also writes the QC figures and visual-QC PDFs
%}

if nargin < 1 || isempty(with_plots), with_plots = false; end

here      = fileparts(mfilename('fullpath'));
code_root = fileparts(fileparts(here));
addpath(code_root);
addpath(here);

lines = {};
fails = {};
root  = '';

say('bcx_smoke: brainconnx-estimate synthetic smoke run');
say('code folder is this checkout: %s', yesno(strcmp(fileparts(which('bcx_pipeline')), code_root)));
has_tapas = exist('tapas_rdcm_estimate', 'file') == 2;
say('TAPAS on path: %s', yesno(has_tapas));
if ~has_tapas
    fails{end+1} = 'TAPAS (tapas_rdcm_estimate) is not on the MATLAB path';
    finish();
    return
end

%% --- Synthetic workspace ---------------------------------------------

root = tempname;
mkdir(root);
roi_names = arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false);
fid = fopen(fullfile(root, 'rois.csv'), 'w');
fprintf(fid, '%s\n', roi_names{:});
fclose(fid);

fid = fopen(fullfile(root, 'set_params.m'), 'w');
fprintf(fid, '%s\n', ...
    'function params = set_params()', ...
    '% written by bcx_smoke', ...
    sprintf('params.dirs.root = ''%s'';', root), ...
    'params.filenames.roi_list = ''rois.csv'';', ...
    'params.filenames.network_labels = '''';', ...
    'params.convert_input_fn = ''bcx_smoke_convert'';', ...
    'params.dirs.output = fullfile(params.dirs.root, ''bcx-output'');', ...
    'params.dirs.logs = fullfile(params.dirs.output, ''logs'');', ...
    'params.filenames.data_mat    = ''bcx_input.mat'';', ...
    'params.filenames.roi_subsets = ''roi_subsets.mat'';', ...
    'params.filenames.grid_mat    = ''bcx_grid.mat'';', ...
    'params.filenames.params_mat  = ''bcx_params.mat'';', ...
    'params.roi_subsets_preset = struct(''label'', {''whole_brain''}, ''roi_names'', {''all''});', ...
    'params.rdcm.dt = 2;', ...
    'params.rdcm.est_method = 1;', ...
    'params.include_subs = {};', ...
    'params.diagnose_ROIs = ''exclude_ROI'';', ...
    'params.sub_id_pattern = ''sub-[0-9]+'';', ...
    sprintf('params.report.skip_plots = %s;', mat2str(~with_plots)), ...
    'params.report.subject_roster = true;', ...
    'params.report.deep_dive_ids = {};', ...
    'params.verbose = 1;', ...
    'params.log_mode = ''file'';', ...
    'end');
fclose(fid);
out_dir = fullfile(root, 'bcx-output');

%% --- Setup + run -----------------------------------------------------

try
    evalc('bcx_setup(root)');
    rmpath(root);
    grid_l = load(fullfile(out_dir, 'bcx_grid.mat'), 'grid');
    grid   = grid_l.grid;
    say('setup: %d subjects | %d ROI set(s) | %d jobs | bcx_params.mat written: %s', ...
        grid.N_subs, grid.N_roisets, grid.N_jobs, yesno(isfile(fullfile(out_dir, 'bcx_params.mat'))));
    say('setup log setup_<ts>.log written: %s', ...
        yesno(~isempty(dir(fullfile(out_dir, 'logs', 'setup_*.log')))));

    [~, results] = evalc('bcx_run(out_dir)');
    N_est = sum(~cellfun(@isempty, results.grid(:)));
    say('subjects estimated: %d of %d', N_est, grid.N_subs);
    if N_est ~= grid.N_subs, fails{end+1} = 'not every subject was estimated'; end
catch ME
    rmpath_quiet(root);
    fails{end+1} = sprintf('%s: %s', ME.identifier, ME.message);
    finish();
    return
end

%% --- Exports, manifest, logs -----------------------------------------

run_id = grid.run_id;
lbl    = 'whole_brain';
exp_dir = fullfile(out_dir, 'export');
d = dir(exp_dir);
names = sort({d(~[d.isdir]).name});
say('export files (%d): %s', numel(names), strjoin(names, ', '));
if with_plots
    f = dir(fullfile(exp_dir, 'qc_figures', '*.*'));
    f = f(~[f.isdir]);
    n_png = sum(endsWith({f.name}, '.png'));
    n_pdf = sum(endsWith({f.name}, '.pdf'));
    say('qc_figures: %d PNG, %d PDF', n_png, n_pdf);
    if n_png == 0 || n_pdf == 0, fails{end+1} = 'figures requested but not written'; end
end
expected = {sprintf('ec_%s.parquet', lbl), sprintf('fc_%s.parquet', lbl), ...
    sprintf('fc1_%s.parquet', lbl), sprintf('fc2_%s.parquet', lbl), ...
    sprintf('a1_%s.parquet', lbl), sprintf('a2_%s.parquet', lbl), ...
    sprintf('ec_%s_labels.csv', lbl), sprintf('qc_metrics_%s.csv', lbl), ...
    sprintf('%s_meta.json', lbl), sprintf('qc_report_%s.txt', run_id), ...
    sprintf('manifest_%s.txt', run_id)};
missing = setdiff(expected, names);
if ~isempty(missing)
    fails{end+1} = ['missing export files: ' strjoin(missing, ', ')];
end

man = fullfile(exp_dir, sprintf('manifest_%s.txt', run_id));
if isfile(man)
    mtxt = strsplit(fileread(man), newline);
    say('manifest header: %s', strtrim(mtxt{2}));
    code_lines = mtxt(startsWith(mtxt, 'Code '));
    for k = 1:numel(code_lines), say('manifest %s', strtrim(code_lines{k})); end
    if isempty(code_lines), fails{end+1} = 'manifest has no Code commit line'; end
end

ck = fullfile(out_dir, 'logs', sprintf('checkpoint_%s.log', run_id));
ck_lines = strsplit(strtrim(fileread(ck)), newline);
say('checkpoint: header "%s" | %d token line(s)', strtok(ck_lines{1}, '|'), numel(ck_lines) - 1);

plog = fileread(fullfile(out_dir, 'logs', sprintf('pipeline_%s.log', run_id)));
n_err  = numel(regexp(plog, 'ERROR', 'match'));
n_warn = numel(regexp(plog, 'WARNING', 'match'));
say('pipeline log: %d ERROR, %d WARNING line(s)', n_err, n_warn);
plines = strsplit(plog, newline);
plines = plines(contains(plines, {'ERROR', 'WARNING'}));
for k = 1:numel(plines), say('  %s', strtrim(regexprep(plines{k}, '^\[[^\]]*\]\s*', ''))); end
if n_err > 0, fails{end+1} = 'pipeline log has ERROR lines'; end

%% --- Resume through the rdcm_params.mat fallback ---------------------

try
    movefile(fullfile(out_dir, 'bcx_params.mat'), fullfile(out_dir, 'rdcm_params.mat'));
    [~, results2] = evalc('bcx_run(out_dir)');
    logs_txt = '';
    lf = dir(fullfile(out_dir, 'logs', '*.log'));
    for k = 1:numel(lf), logs_txt = [logs_txt fileread(fullfile(lf(k).folder, lf(k).name))]; end %#ok<AGROW>
    fb_logged = contains(logs_txt, 'loaded rdcm_params.mat');
    tok = regexp(fileread(fullfile(out_dir, 'logs', sprintf('pipeline_%s.log', run_id))), ...
        'RESUME: checkpoint loaded \((\d+) completed', 'tokens');
    N_resumed = 0;
    if ~isempty(tok), N_resumed = str2double(tok{end}{1}); end
    N_est2 = sum(~cellfun(@isempty, results2.grid(:)));
    say('fallback resume from rdcm_params.mat: fallback logged %s | %d cells from the checkpoint | subjects %d of %d', ...
        yesno(fb_logged), N_resumed, N_est2, grid.N_subs);
    if ~fb_logged, fails{end+1} = 'rdcm_params.mat fallback not logged'; end
    if N_resumed ~= grid.N_jobs, fails{end+1} = 'resume did not take every cell from the checkpoint'; end
    if N_est2 ~= grid.N_subs, fails{end+1} = 'resume lost subjects'; end
catch ME
    fails{end+1} = sprintf('fallback resume: %s: %s', ME.identifier, ME.message);
end

finish();

%% ===================================================================
    function say(fmt, varargin)
        s = sprintf(fmt, varargin{:});
        fprintf('%s\n', s);
        lines{end+1} = s;
    end

    function finish()
        if isempty(fails)
            say('SMOKE OK');
            ok = true;
            if ~isempty(root) && isfolder(root), rmdir(root, 's'); end
        else
            say('SMOKE FAILED: %s', strjoin(fails, ' | '));
            ok = false;
            if ~isempty(root), say('workspace kept for inspection (tempname folder)'); end
        end
        txt = strjoin(lines, newline);
        try
            clipboard('copy', regexprep(txt, '</?(a|strong)(\s[^>]*)?>', ''));
            fprintf('(printout copied to the clipboard)\n');
        catch
            fprintf('(clipboard not available)\n');
        end
    end
end

function s = yesno(tf)
if tf, s = 'yes'; else, s = 'no'; end
end

function rmpath_quiet(p)
if contains(path, p), rmpath(p); end
end
