function tests = test_bcx_run_guards
%% test_bcx_run_guards — run-robustness guards of bcx_run / bcx_pipeline (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Covers:
  - bcx_run refuses a set_params_pipeline.m that changes params.dirs.* or
    an estimation setting frozen at setup (params.rdcm.*,
    params.splithalf.min_timepoints), naming the setting, on a fresh run
    (nothing is fitted) and on a resume; with the override removed the
    resume takes every cell from the checkpoint
  - a fresh run logs FRESH RUN and no RESUME banner; a resume logs one;
    a failed step is listed at the end of the log and by bcx_run
  - a cell marked complete whose cells/<token>.mat is missing is logged
    and estimated again
  - a fresh checkpoint init keeps an older pipeline log (renamed, never
    overwritten)
  - bcx_rdcm_qc_group warns once per partition when the mismatched-pair null
    pool is under 11, and not at 11
Synthetic data only (bcx_smoke_convert, or matrices made here). The tests
that run the pipeline need TAPAS on the path and are skipped without it.
%}
% SPM's bundled FieldTrip compat folders shadow MATLAB's flip on some paths,
% which silently drops the first test file from runtests; one call lets
% FieldTrip remove its folder from the path (its own cleanup).
if ~startsWith(which('flip'), matlabroot)
    try
        flip({});
    catch
    end
end
tests = functiontests(localfunctions);
end

function setupOnce(tc)
here = fileparts(mfilename('fullpath'));
tc.applyFixture(matlab.unittest.fixtures.PathFixture(fileparts(fileparts(here))));
tc.applyFixture(matlab.unittest.fixtures.PathFixture(here));
tc.TestData.has_tapas = exist('tapas_rdcm_estimate', 'file') == 2;
end

function setup(tc)
tc.TestData.root = tempname;
mkdir(tc.TestData.root);
tc.TestData.old_path = path;           % bcx_setup / bcx_run add folders
end

function teardown(tc)
path(tc.TestData.old_path);
clear('set_params', 'set_params_pipeline');
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

%% --- R2: dirs override --------------------------------------------------

function test_dirs_override_rejected(tc)
out_dir = make_setup(tc.TestData.root);
write_override(out_dir, {'params.dirs.output = ''/path/on/cluster/bcx-output'';'});
ME = run_error(out_dir);
tc.verifyEqual(ME.identifier, 'bcx_run:dirsOverride');
tc.verifyTrue(contains(ME.message, 'params.dirs.output'));
write_override(out_dir, {'params.dirs.logs = fullfile(tempdir, ''elsewhere'');'});
ME = run_error(out_dir);
tc.verifyEqual(ME.identifier, 'bcx_run:dirsOverride');
tc.verifyTrue(contains(ME.message, 'params.dirs.logs'));
end

%% --- R1: estimation settings frozen at setup -----------------------------

function test_estimation_override_rejected(tc)
out_dir = make_setup(tc.TestData.root);
write_override(out_dir, {'params.rdcm.est_method = 2;'});
ME = run_error(out_dir);
tc.verifyEqual(ME.identifier, 'bcx_run:estimationOverride');
tc.verifyTrue(contains(ME.message, 'params.rdcm.est_method'));
tc.verifyTrue(contains(ME.message, 'setup: 1, override: 2'));
write_override(out_dir, {'params.splithalf.min_timepoints = 40;'});
ME = run_error(out_dir);
tc.verifyEqual(ME.identifier, 'bcx_run:estimationOverride');
tc.verifyTrue(contains(ME.message, 'params.splithalf.min_timepoints'));
write_override(out_dir, {'params.rdcm.dt = 1;'});
ME = run_error(out_dir);
tc.verifyTrue(contains(ME.message, 'params.rdcm.dt'));
end

function test_estimation_override_fresh_then_resume(tc)
% Refused on every run: a fresh run with the override fits nothing (so no
% cell can carry setup's run_id under another setting); with the override
% removed the run goes ahead; the override back is refused on the resume;
% removed again, the resume takes every cell from the checkpoint.
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
out_dir = make_setup(tc.TestData.root);
run_id = grid_run_id(out_dir);
ck = fullfile(out_dir, 'logs', sprintf('checkpoint_%s.log', run_id));

write_override(out_dir, {'params.rdcm.est_method = 2;'});      % fresh run
ME = run_error(out_dir);
tc.verifyEqual(ME.identifier, 'bcx_run:estimationOverride');
tc.verifyTrue(contains(ME.message, 'setup: 1, override: 2'));
tc.verifyTrue(contains(ME.message, 'set_params.m'));
tc.verifyTrue(contains(ME.message, 'bcx_setup'));
tc.verifyFalse(isfile(ck));
tc.verifyEmpty(dir(fullfile(out_dir, 'cells', '*.mat')));

write_override(out_dir, {'params.log_mode = ''file'';'});      % removed
[~, results] = evalc('bcx_run(out_dir)');
tc.verifyEqual(sum(~cellfun(@isempty, results.grid(:))), 3);

write_override(out_dir, {'params.rdcm.est_method = 2;'});      % back, on a resume
ME = run_error(out_dir);
tc.verifyEqual(ME.identifier, 'bcx_run:estimationOverride');

write_override(out_dir, {'params.log_mode = ''file'';'});      % removed again
[~, results2] = evalc('bcx_run(out_dir)');
plog = fileread(pipeline_log(out_dir));
tc.verifyEqual(count(plog, 'RESUME: checkpoint loaded (3 completed indices)'), 1);
tc.verifyEqual(results2.grid, results.grid);
end

%% --- R3 / R9: banners and the run summary --------------------------------

function test_fresh_run_logs_no_resume_banner(tc)
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
out_dir = make_setup(tc.TestData.root);
% an allowed override: logging and plotting only
write_override(out_dir, {'params.log_mode = ''file'';', 'params.verbose = 1;', ...
    'params.report.skip_plots = true;'});
evalc('bcx_run(out_dir)');
plog = fileread(pipeline_log(out_dir));
tc.verifyEqual(count(plog, 'FRESH RUN'), 1);
tc.verifyFalse(contains(plog, 'RESUME'));
tc.verifyTrue(contains(plog, 'No step failed.'));
tc.verifyTrue(contains(plog, 'Pipeline complete. Run ID:'));

console = evalc('bcx_run(out_dir)');                   % resume, every cell done
plog = fileread(pipeline_log(out_dir));
tc.verifyEqual(count(plog, 'RESUME: checkpoint loaded (3 completed indices)'), 1);
tc.verifyFalse(contains(plog, 'RESUMED'));
tc.verifyTrue(contains(console, 'Outputs written to:'));
end

function test_failed_steps_are_summarised(tc)
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
out_dir = make_setup(tc.TestData.root);
write_lines(fullfile(out_dir, 'export'), {'a file where the export folder goes'});
console = evalc('bcx_run(out_dir)');
plog = fileread(pipeline_log(out_dir));
summary = extractAfter(plog, '--- Section 12: Run summary ---');
tc.verifyTrue(contains(summary, 'step(s) failed:'));
tc.verifyTrue(contains(summary, 'bcx_export_ec: '));
tc.verifyTrue(contains(summary, 'Pipeline complete with'));
tc.verifyFalse(contains(console, 'Outputs written to:'));
tc.verifyTrue(contains(console, 'failed step(s)'));
tc.verifyTrue(contains(console, '  - bcx_export_ec: '));
end

%% --- R4: cell marked complete, file missing ------------------------------

function test_missing_cell_file_is_estimated_again(tc)
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
out_dir = make_setup(tc.TestData.root);
evalc('bcx_run(out_dir)');
cell_file = fullfile(out_dir, 'cells', 'rs1_sub02.mat');
tc.assertTrue(isfile(cell_file));
before = load(cell_file, 'EC_out');
delete(cell_file);
[~, results] = evalc('bcx_run(out_dir)');
plog = fileread(pipeline_log(out_dir));
tc.verifyTrue(contains(plog, ['WARNING [rs1_sub02]: marked complete in the ' ...
    'checkpoint but cells/rs1_sub02.mat is missing; estimating it again.']));
tc.verifyTrue(isfile(cell_file));
tc.verifyFalse(isempty(results.grid{1, 2}));
after = load(cell_file, 'EC_out');
tc.verifyEqual(after.EC_out.A, before.EC_out.A, 'AbsTol', 1e-12);
% the token is not appended a second time
ck = fileread(fullfile(out_dir, 'logs', sprintf('checkpoint_%s.log', grid_run_id(out_dir))));
tc.verifyEqual(count(ck, 'rs1_sub02'), 1);
end

%% --- R11: a fresh init keeps the previous log ----------------------------

function test_fresh_init_keeps_previous_log(tc)
logs = fullfile(tc.TestData.root, 'logs');
mkdir(logs);
params.verbose  = 1;
params.log_mode = 'file';
params.log.run_id   = 'rTEST01';
params.log.ck_file  = fullfile(logs, 'checkpoint_rTEST01.log');
params.log.log_file = fullfile(logs, 'pipeline_rTEST01.log');
write_lines(params.log.log_file, {'the previous run''s log'});

for k = 1:2
    bcx_checkpoint(params, 'init', '');
    delete(params.log.ck_file);                        % a clean restart
end
kept = dir(fullfile(logs, 'pipeline_rTEST01_*.log'));
tc.verifyEqual(numel(kept), 2);                        % neither earlier log lost
texts = arrayfun(@(k) fileread(fullfile(logs, kept(k).name)), 1:numel(kept), ...
    'UniformOutput', false);
tc.verifyEqual(sum(contains(texts, 'the previous run''s log')), 1);
new_log = fileread(params.log.log_file);
tc.verifyTrue(startsWith(new_log, '# brainconnx-estimate (rDCM) pipeline log'));
tc.verifyTrue(contains(new_log, 'Previous pipeline log kept as:'));
tc.verifyFalse(contains(new_log, 'RESUME'));
end

%% --- R29: small null pool -----------------------------------------------

function test_small_null_pool_warns(tc)
for n = [3 10]
    txt = qc_log(tc, n);
    tc.verifyEqual(count(txt, 'null pool is'), 2, sprintf('pool of %d', n));
    tc.verifyTrue(contains(txt, sprintf('between-ROI null pool is %d subjects', n)));
    tc.verifyTrue(contains(txt, sprintf('self-connection null pool is %d subjects', n)));
    tc.verifyTrue(contains(txt, 'not p < 0.05'));
end
end

function test_null_pool_of_11_does_not_warn(tc)
for n = [11 14]
    txt = qc_log(tc, n);
    tc.verifyFalse(contains(txt, 'null pool is'), sprintf('pool of %d', n));
end
end

%% --- helpers -------------------------------------------------------------

function out_dir = make_setup(root)
% A scripted bcx_setup on bcx_smoke_convert's synthetic data (3 subjects x
% 6 ROIs x 200 volumes); no TAPAS needed for the setup itself.
names = arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false);
write_lines(fullfile(root, 'rois.csv'), names);
write_lines(fullfile(root, 'set_params.m'), { ...
    'function params = set_params()', ...
    sprintf('params.dirs.root = ''%s'';', root), ...
    'params.filenames.roi_list = ''rois.csv'';', ...
    'params.filenames.network_labels = '''';', ...
    'params.convert_input_fn = ''bcx_smoke_convert'';', ...
    'params.smoke.N_subs = 3;', ...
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
    'params.report.skip_plots = true;', ...
    'params.report.subject_roster = false;', ...
    'params.verbose = 1;', ...
    'params.log_mode = ''file'';', ...
    'end'});
clear('set_params');
evalc('bcx_setup(root)');
rmpath(root);
out_dir = fullfile(root, 'bcx-output');
end

function write_override(out_dir, body)
write_lines(fullfile(out_dir, 'set_params_pipeline.m'), ...
    [{'function params = set_params_pipeline(params)'}, body, {'end'}]);
clear('set_params_pipeline');
rehash;
end

function ME = run_error(out_dir) %#ok<INUSD> used inside evalc
ME = [];
try
    evalc('bcx_run(out_dir)');
catch ME
end
if isempty(ME)
    ME = MException('test:noError', 'bcx_run did not stop');
end
end

function p = pipeline_log(out_dir)
p = fullfile(out_dir, 'logs', sprintf('pipeline_%s.log', grid_run_id(out_dir)));
end

function id = grid_run_id(out_dir)
g = load(fullfile(out_dir, 'bcx_grid.mat'), 'grid');
id = g.grid.run_id;
end

function txt = qc_log(tc, n_subs)
% bcx_rdcm_qc_group on n_subs synthetic subjects (5 ROIs; halves = a
% subject-specific matrix plus noise), logging to a fresh file; returns the log.
N = 5;
rs = RandStream('mt19937ar', 'Seed', 7);
ec = cell(1, n_subs); fit = cell(1, n_subs); sh = cell(1, n_subs);
for i = 1:n_subs
    A = 0.2 * randn(rs, N) - 0.5 * eye(N);
    ec{i}  = struct('A', A, 'subj', sprintf('sub-%02d', i));
    fit{i} = struct('cosine_sim_mean', 0.5, 'logF', -100 + randn(rs), ...
        'mu0_A', -0.5 * eye(N), 'sigma20_A', ones(N), ...
        'R_A', 0.5 * ones(N), 'sigma2_A', 0.5 * ones(N));
    sh{i}  = struct('A1', A + 0.05 * randn(rs, N), 'A2', A + 0.05 * randn(rs, N), ...
        'subj', ec{i}.subj, 'N_TRs_half', 100, 'N_ROIs', N);
end
params.verbose  = 1;
params.log_mode = 'file';
params.dirs.logs = tc.TestData.root;
params.log.run_id   = 'qc';
params.log.log_file = fullfile(tc.TestData.root, sprintf('qc_%d.log', n_subs));
evalc('bcx_rdcm_qc_group(ec, fit, sh, params);');
txt = '';
if isfile(params.log.log_file), txt = fileread(params.log.log_file); end
end

function write_lines(path_, lines)
fid = fopen(path_, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);
end
