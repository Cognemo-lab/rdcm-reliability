function tests = test_bcx_export_fixes
%% test_bcx_export_fixes — export ids, run-start refusals, export robustness (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Release-gate fixes of 0.1.0:
  - bcx_subject_id: with params.input.ses_in_id = false it gives the id the
    three exporters gave before (pattern match, condition suffix stripped,
    the no-match fallback); with true it keeps '_ses-<x>', so two sessions
    of one subject get two ids in every bundle file
  - the export refuses duplicate subject ids before any file is written
  - a malformed cell (EC without A, FC of the wrong size, split half without
    A2) gives a NaN row and a WARNING line in the log, the export goes on,
    the other rows and qc_metrics_ are unchanged
  - bcx_pipeline refuses, before anything is computed or written: duplicate
    export subject ids, ROI sets whose export file labels collide ('DMN 1' /
    'DMN1', 'a-b' / 'a_b'), a ROI name containing '->'
  - bcx_code_version: an untracked bcx_*.m in the code folder makes it dirty,
    other untracked files do not (a temporary git repository)
  - the labels-CSV fopen failure names the path
  - the manifest's ICC_c null seed and count match bcx_rdcm_qc_group
  - end to end (needs TAPAS): a ses_in_id run with two sessions of one
    subject exports distinct ids; its manifest prints no absolute path and
    the id list by count
Synthetic data only; the ids are made up.
%}
% See test_bcx_run_guards: SPM's FieldTrip compat folders can shadow flip.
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
tc.TestData.code_root = fileparts(fileparts(here));
tc.applyFixture(matlab.unittest.fixtures.PathFixture(tc.TestData.code_root));
tc.applyFixture(matlab.unittest.fixtures.PathFixture(here));
tc.TestData.has_tapas = exist('tapas_rdcm_estimate', 'file') == 2;
end

function setup(tc)
tc.TestData.root = tempname;
mkdir(tc.TestData.root);
tc.TestData.old_path = path;
end

function teardown(tc)
path(tc.TestData.old_path);
clear('set_params', 'ses_convert');
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

%% --- R56 / R52: the shared id rule -------------------------------------

function test_rule_matches_old_rule_without_ses(tc)
% The three exporters' old rule was bcx_extract_subid(raw, sub_id_pattern).
p.sub_id_pattern = 'sub-[A-Za-z0-9]+';
raws = {'sub-01', 'sub-01_condB', 'sub-A_ses-1', 'sub-02_ses-2_task-rest'};
for k = 1:numel(raws)
    tc.verifyEqual(bcx_subject_id(raws{k}, p), bcx_extract_subid(raws{k}, p.sub_id_pattern), raws{k});
end
p.input.ses_in_id = false;
tc.verifyEqual(bcx_subject_id('sub-A_ses-1', p), 'sub-A');
q.sub_id_pattern = 'Subject[0-9]+';                 % condition suffix stripped
tc.verifyEqual(bcx_subject_id('Subject001_Condition002', q), 'Subject001');
r = struct();                                       % the exporters' default pattern
tc.verifyEqual(bcx_subject_id('sub-07_x', r), 'sub-07');
tc.verifyWarning(@() bcx_subject_id('Subject001_C2', p), 'bcx_extract_subid:noMatch');
end

function test_rule_keeps_session_with_ses_in_id(tc)
p.sub_id_pattern = 'sub-[A-Za-z0-9]+';
p.input.ses_in_id = true;
tc.verifyEqual(bcx_subject_id('sub-A_ses-1', p), 'sub-A_ses-1');
tc.verifyEqual(bcx_subject_id('sub-A_ses-2', p), 'sub-A_ses-2');
tc.verifyEqual(bcx_subject_id('sub-A_ses-2_condB', p), 'sub-A_ses-2');   % condition still stripped
tc.verifyEqual(bcx_subject_id('sub-A', p), 'sub-A');                  % no session: as before
p.sub_id_pattern = 'sub-[A-Za-z0-9]+_ses-[0-9]+';                     % pattern holds it already
tc.verifyEqual(bcx_subject_id('sub-A_ses-1', p), 'sub-A_ses-1');
end

function test_export_two_sessions_two_ids(tc)
raw = {'sub-A_ses-1', 'sub-A_ses-2', 'sub-B_ses-1'};
[res, params, rs] = synth(tc, raw);
params.input.ses_in_id = true;
export_all(res, params, rs);
for f = files_with_ids(params)
    tc.verifyEqual(ids_of(f{1}), raw(:), f{1});
end
qc = readtable(qc_path(params), 'TextType', 'char', 'Delimiter', ',');
tc.verifyEqual(qc.subject_id_raw, raw(:));
end

function test_export_ids_unchanged_without_ses(tc)
raw = {'sub-01_condB', 'sub-02_condB', 'sub-03_condB'};
[res, params, rs] = synth(tc, raw);
export_all(res, params, rs);
for f = files_with_ids(params)
    tc.verifyEqual(ids_of(f{1}), {'sub-01'; 'sub-02'; 'sub-03'}, f{1});
end
end

function test_export_refuses_duplicate_ids_before_writing(tc)
[res, params, rs] = synth(tc, {'sub-A_ses-1', 'sub-A_ses-2', 'sub-B_ses-1'});
params.input.ses_in_id = false;
exporters = {@bcx_export_ec, @bcx_export_fc, @bcx_export_splithalf};
for k = 1:3
    ME = verify_error_id(tc, @() exporters{k}(res, params, rs), 'bcx_subject_id:duplicateId');
    tc.verifySubstring(ME.message, '1 subject id(s) are shared by 2 of the 3 rows');
    tc.verifyFalse(contains(ME.message, 'sub-A'), 'no id in the message');
    exp_dir = fullfile(params.dirs.output, 'export');
    tc.verifyFalse(isfolder(exp_dir) && numel(dir(fullfile(exp_dir, '*.*'))) > 2, ...
        'a file was written before the refusal');
end
end

%% --- R55: malformed cells -----------------------------------------------

function test_malformed_cells_give_nan_rows(tc)
raw = {'sub-01', 'sub-02', 'sub-03', 'sub-04'};
[res, params, rs] = synth(tc, raw);
good_dir = fullfile(tc.TestData.root, 'good');
pg = params; pg.dirs.output = good_dir;
export_all(res, pg, rs);

bad = res;
bad.grid{1, 2} = rmfield(bad.grid{1, 2}, 'A');          % no A / Ep.A
bad.fc{1, 3}.FC1 = zeros(2);                            % half of the wrong size
bad.sh{1, 4} = rmfield(bad.sh{1, 4}, 'A2');             % A1 without A2
e = cell(1, 3);
[e{:}] = export_all(bad, params, rs);
tc.verifyEqual(e{1}.rows_malformed, 2);
tc.verifyEqual(e{2}.rows_malformed, 3);
tc.verifyEqual(e{3}.rows_malformed, 4);

ex = fullfile(params.dirs.output, 'export');
gx = fullfile(good_dir, 'export');
check = {'ec', 2; 'fc', 3; 'fc1', 3; 'fc2', 3; 'a1', 4; 'a2', 4};
for k = 1:size(check, 1)
    f = sprintf('%s_toy.parquet', check{k, 1});
    V = values_of(fullfile(ex, f));
    G = values_of(fullfile(gx, f));
    row = check{k, 2};
    tc.verifyTrue(all(isnan(V(row, :))), f);
    others = setdiff(1:4, row);
    tc.verifyEqual(V(others, :), G(others, :), f);
    tc.verifyEqual(ids_of(fullfile(ex, f)), ids_of(fullfile(gx, f)), f);
end
tc.verifyEqual(fileread(fullfile(ex, 'qc_metrics_toy.csv')), ...
    fileread(fullfile(gx, 'qc_metrics_toy.csv')), 'qc_metrics_ changed');
log = fileread(params.log.log_file);
tc.verifySubstring(log, 'WARNING [export ec]: ROI set "toy", row 2: no connectivity matrix');
tc.verifySubstring(log, 'WARNING [export fc]: ROI set "toy", row 3: FC1 is 2x2, expected 3x3');
tc.verifySubstring(log, 'WARNING [export split-half]: ROI set "toy", row 4: A2 is missing');
end

function test_ec_wrong_size_gives_nan_row(tc)
[res, params, rs] = synth(tc, {'sub-01', 'sub-02', 'sub-03'});
res.grid{1, 1}.A = zeros(2);
e = bcx_export_ec(res, params, rs);
tc.verifyEqual(e.rows_malformed, 1);
V = values_of(e.parquet_path);
tc.verifyTrue(all(isnan(V(1, :))));
tc.verifyTrue(all(isfinite(V(2:3, :)), 'all'));
tc.verifySubstring(fileread(params.log.log_file), 'A has 4 elements, expected 9 (3 x 3)');
end

function test_labels_csv_fopen_names_path(tc)
[res, params, rs] = synth(tc, {'sub-01', 'sub-02', 'sub-03'});
lab = fullfile(params.dirs.output, 'export', 'ec_toy_labels.csv');
mkdir(lab);                                     % a folder where the file goes
ME = verify_error_id(tc, @() bcx_export_ec(res, params, rs), '');
tc.verifySubstring(ME.message, 'cannot write labels CSV');
tc.verifySubstring(ME.message, 'ec_toy_labels.csv');
end

%% --- R52 / R65 / R50: run-start refusals --------------------------------

function test_pipeline_refuses_duplicate_ids(tc)
[params, data, rs, grid] = pipeline_inputs(tc, {'sub-A_ses-1', 'sub-A_ses-2', 'sub-B_ses-1'});
ME = verify_error_id(tc, @() bcx_pipeline(params, data, rs, grid), 'bcx_pipeline:duplicateSubjectId');
tc.verifySubstring(ME.message, '1 export subject id(s) are shared by 2 of the 3 subjects');
tc.verifyFalse(contains(ME.message, 'sub-A'));
tc.verifyFalse(isfolder(params.dirs.output), 'the run started');
params.input.ses_in_id = true;                  % the same sessions, kept apart: no refusal here
check_passes(tc, params, data, rs, grid);
end

function test_pipeline_refuses_colliding_file_labels(tc)
pairs = {'DMN 1', 'DMN1'; 'a-b', 'a_b'};
for k = 1:size(pairs, 1)
    [params, data, ~, grid] = pipeline_inputs(tc, {'sub-01', 'sub-02', 'sub-03'});
    rs = struct('label', pairs(k, :), 'roi_names', {{'R1', 'R2', 'R3'}, {'R1', 'R2'}});
    ME = verify_error_id(tc, @() bcx_pipeline(params, data, rs, grid), 'bcx_pipeline:roiSetFileCollision');
    tc.verifySubstring(ME.message, pairs{k, 1});
    tc.verifyFalse(isfolder(params.dirs.output), 'the run started');
end
end

function test_pipeline_refuses_arrow_in_roi_name(tc)
[params, data, ~, grid] = pipeline_inputs(tc, {'sub-01', 'sub-02', 'sub-03'});
rs = struct('label', 'toy', 'roi_names', {{'R1', 'R2->x', 'R3'}});
ME = verify_error_id(tc, @() bcx_pipeline(params, data, rs, grid), 'bcx_pipeline:roiNameArrow');
tc.verifySubstring(ME.message, 'R2->x');
tc.verifyFalse(isfolder(params.dirs.output), 'the run started');
end

%% --- R61: untracked bcx_*.m makes the code dirty ------------------------

function test_code_version_untracked_bcx_file(tc)
[st, ~] = system('git --version');
tc.assumeEqual(st, 0, 'git is not available');
repo = fullfile(tc.TestData.root, 'repo');
mkdir(repo);
write_lines(fullfile(repo, 'bcx_a.m'), {'function bcx_a', 'end'});
git = sprintf('git -C "%s" ', repo);
[st, out] = system([git 'init -q && ' git 'add bcx_a.m && ' git ...
    '-c user.name=t -c user.email=t@example.invalid commit -q -m init']);
tc.assertEqual(st, 0, out);
[h, d] = bcx_code_version(repo);
tc.verifyMatches(h, '^[0-9a-f]{40,64}$');
tc.verifyEqual(d, 'no');

write_lines(fullfile(repo, 'set_params.m'), {'% a user''s own file'});
write_lines(fullfile(repo, 'job.sh'), {'echo'});
mkdir(fullfile(repo, 'sub'));
write_lines(fullfile(repo, 'sub', 'bcx_b.m'), {'% not on the path'});
[~, d] = bcx_code_version(repo);
tc.verifyEqual(d, 'no', 'other untracked files must not make it dirty');

write_lines(fullfile(repo, 'bcx_new.m'), {'function bcx_new', 'end'});
[~, d] = bcx_code_version(repo);
tc.verifyEqual(d, 'yes', 'an untracked bcx_*.m is code not in the commit');
delete(fullfile(repo, 'bcx_new.m'));

write_lines(fullfile(repo, 'bcx_a.m'), {'function bcx_a', '% edited', 'end'});
[~, d] = bcx_code_version(repo);
tc.verifyEqual(d, 'yes', 'a modified tracked file');
end

%% --- R58: the manifest's ICC_c null constants ---------------------------

function test_manifest_null_constants_match_qc_group(tc)
qc_src  = fileread(fullfile(tc.TestData.code_root, 'bcx_rdcm_qc_group.m'));
man_src = fileread(fullfile(tc.TestData.code_root, 'bcx_export_manifest.m'));
n = regexp(qc_src, 'n_perm_iccc\s*=\s*(\d+);', 'tokens', 'once');
s = regexp(qc_src, 'RandStream\(''(\w+)'',\s*''Seed'',\s*(\d+)\)', 'tokens', 'once');
tc.assertNotEmpty(n);
tc.assertNotEmpty(s);
tc.verifyNotEmpty(regexp(man_src, ['ICC_C_NULL_N_PERM\s*=\s*' n{1} ';'], 'once'));
tc.verifyNotEmpty(regexp(man_src, ['ICC_C_NULL_STREAM\s*=\s*''' s{1} ''';'], 'once'));
tc.verifyNotEmpty(regexp(man_src, ['ICC_C_NULL_SEED\s*=\s*' s{2} ';'], 'once'));
end

%% --- End to end (TAPAS): ses_in_id, manifest ----------------------------

function test_pipeline_ses_in_id_end_to_end(tc)
tc.assumeTrue(tc.TestData.has_tapas, 'TAPAS (tapas_rdcm_estimate) is not on the path');
root = tc.TestData.root;
out_dir = make_ses_setup(root);
[~, results] = evalc('bcx_run(out_dir)'); %#ok<ASGLU>
ex = fullfile(out_dir, 'export');
want = {'sub-01_ses-1'; 'sub-01_ses-2'; 'sub-02_ses-1'};
for m = {'ec', 'fc', 'fc1', 'fc2', 'a1', 'a2'}
    tc.verifyEqual(ids_of(fullfile(ex, sprintf('%s_whole_brain.parquet', m{1}))), want, m{1});
end
qc = readtable(fullfile(ex, 'qc_metrics_whole_brain.csv'), 'TextType', 'char', 'Delimiter', ',');
tc.verifyEqual(qc.subject_id, want);
man = dir(fullfile(ex, 'manifest_*.txt'));
tc.assertNumElements(man, 1);
mtxt = fileread(fullfile(ex, man(1).name));
tc.verifyFalse(contains(mtxt, root), 'the manifest prints an absolute path');
tc.verifyMatches(mtxt, 'dirs\.output\s+: bcx-output');
tc.verifyMatches(mtxt, 'include_subs\s+: 0 id\(s\) \(ids not printed\)');
tc.verifyMatches(mtxt, 'icc_c_null permutations\s+: (\d+ \(seed 20240501\)|0 \(null not formed\))');
tc.verifySubstring(mtxt, 'include_all (full fit and split halves succeeded)');
end

%% ===================================================================
%  Helpers
%% ===================================================================

function [res, params, rs] = synth(tc, raw)
% A synthetic results struct of one ROI set (3 ROIs) for the exporters.
N = 3;
n = numel(raw);
rs = struct('label', 'toy', 'roi_names', {{'R1', 'R2', 'R3'}});
s = rng; rng(7, 'twister');
for i = 1:n
    res.grid{1, i} = struct('A', randn(N), 'subj', raw{i});
    res.fit{1, i}  = struct('cosine_sim_mean', 0.9, 'subj', raw{i});
    res.sh{1, i}   = struct('A1', randn(N), 'A2', randn(N), 'N_TRs_half', 100, 'subj', raw{i});
    F = corrcoef(randn(50, N)); F1 = corrcoef(randn(25, N)); F2 = corrcoef(randn(25, N));
    res.fc{1, i}   = struct('FC', F, 'FC1', F1, 'FC2', F2, 'subj', raw{i});
end
rng(s);
res.qc{1} = struct('N_subs', n, 'tier_offdiag', 3 * ones(n, 1), 'tier_diag', 2 * ones(n, 1), ...
    'hard_gate_flag', false(n, 1), 'include_all', true(n, 1), 'subject_ids', {raw});
params.dirs.output = fullfile(tc.TestData.root, 'out');
mkdir(params.dirs.output);
params.rdcm.est_method = 1;
params.sub_id_pattern = 'sub-[A-Za-z0-9]+';
params.verbose = 1;
params.log_mode = 'file';
params.log.log_file = fullfile(tc.TestData.root, 'test.log');
params.log.run_id = 'test';
end

function varargout = export_all(res, params, rs)
varargout{1} = bcx_export_ec(res, params, rs);
varargout{2} = bcx_export_fc(res, params, rs);
varargout{3} = bcx_export_splithalf(res, params, rs);
end

function f = files_with_ids(params)
ex = fullfile(params.dirs.output, 'export');
f = cellfun(@(m) fullfile(ex, sprintf('%s_toy.parquet', m)), ...
    {'ec', 'fc', 'fc1', 'fc2', 'a1', 'a2'}, 'UniformOutput', false);
f{end+1} = qc_path(params);
end

function p = qc_path(params)
p = fullfile(params.dirs.output, 'export', 'qc_metrics_toy.csv');
end

function ids = ids_of(path_)
if endsWith(path_, '.csv')
    T = readtable(path_, 'TextType', 'char', 'Delimiter', ',');
else
    T = parquetread(path_);
end
ids = cellstr(T.subject_id);
end

function V = values_of(path_)
T = parquetread(path_);
V = table2array(T(:, 2:end));
end

function ME = verify_error_id(tc, fn, id)
ME = [];
try
    fn();
catch ME
end
tc.assertNotEmpty(ME, 'no error was raised');
if ~isempty(id), tc.verifyEqual(ME.identifier, id); end
end

function [params, data, rs, grid] = pipeline_inputs(tc, raw)
% bcx_pipeline's inputs for the run-start checks (nothing is estimated).
n = numel(raw);
params.dirs.output = fullfile(tc.TestData.root, 'pipe-out');
params.rdcm.dt = 2;
params.sub_id_pattern = 'sub-[A-Za-z0-9]+';
params.verbose = 0;
params.log_mode = 'console';
data.Yall = cellfun(@(r) struct('y', zeros(10, 3), 'dt', 2, 'name', {{'R1', 'R2', 'R3'}}, ...
    'subj', r), raw, 'UniformOutput', false);
data.subject_ids = raw;
data.subs = struct();
data.ROIs = struct();
rs = struct('label', 'toy', 'roi_names', {{'R1', 'R2', 'R3'}});
grid = struct('run_id', 'rtest', 'N_roisets', 1, 'N_subs', n, 'N_jobs', n);
end

function check_passes(tc, params, data, rs, grid) %#ok<INUSD> used inside evalc
% The refusals pass when the run gets past Section 1 (it then fails later on
% the dummy inputs, which is not a refusal).
try
    evalc('bcx_pipeline(params, data, rs, grid)');
catch ME
    tc.verifyFalse(startsWith(ME.identifier, 'bcx_pipeline:'), ...
        sprintf('refused: %s', ME.identifier));
end
end

function out_dir = make_ses_setup(root)
% bcx_setup on bcx_smoke_convert's data (3 subjects x 6 ROIs x 200 volumes),
% with converter-style ids of a ses_in_id run: two sessions of one subject.
names = arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false);
write_lines(fullfile(root, 'rois.csv'), names);
write_lines(fullfile(root, 'ses_convert.m'), { ...
    'function data = ses_convert(params)', ...
    'data = bcx_smoke_convert(params);', ...
    'ids = {''sub-01_ses-1'', ''sub-01_ses-2'', ''sub-02_ses-1''};', ...
    'for s = 1:3, data.Yall{s}.subj = ids{s}; end', ...
    'data.subject_ids = ids;', ...
    'end'});
write_lines(fullfile(root, 'set_params.m'), { ...
    'function params = set_params()', ...
    sprintf('params.dirs.root = ''%s'';', root), ...
    'params.filenames.roi_list = ''rois.csv'';', ...
    'params.filenames.network_labels = '''';', ...
    'params.convert_input_fn = ''ses_convert'';', ...
    'params.smoke.N_subs = 3;', ...
    'params.input.ses_in_id = true;', ...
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
clear('set_params', 'ses_convert');
addpath(root);
evalc('bcx_setup(root)');
rmpath(root);
out_dir = fullfile(root, 'bcx-output');
end

function write_lines(path_, lines)
fid = fopen(path_, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);
end
