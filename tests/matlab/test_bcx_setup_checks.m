function tests = test_bcx_setup_checks
%% test_bcx_setup_checks — setup's input checks and print-once messages (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Covers bcx_diagnose_input's
TR and partly-NaN checks, bcx_define_roisets with an empty roi_list, a
scripted bcx_setup through bcx_convert_tsv, and that bcx_setup / bcx_run
print their output-folder lines once. Synthetic data only; TAPAS is not
needed.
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
end

function setup(tc)
tc.TestData.root = tempname;
mkdir(tc.TestData.root);
tc.TestData.p = bcx_test_fixtures('params', tc.TestData.root);
end

function teardown(tc)
for d = {tc.TestData.root, fullfile(tc.TestData.root, 'bcx-output')}
    if ismember(d{1}, strsplit(path, pathsep)), rmpath(d{1}); end
end
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

function data = make_data(dt)
names = arrayfun(@(r) sprintf('ROI_%d', r), 1:5, 'UniformOutput', false);
data.all_roi_names = names;
for s = 1:3
    Y.y    = randn(100, 5);
    Y.dt   = dt;
    Y.name = names;
    Y.subj = sprintf('sub-%02d', s);
    data.Yall{s} = Y;
    data.subject_ids{s} = Y.subj;
end
end

%% --- bcx_diagnose_input --------------------------------------------------

function test_diagnose_tr_must_equal_params(tc)
p = tc.TestData.p;                                     % params.rdcm.dt = 0.8
data = make_data(0.8005);                              % within 1 ms: passes
d = bcx_test_fixtures('diagnose', data, p);
tc.verifyEqual(numel(d.Yall), 3);
data.Yall{2}.dt = 2;
try
    bcx_test_fixtures('diagnose', data, p);
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_diagnose_input:trMismatch');
    tc.verifyTrue(contains(ME.message, '1 of 3 subjects'));
    tc.verifyTrue(contains(ME.message, 'Y.dt = 2 s'));
    tc.verifyTrue(contains(ME.message, 'params.rdcm.dt = 0.8 s'));
end
p.rdcm.dt = 0;
tc.verifyError(@() bcx_test_fixtures('diagnose', make_data(0.8), p), 'bcx_diagnose_input:noTR');
end

function test_diagnose_partial_nan_is_an_error(tc)
data = make_data(0.8);
data.Yall{3}.y(40:45, 2) = NaN;
tc.verifyError(@() bcx_test_fixtures('diagnose', data, tc.TestData.p), 'bcx_diagnose_input:partialNaN');
end

function test_diagnose_all_nan_roi_still_dropped(tc)
data = make_data(0.8);
data.Yall{1}.y(:, 4) = NaN;
d = bcx_test_fixtures('diagnose', data, tc.TestData.p);
tc.verifyEqual(d.all_roi_names, {'ROI_1', 'ROI_2', 'ROI_3', 'ROI_5'});
tc.verifyEqual(d.ROIs.ROIs_all.name, data.all_roi_names);
end

%% --- bcx_define_roisets ----------------------------------------------------

function test_roisets_empty_roi_list_uses_data_names(tc)
p = tc.TestData.p;
p.filenames.roi_list = '';
p.filenames.roi_subsets = 'roi_subsets.mat';
p.roi_subsets_preset = struct('label', {'whole_brain', 'pair'}, ...
    'roi_names', {'all', {'ROI_2', 'ROI_3'}});
all_names = {'ROI_1', 'ROI_2', 'ROI_3', 'ROI_4'};   %#ok<NASGU> used in evalc
kept = {'ROI_2', 'ROI_3', 'ROI_4'};
evalc('rs = bcx_define_roisets(p, kept, all_names);');
tc.verifyEqual(rs(1).roi_names, kept);
tc.verifyEqual(rs(2).roi_names, {'ROI_2', 'ROI_3'});
S = load(fullfile(p.dirs.output, 'roi_subsets.mat'));
tc.verifyEqual(S.excluded_roi_names, {'ROI_1'});
% no roi_list field at all, and no pre-diagnosis names: the kept names
p.filenames = rmfield(p.filenames, 'roi_list');
evalc('rs = bcx_define_roisets(p, kept);');
tc.verifyEqual(rs(1).roi_names, kept);
end

function test_roisets_list_file_unchanged(tc)
p = tc.TestData.p;
fid = fopen(fullfile(tc.TestData.root, 'rois.csv'), 'w');
fprintf(fid, 'ROI_3\nROI_1\nROI_2\n');
fclose(fid);
p.filenames.roi_list = 'rois.csv';
p.roi_subsets_preset = struct('label', {'whole_brain'}, 'roi_names', {'all'});
evalc('rs = bcx_define_roisets(p, {''ROI_1'', ''ROI_2'', ''ROI_3'', ''ROI_4''}, {''ROI_4''});');
tc.verifyEqual(rs(1).roi_names, {'ROI_3', 'ROI_1', 'ROI_2'});   % the list file's order
end

%% --- bcx_setup end to end (no TAPAS), and print-once ---------------------

function test_setup_with_tsv_converter_and_no_roi_list(tc)
root = tc.TestData.root;
truth = bcx_test_fixtures('tsv', root);
fid = fopen(fullfile(root, 'set_params.m'), 'w');
fprintf(fid, '%s\n', ...
    'function params = set_params()', ...
    sprintf('params.dirs.root = ''%s'';', root), ...
    'params.filenames.roi_list = '''';', ...
    'params.filenames.network_labels = '''';', ...
    'params.convert_input_fn = ''bcx_convert_tsv'';', ...
    'params.input.dir = ''tsv'';', ...
    'params.dirs.output = fullfile(params.dirs.root, ''bcx-output'');', ...
    'params.dirs.logs = fullfile(params.dirs.output, ''logs'');', ...
    'params.filenames.data_mat    = ''bcx_input.mat'';', ...
    'params.filenames.roi_subsets = ''roi_subsets.mat'';', ...
    'params.filenames.grid_mat    = ''bcx_grid.mat'';', ...
    'params.filenames.params_mat  = ''bcx_params.mat'';', ...
    'params.roi_subsets_preset = struct(''label'', {''whole_brain''}, ''roi_names'', {''all''});', ...
    'params.rdcm.dt = 0.8;', ...
    'params.rdcm.est_method = 1;', ...
    'params.include_subs = {};', ...
    'params.diagnose_ROIs = ''exclude_ROI'';', ...
    'params.splithalf.min_timepoints = 25;', ...
    'params.verbose = 1;', ...
    'params.log_mode = ''both'';', ...
    'end');
fclose(fid);
out = evalc('bcx_setup(root)');
tc.verifyEqual(count(out, 'Output directory:'), 1);
S = load(fullfile(root, 'bcx-output', 'bcx_params.mat'));
tc.verifyEqual(S.params.data_meta.roi_names_all, truth.names);
tc.verifyEqual(S.params.sub_id_pattern, 'sub-[A-Za-z0-9]+');
R = load(fullfile(root, 'bcx-output', 'roi_subsets.mat'));
tc.verifyEqual(R.roi_subsets(1).roi_names, truth.names);
% a converter that sets no provenance record: no converter_record.json, no error
tc.verifyFalse(isfile(fullfile(root, 'bcx-output', 'converter_record.json')));
end

function test_run_prints_messages_once(tc)
out_dir = fullfile(tc.TestData.root, 'bcx-output');
params = tc.TestData.p;
params.log_mode = 'both';
params.filenames.roi_subsets = 'roi_subsets.mat';
params.filenames.grid_mat    = 'bcx_grid.mat';
save(fullfile(out_dir, 'bcx_params.mat'), 'params');
fid = fopen(fullfile(out_dir, 'set_params_pipeline.m'), 'w');
fprintf(fid, 'function params = set_params_pipeline(params)\nend\n');
fclose(fid);
log_path = fullfile(tc.TestData.root, 'console.txt');
diary(log_path);
try
    bcx_run(out_dir);                                   % stops at the missing setup files
catch ME
end
diary('off');
tc.verifyEqual(ME.message(1:8), 'bcx_run:');
txt = fileread(log_path);
tc.verifyEqual(count(txt, 'Output directory:'), 1);
tc.verifyEqual(count(txt, 'Cluster overrides applied from:'), 1);
end
