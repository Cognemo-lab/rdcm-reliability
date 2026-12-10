function tests = test_bcx_convert_xcpd
%% test_bcx_convert_xcpd — bcx_convert_xcpd on synthetic XCP-D trees (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Every fixture is synthetic,
written under tempname by bcx_test_fixtures: 3 subjects x 10 parcels x 120
volumes, in the three XCP-D naming generations.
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
p = bcx_test_fixtures('params', tc.TestData.root);
p.input.dir = 'xcp_d';
p.input.atlas = 'Synth10';
tc.TestData.p = p;
end

function teardown(tc)
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

%% --- reading -----------------------------------------------------------

function test_three_naming_generations(tc)
for gen = 1:3
    root = fullfile(tc.TestData.root, sprintf('g%d', gen));
    mkdir(root);
    truth = bcx_test_fixtures('xcpd', root, struct('gen', gen));
    p = bcx_test_fixtures('params', root);
    p.input.dir = 'xcp_d';
    p.input.atlas = 'Synth10';
    data = bcx_convert_xcpd(p);
    tc.verifyEmpty(bcx_test_fixtures('contract', data, 3, 10), sprintf('generation %d', gen));
    tc.verifyEqual(data.subject_ids, truth.ids);
    tc.verifyEqual(data.all_roi_names, truth.names);
    for i = 1:3
        tc.verifyEqual(data.Yall{i}.y, truth.Y{i});
        tc.verifyEqual(data.Yall{i}.dt, 0.8);
    end
    d = bcx_test_fixtures('diagnose', data, p);
    tc.verifyEqual(numel(d.Yall), 3);
end
end

function test_permuted_columns_aligned(tc)
truth = bcx_test_fixtures('xcpd', tc.TestData.root, struct('permute_sub', 2));
data = bcx_convert_xcpd(tc.TestData.p);
tc.verifyEqual(data.all_roi_names, truth.names);
tc.verifyEqual(data.Yall{2}.y, truth.Y{2});
tc.verifyTrue(contains(fileread(tc.TestData.p.log.log_file), 'columns reordered by ROI name in 1 of 3'));
end

function test_sessions(tc)
truth = bcx_test_fixtures('xcpd', tc.TestData.root, struct('ses', true));
p = tc.TestData.p;
p.input.ses_in_id = true;
data = bcx_convert_xcpd(p);
tc.verifyEqual(data.subject_ids, strcat(truth.ids, '_ses-01'));
p.input.ses = '02';
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noFiles');
end

function test_all_nan_parcel_passes_and_diagnose_drops_it(tc)
truth = bcx_test_fixtures('xcpd', tc.TestData.root, struct('allnan_sub', 1));
data = bcx_convert_xcpd(tc.TestData.p);
tc.verifyTrue(all(isnan(data.Yall{1}.y(:, 4))));
d = bcx_test_fixtures('diagnose', data, tc.TestData.p);
tc.verifyEqual(numel(d.all_roi_names), 9);
tc.verifyFalse(ismember(truth.names{4}, d.all_roi_names));
end

function test_tr_fallback_chain(tc)
for where = {'denoised', 'motion', 'none'}
    root = fullfile(tc.TestData.root, where{1});
    mkdir(root);
    bcx_test_fixtures('xcpd', root, struct('tr_where', where{1}));
    p = bcx_test_fixtures('params', root);
    p.input.dir = 'xcp_d';
    p.input.atlas = 'Synth10';
    data = bcx_convert_xcpd(p);
    tc.verifyEqual(data.Yall{1}.dt, 0.8, 'AbsTol', 1e-12, where{1});
    if strcmp(where{1}, 'none')
        p.rdcm.dt = 0;
        tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noTR');
    end
end
end

function test_network_labels(tc)
bcx_test_fixtures('xcpd', tc.TestData.root);
data = bcx_convert_xcpd(tc.TestData.p);
tc.verifyEqual(data.network_labels, {'Vis', 'Vis', 'SomMot', 'DorsAttn', 'Default', ...
    'Vis', 'SomMot', 'DorsAttn', 'Default', 'Default'});
end

function test_network_labels_from_dseg_written(tc)
truth = bcx_test_fixtures('xcpd', tc.TestData.root, struct('dseg', true));
p = tc.TestData.p;
p.filenames.network_labels = 'networks.csv';
p.input.write_network_labels = true;
data = bcx_convert_xcpd(p);
tc.verifyEqual(data.network_labels, truth.networks);
lines = strtrim(strsplit(strtrim(fileread(fullfile(tc.TestData.root, 'networks.csv'))), newline));
tc.verifyEqual(lines, truth.networks);
end

function test_network_labels_file_errors(tc)
bcx_test_fixtures('xcpd', tc.TestData.root);
p = tc.TestData.p;
p.input.write_network_labels = true;
p.filenames.network_labels = '';
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noLabelsFile');
p.filenames.network_labels = fullfile('no_such_folder', 'networks.csv');   % its folder is missing
try
    bcx_convert_xcpd(p);
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_convert_xcpd:cannotWrite');
    tc.verifyTrue(contains(ME.message, 'networks.csv'), 'the message names the file');
end
end

%% --- censoring guard ---------------------------------------------------

function test_censored_series_is_an_error(tc)
bcx_test_fixtures('xcpd', tc.TestData.root, struct('censor_sub', 3));
tc.verifyError(@() bcx_convert_xcpd(tc.TestData.p), 'bcx_convert_xcpd:censored');
end

function test_censored_series_allowed_warns(tc)
bcx_test_fixtures('xcpd', tc.TestData.root, struct('censor_sub', 3));
p = tc.TestData.p;
p.input.allow_censored = true;
data = tc.verifyWarning(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:censored');
tc.verifyEqual(size(data.Yall{3}.y, 1), 115);
end

function test_no_motion_file_warns(tc)
bcx_test_fixtures('xcpd', tc.TestData.root, struct('no_motion', true));
data = tc.verifyWarning(@() bcx_convert_xcpd(tc.TestData.p), 'bcx_convert_xcpd:noMotionFile');
tc.verifyEqual(numel(data.Yall), 3);
end

%% --- failures, one error id each ------------------------------------

function test_error_no_atlas(tc)
bcx_test_fixtures('xcpd', tc.TestData.root);
p = tc.TestData.p;
p.input = rmfield(p.input, 'atlas');
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noAtlas');
end

function test_error_unknown_atlas_lists_atlases(tc)
bcx_test_fixtures('xcpd', tc.TestData.root);
p = tc.TestData.p;
p.input.atlas = 'Nope';
try
    bcx_convert_xcpd(p);
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_convert_xcpd:noFiles');
    tc.verifyTrue(contains(ME.message, 'Other4, Synth10'));
end
end

function test_error_partial_nan(tc)
bcx_test_fixtures('xcpd', tc.TestData.root, struct('partialnan_sub', 2));
tc.verifyError(@() bcx_convert_xcpd(tc.TestData.p), 'bcx_convert_xcpd:partialNaN');
end

function test_two_runs_one_subject(tc)
truth = bcx_test_fixtures('xcpd', tc.TestData.root, struct('two_runs_sub', 1));
tc.verifyError(@() bcx_convert_xcpd(tc.TestData.p), 'bcx_convert_xcpd:duplicateSubject');
p = tc.TestData.p;
p.input.run = '1';
data = bcx_convert_xcpd(p);
tc.verifyEqual(numel(data.Yall), 3);
tc.verifyEqual(data.Yall{1}.y, truth.Y{1});
end

function test_error_mismatched_tr(tc)
bcx_test_fixtures('xcpd', tc.TestData.root, struct('tr_sub', 2));
tc.verifyError(@() bcx_convert_xcpd(tc.TestData.p), 'bcx_convert_xcpd:trMismatch');
end

function test_error_tr_differs_from_params(tc)
bcx_test_fixtures('xcpd', tc.TestData.root);
p = tc.TestData.p;
p.rdcm.dt = 2;
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:trParams');
end
