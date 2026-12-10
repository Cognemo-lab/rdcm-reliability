function tests = test_bcx_convert_conn
%% test_bcx_convert_conn — bcx_convert_conn on a synthetic CONN project (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). The fixture (bcx_test_fixtures
'conn') has the ROI-file variables of a real CONN file, names and shapes
only, with synthetic values: 3 subjects x 2 conditions x 120 volumes, the
tissue / covariate / effect entries next to 6 atlas ROIs.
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
p.input.dir = 'conn_synth';
tc.TestData.p = p;
end

function teardown(tc)
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

%% --- reading -----------------------------------------------------------

function test_contract_weights_applied_non_atlas_dropped(tc)
truth = bcx_test_fixtures('conn', tc.TestData.root);
data = bcx_convert_conn(tc.TestData.p);
tc.verifyEmpty(bcx_test_fixtures('contract', data, 3, 6));
tc.verifyEqual(data.subject_ids, truth.ids);
tc.verifyEqual(data.all_roi_names, truth.names);        % atlas entries only
for i = 1:3
    tc.verifyEqual(size(data.Yall{i}.y), [60 6]);        % exactly the weighted volumes
    tc.verifyEqual(data.Yall{i}.y, truth.Y{i});
    tc.verifyEqual(data.Yall{i}.dt, 0.8);                % CONN_x.Setup.RT
end
tc.verifyEqual(data.params_used.sub_id_pattern, 'Subject[0-9]+');
log_txt = fileread(tc.TestData.p.log.log_file);
tc.verifyTrue(contains(log_txt, 'kept 60 of 120 volumes in all 3 subjects'));
tc.verifyTrue(contains(log_txt, '6 non-atlas entries dropped'));
d = bcx_test_fixtures('diagnose', data, tc.TestData.p);
tc.verifyEqual(numel(d.Yall), 3);
end

function test_condition_by_name(tc)
truth = bcx_test_fixtures('conn', tc.TestData.root);
p = tc.TestData.p;
p.input.condition = 'task';
data = bcx_convert_conn(p);
for i = 1:3, tc.verifyEqual(data.Yall{i}.y, truth.Y2{i}); end
p.input.condition = 2;
data2 = bcx_convert_conn(p);
tc.verifyEqual(data2.Yall, data.Yall);
p.input.condition = 'nope';
tc.verifyError(@() bcx_convert_conn(p), 'bcx_convert_conn:unknownCondition');
end

function test_source_never_printed(tc)
truth = bcx_test_fixtures('conn', tc.TestData.root);
p = tc.TestData.p;
p.verbose = 3;
p.log_mode = 'both';
[out, data] = evalc('bcx_convert_conn(p)');
[~, sentinel] = fileparts(truth.source);
tc.verifyFalse(contains(out, sentinel));
tc.verifyFalse(contains(fileread(p.log.log_file), sentinel));
tc.verifyFalse(contains(evalc('disp(data)'), sentinel));
tc.verifyFalse(ismember('source', fieldnames(data)));
end

function test_roi_include_overrides(tc)
bcx_test_fixtures('conn', tc.TestData.root);
p = tc.TestData.p;
p.input.roi_include = '^atlas\.Region0[1-3]$';
data = bcx_convert_conn(p);
tc.verifyEqual(data.all_roi_names, {'atlas.Region01', 'atlas.Region02', 'atlas.Region03'});
end

function test_multi_column_roi_first_column_warns(tc)
truth = bcx_test_fixtures('conn', tc.TestData.root, struct('multicol', true));
data = tc.verifyWarning(@() bcx_convert_conn(tc.TestData.p), 'bcx_convert_conn:multiColumnROI');
tc.verifyEqual(data.Yall{2}.y, truth.Y{2}, 'AbsTol', 1e-12);
end

function test_subject_map(tc)
bcx_test_fixtures('conn', tc.TestData.root);
fid = fopen(fullfile(tc.TestData.root, 'map.csv'), 'w');
fprintf(fid, 'conn_id,bids_id\nSubject001,sub-01\nSubject002,sub-02\nSubject003,sub-03\n');
fclose(fid);
p = tc.TestData.p;
p.input.subject_map = 'map.csv';
data = bcx_convert_conn(p);
tc.verifyEqual(data.subject_ids, {'sub-01', 'sub-02', 'sub-03'});
tc.verifyFalse(isfield(data.params_used, 'sub_id_pattern'));
fid = fopen(fullfile(tc.TestData.root, 'map.csv'), 'w');
fprintf(fid, 'Subject001,sub-01\nSubject002,sub-02\n');
fclose(fid);
tc.verifyError(@() bcx_convert_conn(p), 'bcx_convert_conn:subjectMapMissing');
end

function test_rt_per_subject_and_no_project(tc)
bcx_test_fixtures('conn', tc.TestData.root, struct('rt_vector', true));
data = bcx_convert_conn(tc.TestData.p);
tc.verifyEqual(data.Yall{3}.dt, 0.8);
delete(fullfile(tc.TestData.root, 'conn_synth.mat'));
data = bcx_convert_conn(tc.TestData.p);                 % TR from params.rdcm.dt
tc.verifyEqual(data.Yall{1}.dt, 0.8);
p = tc.TestData.p;
p.rdcm.dt = 0;
tc.verifyError(@() bcx_convert_conn(p), 'bcx_convert_conn:noTR');
end

%% --- failures, one error id each ------------------------------------

function test_noncontiguous_is_an_error_unless_allowed(tc)
bcx_test_fixtures('conn', tc.TestData.root, struct('noncontiguous', true));
tc.verifyError(@() bcx_convert_conn(tc.TestData.p), 'bcx_convert_conn:noncontiguous');
p = tc.TestData.p;
p.input.allow_noncontiguous = true;
data = tc.verifyWarning(@() bcx_convert_conn(p), 'bcx_convert_conn:noncontiguous');
tc.verifyEqual(size(data.Yall{1}.y, 1), 60);
end

function test_error_missing_variable(tc)
d = fullfile(tc.TestData.root, 'conn_bad', 'results', 'preprocessing');
mkdir(d);
data  = {randn(20, 1)};
names = {'atlas.Region01'};
save(fullfile(d, 'ROI_Subject001_Condition001.mat'), 'data', 'names');
p = tc.TestData.p;
p.input.dir = 'conn_bad';
tc.verifyError(@() bcx_convert_conn(p), 'bcx_convert_conn:missingVariable');
end

function test_error_no_files_and_bad_project(tc)
bcx_test_fixtures('conn', tc.TestData.root);
p = tc.TestData.p;
p.input.condition = 3;
tc.verifyError(@() bcx_convert_conn(p), 'bcx_convert_conn:noFiles');
p.input.condition = 1;
p.input.project_file = 'no_such_project.mat';
tc.verifyError(@() bcx_convert_conn(p), 'bcx_convert_conn:badProject');
p.input.dir = 'no_such_folder';
tc.verifyError(@() bcx_convert_conn(p), 'bcx_convert_conn:noFolder');
end

function test_error_tr_differs_from_params(tc)
bcx_test_fixtures('conn', tc.TestData.root);
p = tc.TestData.p;
p.rdcm.dt = 2;
tc.verifyError(@() bcx_convert_conn(p), 'bcx_convert_conn:trParams');
end
