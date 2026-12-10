function tests = test_bcx_convert_onesubmat
%% test_bcx_convert_onesubmat — bcx_convert_onesubmat on synthetic .mat files (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Every fixture is synthetic,
written under tempname by bcx_test_fixtures.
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
p.input.dir = 'mats';
tc.TestData.p = p;
end

function teardown(tc)
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

function test_contract_and_alignment(tc)
truth = bcx_test_fixtures('onesubmat', tc.TestData.root, struct('permute_sub', 3));
p = tc.TestData.p;
p.input.var_tr = 'tr';
data = bcx_convert_onesubmat(p);
tc.verifyEmpty(bcx_test_fixtures('contract', data, 3, 10));
tc.verifyEqual(data.subject_ids, truth.ids);
tc.verifyEqual(data.all_roi_names, truth.names);
for i = 1:3, tc.verifyEqual(data.Yall{i}.y, truth.Y{i}); end
tc.verifyEqual(data.Yall{1}.dt, 0.8);
d = bcx_test_fixtures('diagnose', data, p);
tc.verifyEqual(numel(d.Yall), 3);
end

function test_custom_variable_names_and_names_file(tc)
d = fullfile(tc.TestData.root, 'mats');
mkdir(d);
names = {'roi_a', 'roi_b', 'roi_c'};
for s = 1:2
    ts = randn(80, 3);
    save(fullfile(d, sprintf('sub-%02d_series.mat', s)), 'ts');
end
fid = fopen(fullfile(tc.TestData.root, 'names.txt'), 'w');
fprintf(fid, '%s\n', names{:});
fclose(fid);
p = tc.TestData.p;
p.input.var_y = 'ts';
tc.verifyError(@() bcx_convert_onesubmat(p), 'bcx_convert_onesubmat:missingVariable');
p.input.roi_names_file = 'names.txt';
data = bcx_convert_onesubmat(p);
tc.verifyEqual(data.all_roi_names, names);
tc.verifyEqual(data.subject_ids, {'sub-01', 'sub-02'});
end

function test_errors(tc)
bcx_test_fixtures('onesubmat', tc.TestData.root);
p = tc.TestData.p;
p.input.var_tr = 'no_such_var';
tc.verifyError(@() bcx_convert_onesubmat(p), 'bcx_convert_onesubmat:missingVariable');
p.input.var_tr = '';
p.input.pattern = '*.none';
tc.verifyError(@() bcx_convert_onesubmat(p), 'bcx_convert_onesubmat:noFiles');
p.input.pattern = '*.mat';
p.input.var_tr = 'tr';                                  % 0.8 s in the files
p.rdcm.dt = 1.5;
tc.verifyError(@() bcx_convert_onesubmat(p), 'bcx_convert_onesubmat:trParams');
end

function test_error_partial_nan(tc)
bcx_test_fixtures('onesubmat', tc.TestData.root);
f = fullfile(tc.TestData.root, 'mats', 'sub-02.mat');
L = load(f);
L.y(3, 2) = NaN;
save(f, '-struct', 'L');
tc.verifyError(@() bcx_convert_onesubmat(tc.TestData.p), 'bcx_convert_onesubmat:partialNaN');
end
