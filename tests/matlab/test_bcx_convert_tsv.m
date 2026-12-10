function tests = test_bcx_convert_tsv
%% test_bcx_convert_tsv — bcx_convert_tsv on synthetic tables (matlab.unittest)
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
tc.TestData.p = bcx_test_fixtures('params', tc.TestData.root);
end

function teardown(tc)
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

%% --- reading -----------------------------------------------------------

function test_tsv_contract_ids_tr_values(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'tsv';
data = bcx_convert_tsv(p);
tc.verifyEmpty(bcx_test_fixtures('contract', data, 3, 10));
tc.verifyEqual(data.subject_ids, truth.ids);
tc.verifyEqual(data.all_roi_names, truth.names);
for i = 1:3
    tc.verifyEqual(data.Yall{i}.y, truth.Y{i});
    tc.verifyEqual(data.Yall{i}.dt, 0.8);
end
tc.verifyEqual(data.params_used.sub_id_pattern, 'sub-[A-Za-z0-9]+');
d = bcx_test_fixtures('diagnose', data, p);
tc.verifyEqual(numel(d.Yall), 3);
tc.verifyEqual(numel(d.all_roi_names), 10);
end

function test_csv(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root, struct('ext', '.csv'));
p = tc.TestData.p;
p.input.dir = 'tsv';
p.input.pattern = '*.csv';
data = bcx_convert_tsv(p);
tc.verifyEqual(data.Yall{2}.y, truth.Y{2});
tc.verifyEqual(data.all_roi_names, truth.names);
end

function test_cpac_1d_with_names_file(tc)
truth = bcx_test_fixtures('cpac', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'cpac';
p.input.pattern = '*.1D';
p.input.roi_names_file = 'cpac_rois.txt';
data = bcx_convert_tsv(p);
tc.verifyEmpty(bcx_test_fixtures('contract', data, 3, 10));
tc.verifyEqual(data.all_roi_names, truth.names);
tc.verifyEqual(data.Yall{3}.y, truth.Y{3});
tc.verifyEqual(data.Yall{1}.dt, 0.8);              % no sidecar: params.rdcm.dt
bcx_test_fixtures('diagnose', data, p);
end

function test_cpac_1d_comment_header(tc)
bcx_test_fixtures('cpac', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'cpac';
p.input.pattern = '*.1D';
data = bcx_convert_tsv(p);
tc.verifyEqual(data.all_roi_names{1}, 'Mean_1');
tc.verifyEqual(data.all_roi_names{10}, 'Mean_10');
end

function test_columns_aligned_by_name(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
f = fullfile(tc.TestData.root, 'tsv', 'sub-02_task-rest_atlas-Synth10_timeseries.tsv');
cols = [10 1 9 2 8 3 7 4 6 5];
bcx_test_fixtures('write_table', f, truth.names(cols), truth.Y{2}(:, cols), sprintf('\t'));
p = tc.TestData.p;
p.input.dir = 'tsv';
data = bcx_convert_tsv(p);
tc.verifyEqual(data.all_roi_names, truth.names);
tc.verifyEqual(data.Yall{2}.y, truth.Y{2});
end

function test_names_file_order_wins(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
f = fullfile(tc.TestData.root, 'names.txt');
fid = fopen(f, 'w'); fprintf(fid, '%s\n', truth.names{:}); fclose(fid);
p = tc.TestData.p;
p.input.dir = 'tsv';
p.input.roi_names_file = 'names.txt';
data = bcx_convert_tsv(p);
tc.verifyEqual(data.all_roi_names, truth.names);
tc.verifyEqual(data.Yall{1}.y, truth.Y{1});
end

function test_na_all_nan_column_passes_and_diagnose_drops_it(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
Y = truth.Y{1};
Y(:, 4) = NaN;
bcx_test_fixtures('write_table', fullfile(tc.TestData.root, 'tsv', ...
    'sub-01_task-rest_atlas-Synth10_timeseries.tsv'), truth.names, Y, sprintf('\t'));
p = tc.TestData.p;
p.input.dir = 'tsv';
data = bcx_convert_tsv(p);
tc.verifyTrue(all(isnan(data.Yall{1}.y(:, 4))));
d = bcx_test_fixtures('diagnose', data, p);
tc.verifyEqual(numel(d.all_roi_names), 9);
tc.verifyFalse(ismember(truth.names{4}, d.all_roi_names));
end

function test_ses_in_id(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
d = fullfile(tc.TestData.root, 'tsv');
movefile(fullfile(d, 'sub-01_task-rest_atlas-Synth10_timeseries.tsv'), ...
         fullfile(d, 'sub-01_ses-02_task-rest_atlas-Synth10_timeseries.tsv'));
movefile(fullfile(d, 'sub-01_task-rest_atlas-Synth10_timeseries.json'), ...
         fullfile(d, 'sub-01_ses-02_task-rest_atlas-Synth10_timeseries.json'));
bcx_test_fixtures('write_table', fullfile(d, 'sub-01_ses-01_task-rest_atlas-Synth10_timeseries.tsv'), ...
    truth.names, truth.Y{1}, sprintf('\t'));
p = tc.TestData.p;
p.input.dir = 'tsv';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:duplicateSubject');
p.input.ses_in_id = true;
data = bcx_convert_tsv(p);
tc.verifyEqual(data.subject_ids, {'sub-01_ses-01', 'sub-01_ses-02', 'sub-02', 'sub-03'});
end

function test_no_subject_id_at_verbose_1(tc)
bcx_test_fixtures('tsv', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'tsv';
p.log_mode = 'both';
out = evalc('bcx_convert_tsv(p);');
tc.verifyFalse(contains(out, 'sub-0'));
tc.verifyFalse(contains(fileread(p.log.log_file), 'sub-0'));
end

%% --- failures, one error id each ------------------------------------

function test_error_no_files_and_no_folder(tc)
bcx_test_fixtures('tsv', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'tsv';
p.input.pattern = '*.nothing';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:noFiles');
p.input.dir = 'no_such_folder';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:noFolder');
end

function test_error_no_header(tc)
d = fullfile(tc.TestData.root, 'tsv');
mkdir(d);
writematrix(randn(60, 4), fullfile(d, 'sub-01_timeseries.tsv'), 'FileType', 'text', 'Delimiter', '\t');
p = tc.TestData.p;
p.input.dir = 'tsv';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:noHeader');
end

function test_error_names_file_count(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
f = fullfile(tc.TestData.root, 'names.txt');
fid = fopen(f, 'w'); fprintf(fid, '%s\n', truth.names{1:9}); fclose(fid);
p = tc.TestData.p;
p.input.dir = 'tsv';
p.input.roi_names_file = 'names.txt';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:namesFileCount');
end

function test_error_non_numeric(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
f = fullfile(tc.TestData.root, 'tsv', 'sub-02_task-rest_atlas-Synth10_timeseries.tsv');
bcx_test_fixtures('write_table', f, truth.names, truth.Y{2}, sprintf('\t'));
txt = fileread(f);
lines = strsplit(txt, newline);
fields = strsplit(lines{6}, sprintf('\t'));
fields{3} = 'abc';
lines{6} = strjoin(fields, sprintf('\t'));
fid = fopen(f, 'w'); fprintf(fid, '%s', strjoin(lines, newline)); fclose(fid);
p = tc.TestData.p;
p.input.dir = 'tsv';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:nonNumeric');
end

function test_error_duplicate_roi_names(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
names = truth.names;
names{2} = names{1};
bcx_test_fixtures('write_table', fullfile(tc.TestData.root, 'tsv', ...
    'sub-01_task-rest_atlas-Synth10_timeseries.tsv'), names, truth.Y{1}, sprintf('\t'));
p = tc.TestData.p;
p.input.dir = 'tsv';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:duplicateROINames');
end

function test_error_roi_name_mismatch(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
names = truth.names;
names{5} = 'Other_parcel';
bcx_test_fixtures('write_table', fullfile(tc.TestData.root, 'tsv', ...
    'sub-03_task-rest_atlas-Synth10_timeseries.tsv'), names, truth.Y{3}, sprintf('\t'));
p = tc.TestData.p;
p.input.dir = 'tsv';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:roiNameMismatch');
end

function test_error_partial_nan(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
Y = truth.Y{2};
Y(5:7, 3) = NaN;
bcx_test_fixtures('write_table', fullfile(tc.TestData.root, 'tsv', ...
    'sub-02_task-rest_atlas-Synth10_timeseries.tsv'), truth.names, Y, sprintf('\t'));
p = tc.TestData.p;
p.input.dir = 'tsv';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:partialNaN');
end

function test_error_duplicate_subject(tc)
truth = bcx_test_fixtures('tsv', tc.TestData.root);
bcx_test_fixtures('write_table', fullfile(tc.TestData.root, 'tsv', ...
    'sub-01_task-other_atlas-Synth10_timeseries.tsv'), truth.names, truth.Y{1}, sprintf('\t'));
p = tc.TestData.p;
p.input.dir = 'tsv';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:duplicateSubject');
p.input.pattern = '*_task-rest_*_timeseries.tsv';
data = bcx_convert_tsv(p);
tc.verifyEqual(numel(data.Yall), 3);
end

function test_error_no_subject_id(tc)
bcx_test_fixtures('tsv', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'tsv';
p.sub_id_pattern = 'participant[0-9]+';
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:noSubjectId');
end

function test_error_tr(tc)
bcx_test_fixtures('tsv', tc.TestData.root, struct('no_json', true));
p = tc.TestData.p;
p.input.dir = 'tsv';
p.rdcm.dt = 0;
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:noTR');
% sidecars at 0.8 s, params at 2 s
d = fullfile(tc.TestData.root, 'tsv');
for s = 1:3
    fid = fopen(fullfile(d, sprintf('sub-%02d_task-rest_atlas-Synth10_timeseries.json', s)), 'w');
    fprintf(fid, '{"RepetitionTime": 0.8}');
    fclose(fid);
end
p.rdcm.dt = 2;
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:trParams');
% one sidecar at 2 s: the files disagree
fid = fopen(fullfile(d, 'sub-02_task-rest_atlas-Synth10_timeseries.json'), 'w');
fprintf(fid, '{"RepetitionTime": 2.0}');
fclose(fid);
p.rdcm.dt = 0.8;
tc.verifyError(@() bcx_convert_tsv(p), 'bcx_convert_tsv:trMismatch');
end

function test_warning_short_series(tc)
bcx_test_fixtures('tsv', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'tsv';
p.splithalf.min_timepoints = 100;
tc.verifyWarning(@() bcx_convert_tsv(p), 'bcx_convert_tsv:shortSeries');
end
