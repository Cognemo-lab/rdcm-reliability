function tests = test_bcx_input_fixes
%% test_bcx_input_fixes — input, setup and resume fixes of 0.1.0 (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Release-gate fixes of 0.1.0
(review rows of sitting 01):
  - read_table refuses a table whose rows have different field counts,
    naming the row, also when the total count fits (a short row next to a
    long one); a quoted header name holding the delimiter is named as such
  - bcx_convert_tsv with a names file: a first row of exactly 1..R is a
    header, dropped with one warning; a header that differs from the names
    file is warned; files mixing BIDS entities other than sub- / ses- are
    warned; the short-series warning is logged
  - bcx_define_roisets: an absolute roi_list / network_labels path is read as
    given; a .csv list with a numeric first column is read as text; a header
    line is skipped with a warning; list names absent from the data are
    reported apart from the diagnosed-out ROIs
  - bcx_convert_xcpd: the survey counts partly-NaN runs after drop_rois; a
    series longer than its motion file is warned and counted
  - bcx_convert_conn: a kept weight below 1 is warned; no project file is
    logged; a multi-column ROI ([mean, pc1, pc2], as CONN stores it) gives
    its column 1, the warning counts ROIs, and CONN_x.Setup.extractSVD is
    warned; a mapped id the pattern does not match whole is refused
  - bcx_convert_onesubmat: a char or vector TR is refused
  - bcx_diagnose_input: per problem ROI the number of subjects (no ids);
    near-constant columns warned, not dropped; subject_ids must equal
    Yall{i}.subj; the empty-cell message names no id at verbose 1
  - bcx_extract_subid's warning names no id
  - bcx_path_guard leaves a flip outside a compat/matlablt* folder alone
  - bcx_build_grid runs without params.log
  - bcx_setup: a root other than set_params.m's with outputs under the
    other root is refused; colliding ROI-set labels are refused; the run
    length's min / median / max are stored, and the QC report (needs TAPAS)
    uses the minimum when runs differ in length
  - bcx_run: an override outside the allowlist is refused by name; an
    allowed one passes
  - resume (needs TAPAS): a loaded cell of another subject is estimated
    again with a warning, run_id unchanged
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
tc.applyFixture(matlab.unittest.fixtures.PathFixture(fileparts(fileparts(here))));
tc.applyFixture(matlab.unittest.fixtures.PathFixture(here));
tc.TestData.has_tapas = exist('tapas_rdcm_estimate', 'file') == 2;
end

function setup(tc)
tc.TestData.root = tempname;
mkdir(tc.TestData.root);
tc.TestData.p = bcx_test_fixtures('params', tc.TestData.root);
tc.TestData.old_path = path;
end

function teardown(tc)
path(tc.TestData.old_path);
clear('set_params', 'set_params_pipeline');
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

%% --- Tables (R70, R72, R71, R74, R75, R73) -------------------------------

function test_ragged_table_refused_naming_row(tc)
% rows of 3, 2 and 4 fields under a 3-name header: 9 values = 3 x 3, which
% the old fast path accepted with values shifted between columns
f = fullfile(tc.TestData.root, 'ragged.csv');
write_lines(f, {'a,b,c', '1,2,3', '4,5', '6,7,8,9'});
ME = get_error(@() bcx_convert_common('read_table', f, 'bcx_convert_tsv', 'file 1 of 1'));
tc.verifyEqual(ME.identifier, 'bcx_convert_tsv:nonNumeric');
tc.verifyTrue(contains(ME.message, 'data row 2 has 2 fields; the first row has 3'));
% a well-formed table is read as before
write_lines(f, {'a,b,c', '1,2,3', '4,5,6'});
[y, names] = bcx_convert_common('read_table', f, 'bcx_convert_tsv', 'file 1 of 1');
tc.verifyEqual(y, [1 2 3; 4 5 6]);
tc.verifyEqual(names, {'a', 'b', 'c'});
end

function test_quoted_header_message_names_header(tc)
f = fullfile(tc.TestData.root, 'quoted.csv');
write_lines(f, {'"L, Insula",b,c', '1,2,3'});
ME = get_error(@() bcx_convert_common('read_table', f, 'bcx_convert_tsv', 'file 1 of 1'));
tc.verifyEqual(ME.identifier, 'bcx_convert_tsv:nonNumeric');
tc.verifyTrue(contains(ME.message, 'header row has 4'));
tc.verifyTrue(contains(ME.message, 'quoted name'));
end

function test_numeric_header_with_names_file_dropped(tc)
[p, Y] = numeric_header_tables(tc);
data = tc.verifyWarning(@() bcx_convert_tsv(p), 'bcx_convert_tsv:numericHeader');
tc.verifyEqual(size(data.Yall{1}.y, 1), size(Y{1}, 1), 'no fake first volume');
for k = 1:numel(Y)
    tc.verifyEqual(data.Yall{k}.y, Y{k}, 'AbsTol', 1e-12);
end
tc.verifyTrue(contains(fileread(p.log.log_file), 'WARNING: bcx_convert_tsv: in 2 of 2 file(s) the first row is 1, 2, ..., 4'));
end

function test_header_differs_from_names_file_warned(tc)
d = fullfile(tc.TestData.root, 'tsv');
mkdir(d);
Y = randn(120, 3);
for s = 1:2
    bcx_test_fixtures('write_table', fullfile(d, sprintf('sub-%02d_timeseries.tsv', s)), ...
        {'B', 'A', 'C'}, Y, sprintf('\t'));
end
write_lines(fullfile(tc.TestData.root, 'names.txt'), {'A', 'B', 'C'});
p = tc.TestData.p;
p.input.dir = 'tsv';
p.input.roi_names_file = 'names.txt';
data = tc.verifyWarning(@() bcx_convert_tsv(p), 'bcx_convert_tsv:headerDiffers');
tc.verifyEqual(data.all_roi_names, {'A', 'B', 'C'});     % the names file wins, as before
tc.verifyEqual(data.Yall{1}.y, Y, 'AbsTol', 1e-12);
tc.verifyTrue(contains(fileread(p.log.log_file), '2 of 2 file(s) have a header that differs'));
end

function test_cpac_mean_header_not_counted(tc)
bcx_test_fixtures('cpac', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'cpac';
p.input.pattern = '*.1D';
p.input.roi_names_file = 'cpac_rois.txt';
evalc('lastwarn('''');');
bcx_convert_tsv(p);
[~, wid] = lastwarn;
tc.verifyNotEqual(wid, 'bcx_convert_tsv:headerDiffers');
end

function test_mixed_bids_entities_warned(tc)
bcx_test_fixtures('tsv', tc.TestData.root);
d = fullfile(tc.TestData.root, 'tsv');
movefile(fullfile(d, 'sub-03_task-rest_atlas-Synth10_timeseries.tsv'), ...
    fullfile(d, 'sub-03_task-nback_atlas-Synth10_timeseries.tsv'));
movefile(fullfile(d, 'sub-03_task-rest_atlas-Synth10_timeseries.json'), ...
    fullfile(d, 'sub-03_task-nback_atlas-Synth10_timeseries.json'));
p = tc.TestData.p;
p.input.dir = 'tsv';
tc.verifyWarning(@() bcx_convert_tsv(p), 'bcx_convert_tsv:mixedEntities');
log_txt = fileread(p.log.log_file);
tc.verifyTrue(contains(log_txt, 'task-: nback 1, rest 2'));
tc.verifyFalse(contains(log_txt, 'sub-: '), 'sub- values are never shown');
end

function test_short_series_logged(tc)
bcx_test_fixtures('tsv', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'tsv';
p.splithalf.min_timepoints = 100;                    % 120 volumes < 200
tc.verifyWarning(@() bcx_convert_tsv(p), 'bcx_convert_tsv:shortSeries');
tc.verifyTrue(contains(fileread(p.log.log_file), 'WARNING: bcx_convert_tsv: 3 of 3 series have fewer than 200 volumes'));
end

%% --- ROI list and labels (R96, R79, R89, R90) ----------------------------

function test_absolute_roi_list_and_labels(tc)
p = tc.TestData.p;
elsewhere = fullfile(tc.TestData.root, 'elsewhere');
mkdir(elsewhere);
write_lines(fullfile(elsewhere, 'rois.csv'), {'ROI_1', 'ROI_2', 'ROI_3'});
write_lines(fullfile(elsewhere, 'nets.csv'), {'NetA', 'NetA', 'NetB'});
p.dirs.root = fullfile(tc.TestData.root, 'project');            % does not hold them
p.filenames.roi_list = fullfile(elsewhere, 'rois.csv');
p.filenames.network_labels = fullfile(elsewhere, 'nets.csv');
p.roi_subsets_preset = struct('label', {'whole_brain'}, 'roi_names', {'all'});
out = evalc('rs = bcx_define_roisets(p, {''ROI_1'', ''ROI_2'', ''ROI_3''});');
tc.verifyEqual(rs(1).roi_names, {'ROI_1', 'ROI_2', 'ROI_3'});
tc.verifyFalse(contains(out, 'network_labels file not found'));
end

function test_numeric_roi_list_read_as_text(tc)
p = tc.TestData.p;
write_lines(fullfile(tc.TestData.root, 'rois.csv'), {'1', '2', '3'});
p.filenames.roi_list = 'rois.csv';
p.roi_subsets_preset = struct('label', {'whole_brain'}, 'roi_names', {'all'});
evalc('rs = bcx_define_roisets(p, {''1'', ''2'', ''3''}, {''1'', ''2'', ''3''});');
tc.verifyEqual(rs(1).roi_names, {'1', '2', '3'});
end

function test_roi_list_header_line_skipped(tc)
p = tc.TestData.p;
write_lines(fullfile(tc.TestData.root, 'rois.csv'), {'roi_name,network', 'ROI_1,A', '"ROI_2",B', 'ROI_3,B'});
p.filenames.roi_list = 'rois.csv';
p.filenames.roi_subsets = 'roi_subsets.mat';
p.roi_subsets_preset = struct('label', {'whole_brain'}, 'roi_names', {'all'});
names = {'ROI_1', 'ROI_2', 'ROI_3'};
rs = tc.verifyWarning(@() quiet(@() bcx_define_roisets(p, names, names)), ...
    'bcx_define_roisets:roiListHeader');
tc.verifyEqual(rs(1).roi_names, names);
S = load(fullfile(p.dirs.output, 'roi_subsets.mat'));
tc.verifyEqual(S.all_roi_names, names);
tc.verifyEmpty(S.excluded_roi_names, 'the header is not "excluded by diagnosis"');
tc.verifyTrue(contains(fileread(p.log.log_file), 'read as a header line and skipped'));
end

function test_absent_list_names_reported_apart(tc)
p = tc.TestData.p;
write_lines(fullfile(tc.TestData.root, 'rois.csv'), {'ROI_1', 'ROI_2', 'ROI_typo', 'ROI_3'});
p.filenames.roi_list = 'rois.csv';
p.filenames.roi_subsets = 'roi_subsets.mat';
p.roi_subsets_preset = struct('label', {'whole_brain'}, 'roi_names', {'all'});
out = evalc('rs = bcx_define_roisets(p, {''ROI_1'', ''ROI_3''}, {''ROI_1'', ''ROI_2'', ''ROI_3''});');
tc.verifyEqual(rs(1).roi_names, {'ROI_1', 'ROI_3'});
S = load(fullfile(p.dirs.output, 'roi_subsets.mat'));
tc.verifyEqual(S.excluded_roi_names, {'ROI_2'});
tc.verifyEqual(S.absent_roi_names, {'ROI_typo'});
tc.verifyTrue(contains(out, '1 ROI name(s) in params.filenames.roi_list are not in the data'));
tc.verifyTrue(contains(out, '1 ROI(s) excluded by data diagnosis'));
end

%% --- XCP-D (R76, R77) ----------------------------------------------------

function test_xcpd_survey_partial_after_drop(tc)
truth = bcx_test_fixtures('xcpd', tc.TestData.root, struct('partialnan_sub', 2));
p = xcpd_params(tc);
p.input.survey = true;
s = bcx_convert_xcpd(p);
tc.verifyEqual(s.partial_nan_runs, 1);
p.input.drop_rois = truth.names(6);                  % the partly-NaN parcel
s = bcx_convert_xcpd(p);
tc.verifyEqual(s.partial_nan_runs, 0, 'counted after drop_rois, as the conversion checks');
tc.verifyEqual(s.partial_nan_runs_before_drop, 1);
p.input.survey = false;
data = bcx_convert_xcpd(p);                          % and the conversion passes
tc.verifyEqual(numel(data.Yall), 3);
end

function test_xcpd_series_longer_than_motion(tc)
bcx_test_fixtures('xcpd', tc.TestData.root);
f = dir(fullfile(tc.TestData.root, 'xcp_d', 'sub-02', 'func', '*_motion.tsv'));
mf = fullfile(f(1).folder, f(1).name);
L = strsplit(strtrim(fileread(mf)), newline);
write_lines(mf, L(1:end-10));                        % 10 motion rows short
p = xcpd_params(tc);
data = tc.verifyWarning(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:motionShorter');
tc.verifyEqual(numel(data.Yall), 3, 'warned, not excluded');
tc.verifyTrue(contains(fileread(p.log.log_file), '1 of 3 run(s) have MORE volumes than their motion file'));
p.input.survey = true;
s = bcx_convert_xcpd(p);
tc.verifyEqual(s.longer_than_motion_runs, 1);
end

%% --- CONN (R80, R81, R82, R84) -------------------------------------------

function test_conn_fractional_weights_warned(tc)
bcx_test_fixtures('conn', tc.TestData.root);
f = fullfile(tc.TestData.root, 'conn_synth', 'results', 'preprocessing', 'ROI_Subject002_Condition001.mat');
S = load(f);
S.conditionweights{1}(1:5) = 0.5;                    % a tapered block edge
save(f, '-struct', 'S');
p = conn_params(tc);
data = tc.verifyWarning(@() bcx_convert_conn(p), 'bcx_convert_conn:fractionalWeights');
tc.verifyEqual(size(data.Yall{2}.y, 1), 60, 'kept unscaled, as before');
tc.verifyTrue(contains(fileread(p.log.log_file), 'in 1 of 3 subject(s) some kept volumes have a condition weight between 0 and 1'));
end

function test_conn_no_project_file_logged(tc)
bcx_test_fixtures('conn', tc.TestData.root);
delete(fullfile(tc.TestData.root, 'conn_synth.mat'));
p = conn_params(tc);
bcx_convert_conn(p);
tc.verifyTrue(contains(fileread(p.log.log_file), ...
    'no project file (params.input.project_file, or <dir>.mat next to the folder)'));
tc.verifyTrue(contains(fileread(p.log.log_file), '6 entries kept as ROIs, 0 without an <atlas>.<label> name'));
end

function test_conn_multicolumn_counts_rois(tc)
bcx_test_fixtures('conn', tc.TestData.root, struct('multicol', true));
p = conn_params(tc);
tc.verifyWarning(@() bcx_convert_conn(p), 'bcx_convert_conn:multiColumnROI');
tc.verifyTrue(contains(fileread(p.log.log_file), '1 ROI(s) had several columns (CONN dimensions > 1; 3 series over 3 subject(s))'));
end

function test_conn_multicolumn_takes_mean_column(tc)
% A ROI stored as CONN does it with dimensions = 3: [mean, pc1, pc2]. The
% converter keeps column 1, the ROI mean (before: the mean of all three).
bcx_test_fixtures('conn', tc.TestData.root);
pdir = fullfile(tc.TestData.root, 'conn_synth', 'results', 'preprocessing');
rng(11);
m = randn(120, 1); pc = randn(120, 2);
for s = 1:3
    f = fullfile(pdir, sprintf('ROI_Subject%03d_Condition001.mat', s));
    S = load(f);
    S.data{4} = [m + s, pc];                         % names{4} = atlas.Region01
    save(f, '-struct', 'S');
end
p = conn_params(tc);
data = tc.verifyWarning(@() bcx_convert_conn(p), 'bcx_convert_conn:multiColumnROI');
for s = 1:3
    tc.verifyEqual(data.Yall{s}.y(:, 1), m(1:60) + s, 'AbsTol', 1e-12);   % condition 1: volumes 1-60
end
log_txt = fileread(p.log.log_file);
tc.verifyTrue(contains(log_txt, '1 ROI(s) had several columns'));
tc.verifyTrue(contains(log_txt, 'their first column (CONN''s ROI mean) was used'));
tc.verifyFalse(contains(log_txt, 'svdFirstColumn') || contains(log_txt, 'first SVD component of'));
end

function test_conn_extract_svd_warned(tc)
bcx_test_fixtures('conn', tc.TestData.root, struct('multicol', true));
pf = fullfile(tc.TestData.root, 'conn_synth.mat');
S = load(pf);
S.CONN_x.Setup.extractSVD = true;
save(pf, '-struct', 'S');
p = conn_params(tc);
tc.verifyWarning(@() bcx_convert_conn(p), 'bcx_convert_conn:svdFirstColumn');
tc.verifyTrue(contains(fileread(p.log.log_file), ...
    'column 1 of the 1 multi-column ROI(s) is the first SVD component'));
end

function test_conn_mapped_ids_must_match_pattern(tc)
bcx_test_fixtures('conn', tc.TestData.root);
write_lines(fullfile(tc.TestData.root, 'map.csv'), ...
    {'Subject001,ctrl_01', 'Subject002,ctrl_02', 'Subject003,pat_03'});
p = conn_params(tc);
p.input.subject_map = 'map.csv';
ME = get_error(@() bcx_convert_conn(p));
tc.verifyEqual(ME.identifier, 'bcx_convert_conn:mapIdPattern');
tc.verifyTrue(contains(ME.message, '3 of 3 subject id(s)'));
tc.verifyFalse(contains(ME.message, 'ctrl_01'), 'no id at verbose 1');
p.sub_id_pattern = '[A-Za-z0-9_]+';
data = bcx_convert_conn(p);
tc.verifyEqual(data.subject_ids, {'ctrl_01', 'ctrl_02', 'pat_03'});
tc.verifyEqual(bcx_subject_id('ctrl_01', p), 'ctrl_01', 'the export keeps the whole id');
end

%% --- onesubmat (R83) -----------------------------------------------------

function test_onesubmat_tr_must_be_positive_number(tc)
bcx_test_fixtures('onesubmat', tc.TestData.root);
p = tc.TestData.p;
p.input.dir = 'mats';
p.input.var_tr = 'tr';
data = bcx_convert_onesubmat(p);
tc.verifyEqual(data.Yall{1}.dt, 0.8);
f = fullfile(tc.TestData.root, 'mats', 'sub-02.mat');
for bad = {'0.8', [0.8 0.8], [], -0.8}
    S = load(f);
    S.tr = bad{1};
    save(f, '-struct', 'S');
    tc.verifyError(@() bcx_convert_onesubmat(p), 'bcx_convert_onesubmat:badTR');
end
end

%% --- diagnose (R86, R87, R88) and ids (R85) ------------------------------

function test_diagnose_counts_per_problem_roi(tc)
p = tc.TestData.p;
p.rdcm.dt = 0.72;
data = make_data(3, 4);
data.Yall{1}.y(:, 2) = 0;                            % ROI_2 flagged by 2 subjects
data.Yall{3}.y(:, 2) = NaN;
data.Yall{2}.y(:, 4) = 5;                            % ROI_4 constant in 1
evalc('bcx_test_fixtures(''diagnose'', data, p);');
log_txt = fileread(p.log.log_file);
tc.verifyTrue(contains(log_txt, 'Problem ROIs (subjects flagging each, of 3): ROI_2 2, ROI_4 1'));
tc.verifyFalse(contains(log_txt, 'sub-0'), 'no subject id at verbose 1');
tc.verifyTrue(contains(log_txt, 'TR'));
tc.verifyTrue(contains(log_txt, '0.72 s TR'), 'the TR in full');
end

function test_diagnose_near_constant_warned_not_dropped(tc)
p = tc.TestData.p;
p.rdcm.dt = 0.72;
data = make_data(3, 4);
data.Yall{2}.y(:, 3) = 1 + 1e-9 * randn(size(data.Yall{2}.y, 1), 1);
out = tc.verifyWarning(@() quiet(@() bcx_test_fixtures('diagnose', data, p)), ...
    'bcx_diagnose_input:nearConstant');
tc.verifyEqual(numel(out.all_roi_names), 4, 'not excluded');
tc.verifyTrue(contains(fileread(p.log.log_file), 'ROI_3 (1 subjects)'));
end

function test_diagnose_subject_ids_must_match(tc)
p = tc.TestData.p;
p.rdcm.dt = 0.72;
data = make_data(3, 4);
data.subject_ids{2} = 'sub-99';
tc.verifyError(@() bcx_test_fixtures('diagnose', data, p), 'bcx_diagnose_input:subjectIdMismatch');
data = make_data(3, 4);
data.Yall{2} = [];
ME = get_error(@() bcx_test_fixtures('diagnose', data, p));
tc.verifyEqual(ME.identifier, 'bcx_diagnose_input:emptyCell');
tc.verifyFalse(contains(ME.message, 'sub-02'), 'no id at verbose 1');
p.verbose = 2;
ME = get_error(@() bcx_test_fixtures('diagnose', data, p));
tc.verifyTrue(contains(ME.message, 'sub-02'));
end

function test_nomatch_warning_names_no_id(tc)
ws = warning('off', 'bcx_extract_subid:noMatch');
c = onCleanup(@() warning(ws));
lastwarn('');
v = bcx_extract_subid('ctrlXYZ_task-rest.tsv', 'sub-[0-9]+');
tc.verifyEqual(v, 'ctrlXYZ');
msg = lastwarn;
tc.verifyFalse(contains(msg, 'ctrlXYZ'));
clear c
end

%% --- path guard (R94), build_grid (R93) ----------------------------------

function test_path_guard_leaves_other_folders_alone(tc)
mine = fullfile(tc.TestData.root, 'mytoolbox');
mkdir(mine);
marker = fullfile(tc.TestData.root, 'called.txt');
write_lines(fullfile(mine, 'flip.m'), { ...
    'function x = flip(x, varargin)', ...
    sprintf('fid = fopen(''%s'', ''w''); fclose(fid);', marker), ...
    'end'});
addpath(mine);
tc.assertEqual(fileparts(which('flip')), mine);
notes = tc.verifyWarningFree(@() bcx_path_guard());
tc.verifyEmpty(notes);
tc.verifyFalse(isfile(marker), 'a non-compat flip is never called');
tc.verifyTrue(ismember(mine, strsplit(path, pathsep)));
end

function test_build_grid_without_log(tc)
p = tc.TestData.p;
p = rmfield(p, 'log');
p.filenames.grid_mat = 'grid.mat';
p.rdcm.est_method = 1;
data = make_data(2, 3);
rs = struct('label', 'whole_brain', 'roi_names', {{'ROI_1', 'ROI_2', 'ROI_3'}});
grid = quiet(@() bcx_build_grid(p, data, rs));
tc.verifyEqual(grid.N_jobs, 2);
end

%% --- setup (R66, R91, R69) -----------------------------------------------

function test_setup_root_mismatch_refused(tc)
root = tc.TestData.root;
other = tempname;                                    % a sibling, not inside root
mkdir(other);
tc.addTeardown(@() rmdir(other, 's'));
lines = setup_lines(other);                          % set_params.m names another root
write_lines(fullfile(root, 'set_params.m'), lines);
write_lines(fullfile(root, 'rois.csv'), arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false));
clear('set_params');
ME = get_error(@() quiet(@() bcx_setup(root)));
tc.verifyEqual(ME.identifier, 'bcx_setup:rootMismatch');
tc.verifyFalse(isfolder(fullfile(other, 'bcx-output')), 'nothing written under the other root');
end

function test_setup_same_root_unchanged_and_lengths_stored(tc)
out_dir = make_setup(tc.TestData.root);
S = load(fullfile(out_dir, 'bcx_params.mat'));
dm = S.params.data_meta;
tc.verifyEqual(dm.N_timepoints, 200);
tc.verifyEqual([dm.N_timepoints_min dm.N_timepoints_median dm.N_timepoints_max], [200 200 200]);
end

function test_setup_refuses_colliding_labels(tc)
root = tc.TestData.root;
lines = setup_lines(root);
lines = strrep(lines, ...
    'params.roi_subsets_preset = struct(''label'', {''whole_brain''}, ''roi_names'', {''all''});', ...
    'params.roi_subsets_preset = struct(''label'', {''DMN 1'', ''DMN1''}, ''roi_names'', {''all'', {''ROI_1'', ''ROI_2''}});');
write_lines(fullfile(root, 'set_params.m'), lines);
write_lines(fullfile(root, 'rois.csv'), arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false));
clear('set_params');
ME = get_error(@() quiet(@() bcx_setup(root)));
tc.verifyEqual(ME.identifier, 'bcx_setup:roiSetFileCollision');
tc.verifyFalse(isfile(fullfile(root, 'bcx-output', 'bcx_grid.mat')));
tc.verifyFalse(isfile(fullfile(root, 'bcx-output', 'bcx_params.mat')));
end

function test_unequal_lengths_in_qc_report(tc)
% Runs of unequal length: setup stores min / median / max and the QC
% report's acquisition context uses the minimum.
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
root = tc.TestData.root;
write_lines(fullfile(root, 'unequal_convert.m'), { ...
    'function data = unequal_convert(params)', ...
    'data = bcx_smoke_convert(params);', ...
    'data.Yall{2}.y = data.Yall{2}.y(1:150, :);', ...
    'end'});
lines = strrep(setup_lines(root), '''bcx_smoke_convert''', '''unequal_convert''');
write_lines(fullfile(root, 'set_params.m'), lines);
write_lines(fullfile(root, 'rois.csv'), arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false));
clear('set_params', 'unequal_convert');
quiet(@() bcx_setup(root));
out_dir = fullfile(root, 'bcx-output');
S = load(fullfile(out_dir, 'bcx_params.mat'));
dm = S.params.data_meta;
tc.verifyEqual([dm.N_timepoints dm.N_timepoints_min dm.N_timepoints_median dm.N_timepoints_max], ...
    [200 150 200 200]);
quiet(@() bcx_run(out_dir));
g = load(fullfile(out_dir, 'bcx_grid.mat'), 'grid');
rep = fileread(fullfile(out_dir, 'export', sprintf('qc_report_%s.txt', g.grid.run_id)));
tc.verifyTrue(contains(rep, 'N_timepoints     : min 150  (5.0 min), median 200, max 200'));
tc.verifyTrue(contains(rep, 'Obs-to-param, per-region regression (per split-half, shortest run) : 12.50'));
end

%% --- run override allowlist (R68) -----------------------------------------

function test_override_outside_allowlist_refused(tc)
out_dir = make_setup(tc.TestData.root);
cases = { ...
    'params.qc.icc_c_fail = 0.5;',            'params.qc.icc_c_fail'; ...
    'params.sub_id_pattern = ''sub-[0-9]'';', 'params.sub_id_pattern'; ...
    'params.input.ses_in_id = true;',         'params.input.ses_in_id'; ...
    'params.newthing = 1;',                   'params.newthing (added)'};
for k = 1:size(cases, 1)
    write_override(out_dir, cases(k, 1));
    ME = run_error(out_dir);
    tc.verifyEqual(ME.identifier, 'bcx_run:overrideNotAllowed', cases{k, 1});
    tc.verifyTrue(contains(ME.message, cases{k, 2}), cases{k, 1});
end
end

function test_override_allowlist_passes(tc)
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
out_dir = make_setup(tc.TestData.root);
write_override(out_dir, {'params.verbose = 1;', 'params.log_mode = ''file'';', ...
    'params.report.skip_plots = true;', 'params.report.pdf_dpi = 100;', ...
    'params.filenames.network_labels = '''';'});
evalc('bcx_run(out_dir)');
tc.verifyTrue(isfolder(fullfile(out_dir, 'export')));
end

%% --- resume cell check (R92) ----------------------------------------------

function test_resume_cell_of_other_subject_reestimated(tc)
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
out_dir = make_setup(tc.TestData.root);
evalc('bcx_run(out_dir)');
g = load(fullfile(out_dir, 'bcx_grid.mat'), 'grid');
c1 = fullfile(out_dir, 'cells', 'rs1_sub01.mat');
c2 = fullfile(out_dir, 'cells', 'rs1_sub02.mat');
right = load(c2, 'EC_out');
copyfile(c1, c2);                                    % subject 1's fit under subject 2's token
[~, results] = evalc('bcx_run(out_dir)');
plog = fileread(fullfile(out_dir, 'logs', sprintf('pipeline_%s.log', g.grid.run_id)));
tc.verifyTrue(contains(plog, ['WARNING [rs1_sub02]: cells/rs1_sub02.mat was fitted for ' ...
    'another job (another subject); estimating it again.']));
tc.verifyFalse(contains(plog, 'WARNING [rs1_sub01]'));
again = load(c2, 'EC_out');
tc.verifyEqual(again.EC_out.subj, right.EC_out.subj);
tc.verifyEqual(again.EC_out.A, right.EC_out.A, 'AbsTol', 1e-12);
tc.verifyEqual(results.grid{1, 2}.subj, right.EC_out.subj);
g2 = load(fullfile(out_dir, 'bcx_grid.mat'), 'grid');
tc.verifyEqual(g2.grid.run_id, g.grid.run_id, 'run_id unchanged');
end

%% ===================================================================
%  HELPERS
%% ===================================================================

function [p, Y] = numeric_header_tables(tc)
% Two tables whose header is the ROI numbers 1..4, plus a names file.
d = fullfile(tc.TestData.root, 'num');
mkdir(d);
Y = {randn(120, 4), randn(120, 4)};
for s = 1:2
    bcx_test_fixtures('write_table', fullfile(d, sprintf('sub-%02d_timeseries.tsv', s)), ...
        {'1', '2', '3', '4'}, Y{s}, sprintf('\t'));
end
write_lines(fullfile(tc.TestData.root, 'names.txt'), {'R1', 'R2', 'R3', 'R4'});
p = tc.TestData.p;
p.input.dir = 'num';
p.input.roi_names_file = 'names.txt';
end

function p = xcpd_params(tc)
p = tc.TestData.p;
p.input.dir = 'xcp_d';
p.input.atlas = 'Synth10';
end

function p = conn_params(tc)
p = tc.TestData.p;
p.input.dir = 'conn_synth';
end

function data = make_data(N, R)
names = arrayfun(@(r) sprintf('ROI_%d', r), 1:R, 'UniformOutput', false);
data.Yall = cell(1, N);
data.subject_ids = cell(1, N);
for i = 1:N
    id = sprintf('sub-%02d', i);
    data.Yall{i} = struct('y', randn(100, R), 'dt', 0.72, 'name', {names}, 'subj', id);
    data.subject_ids{i} = id;
end
data.all_roi_names = names;
end

function lines = setup_lines(root)
% set_params.m for a scripted bcx_setup on bcx_smoke_convert's synthetic data
% (3 subjects x 6 ROIs x 200 volumes); no TAPAS needed for the setup itself.
lines = { ...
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
    'end'};
end

function out_dir = make_setup(root)
write_lines(fullfile(root, 'rois.csv'), arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false));
write_lines(fullfile(root, 'set_params.m'), setup_lines(root));
clear('set_params');
evalc('bcx_setup(root)');
rmpath(root);
out_dir = fullfile(root, 'bcx-output');
end

function write_override(out_dir, body)
write_lines(fullfile(out_dir, 'set_params_pipeline.m'), ...
    [{'function params = set_params_pipeline(params)'}, body(:)', {'end'}]);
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

function varargout = quiet(fn) %#ok<INUSD> used inside evalc
% fn() with its console output captured (and dropped).
[~, varargout{1:nargout}] = evalc('fn()');
end

function ME = get_error(fn)
ME = [];
try
    fn();
catch ME
end
if isempty(ME)
    ME = MException('test:noError', 'no error');
end
end

function write_lines(path_, lines)
fid = fopen(path_, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);
end
