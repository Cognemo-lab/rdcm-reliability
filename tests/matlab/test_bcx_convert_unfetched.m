function tests = test_bcx_convert_unfetched
%% test_bcx_convert_unfetched — the converters on files listed but not fetched (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). A DataLad / git-annex clone
lists a file whose content has not been fetched as a symlink into
.git/annex/objects/ that points at nothing, or (unlocked mode) as a small
pointer file whose text starts with /annex/objects/. Both are made here by
hand on the synthetic fixtures of bcx_test_fixtures (no DataLad, no data):
bcx_convert_common('unfetched'), the shared notFetched error of the four
converters, and the counts of the XCP-D survey. The symlink cases are
skipped on Windows, where git-annex uses pointer files.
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
p.verbose = 2;                       % the error lists the files at verbose >= 2
p.log_mode = 'file';
tc.TestData.p = p;
end

function teardown(tc)
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

%% --- making a file unfetched ---------------------------------------------------

function dangle(tc, f)
% f becomes a symlink to an annex object that is not there (locked mode).
tc.assumeFalse(ispc, 'git-annex on Windows uses pointer files, not symlinks');
delete(f);
target = '../../.git/annex/objects/Xk/7q/SHA256E-s4096--0f0f.tsv/SHA256E-s4096--0f0f.tsv';
[st, out] = system(sprintf('ln -s "%s" "%s"', target, f));
tc.assertEqual(st, 0, out);
end

function pointer(f)
% f becomes a git-annex pointer file (unlocked / adjusted mode).
fid = fopen(f, 'w');
fprintf(fid, '/annex/objects/SHA256E-s4096--0f0f.tsv\n');
fclose(fid);
end

function msg = not_fetched(tc, fn, tag)
% The notFetched error of fn, its message (no absolute temp path in it).
msg = '';
try
    fn();
    tc.verifyFail('no error');
catch e
    tc.verifyEqual(e.identifier, [tag ':notFetched'], e.message);
    msg = e.message;
end
tc.verifyFalse(contains(msg, tc.TestData.root), 'the message names files relative to the input folder');
tc.verifyTrue(contains(msg, 'run `datalad get` on them (or on the folder) and run again'));
end

function p = xcpd_params(tc)
p = tc.TestData.p;
p.input.dir = 'xcp_d';
p.input.atlas = 'Synth10';
end

function p = ses_params(tc)
p = tc.TestData.p;
p.input.dir = 'xcp_d';
p.input.atlas = '4S20Parcels';
p.input.acq = '800';
p.input.ses = '1';
end

function f = ses_run(tc, sub, what)
% A file of sub's ses-1 run in the xcpd_ses tree.
fdir = fullfile(tc.TestData.root, 'xcp_d', sprintf('sub-%02d', sub), 'ses-1', 'func');
base = sprintf('sub-%02d_ses-1_task-rest_acq-800', sub);
switch what
    case 'series', f = fullfile(fdir, [base '_space-fsLR_seg-4S20Parcels_stat-mean_timeseries.tsv']);
    case 'motion', f = fullfile(fdir, [base '_motion.tsv']);
    case 'twin',   f = fullfile(fdir, [base '_space-fsLR_seg-4S20Parcels_den-91k_stat-mean_timeseries.ptseries.nii']);
end
end

function r = rel(tc, f)
% f relative to the xcp_d folder, as the message writes it.
r = strrep(extractAfter(f, [fullfile(tc.TestData.root, 'xcp_d') filesep]), '\', '/');
end

%% --- the helper ------------------------------------------------------------------

function test_helper_pointer_and_normal_files(tc)
d = tc.TestData.root;
ptr = fullfile(d, 'ptr.tsv');      pointer(ptr);
small = fullfile(d, 'small.tsv');  bcx_test_fixtures('write_table', small, {'a', 'b'}, [1 2; 3 4], sprintf('\t'));
large = fullfile(d, 'large.tsv');  bcx_test_fixtures('write_table', large, {'a', 'b'}, rand(100, 2), sprintf('\t'));
big_ptr = fullfile(d, 'big.txt');  % starts like a pointer, but 1 KB or more: content
fid = fopen(big_ptr, 'w'); fprintf(fid, '/annex/objects/x\n%s\n', repmat('1', 1, 1100)); fclose(fid);
missing = fullfile(d, 'missing.tsv');
[bad, n_listed] = bcx_convert_common('unfetched', {small, ptr, large, '', big_ptr, missing, d});
tc.verifyEqual(bad, {ptr});
tc.verifyEqual(n_listed, 4);
tc.verifyEqual(bcx_convert_common('unfetched', {small, large}), cell(1, 0));
end

function test_helper_dangling_symlink(tc)
d = tc.TestData.root;
link = fullfile(d, 'link.tsv');
bcx_test_fixtures('write_table', link, {'a'}, 1, sprintf('\t'));
dangle(tc, link);
good = fullfile(d, 'good.tsv');
bcx_test_fixtures('write_table', good, {'a'}, 1, sprintf('\t'));
[st, out] = system(sprintf('ln -s good.tsv "%s"', fullfile(d, 'goodlink.tsv')));
tc.assertEqual(st, 0, out);
% dir lists the dangling link (so the converters meet it); isfile does not
tc.verifyNotEmpty(dir(link));
tc.verifyFalse(isfile(link));
[bad, n_listed] = bcx_convert_common('unfetched', {link, good, fullfile(d, 'goodlink.tsv'), fullfile(d, 'none.tsv')});
tc.verifyEqual(bad, {link});
tc.verifyEqual(n_listed, 3);
end

function test_error_lists_at_most_ten(tc)
d = fullfile(tc.TestData.root, 'many');
mkdir(d);
f = arrayfun(@(k) fullfile(d, sprintf('f%02d.tsv', k)), 1:12, 'UniformOutput', false);
cellfun(@pointer, f);
msg = not_fetched(tc, @() bcx_convert_common('require_fetched', tc.TestData.p, 'bcx_convert_tsv', ...
    f, tc.TestData.root), 'bcx_convert_tsv');
tc.verifyTrue(contains(msg, '12 of the 12 file(s) this conversion reads have no content'));
tc.verifyTrue(contains(msg, 'many/f10.tsv'));
tc.verifyFalse(contains(msg, 'many/f11.tsv'));
tc.verifyTrue(contains(msg, '(and 2 more)'));
end

%% --- XCP-D -------------------------------------------------------------------------

function test_xcpd_unfetched_series(tc)
bcx_test_fixtures('xcpd', tc.TestData.root, struct('dseg', true));
f = fullfile(tc.TestData.root, 'xcp_d', 'sub-02', 'func', ...
    'sub-02_task-rest_space-MNI152NLin6Asym_atlas-Synth10_stat-mean_timeseries.tsv');
dangle(tc, f);
msg = not_fetched(tc, @() bcx_convert_xcpd(xcpd_params(tc)), 'bcx_convert_xcpd');
tc.verifyTrue(contains(msg, 'bcx_convert_xcpd: 1 of the '));
tc.verifyTrue(contains(msg, ['  ' rel(tc, f)]));
end

function test_xcpd_unfetched_motion(tc)
% A pointer motion file would read as 0 volumes and pass the censoring guard.
bcx_test_fixtures('xcpd', tc.TestData.root, struct('dseg', true));
f = fullfile(tc.TestData.root, 'xcp_d', 'sub-01', 'func', 'sub-01_task-rest_motion.tsv');
pointer(f);
msg = not_fetched(tc, @() bcx_convert_xcpd(xcpd_params(tc)), 'bcx_convert_xcpd');
tc.verifyTrue(contains(msg, '1 of the '));
tc.verifyTrue(contains(msg, 'sub-01/func/sub-01_task-rest_motion.tsv'));
end

function test_xcpd_unfetched_twin_is_not_ciftiNoStep(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
f = ses_run(tc, 2, 'twin');
dangle(tc, f);
p = ses_params(tc);
msg = not_fetched(tc, @() bcx_convert_xcpd(p), 'bcx_convert_xcpd');
tc.verifyTrue(contains(msg, ['1 of the 17 file(s) this conversion reads has no content ' ...
    '(paths relative to the input folder):']));
tc.verifyTrue(contains(msg, rel(tc, f)));
p.verbose = 1;                       % file names carry subject ids
msg = not_fetched(tc, @() bcx_convert_xcpd(p), 'bcx_convert_xcpd');
tc.verifyFalse(contains(msg, 'sub-'));
tc.verifyTrue(contains(msg, 'params.verbose = 2 lists them'));
end

function test_xcpd_unfetched_atlas_dseg(tc)
bcx_test_fixtures('xcpd', tc.TestData.root, struct('dseg', true));
pointer(fullfile(tc.TestData.root, 'xcp_d', 'atlases', 'atlas-Synth10', 'atlas-Synth10_dseg.tsv'));
p = xcpd_params(tc);
msg = not_fetched(tc, @() bcx_convert_xcpd(p), 'bcx_convert_xcpd');
tc.verifyTrue(contains(msg, 'atlases/atlas-Synth10/atlas-Synth10_dseg.tsv'));
p.input.survey = true;
s = bcx_convert_xcpd(p);
tc.verifyEqual(s.unfetched.atlas, 1);
tc.verifyEqual(s.unfetched.runs_not_fully_checked, 0);
tc.verifyEqual(s.runs_read, 3);
tc.verifyTrue(startsWith(s.lines{2}, '  NOT FETCHED: 0 of 3 run(s)'));
tc.verifyTrue(contains(s.lines{2}, 'atlas 1'));
end

function test_xcpd_three_unfetched_and_survey(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
f = {ses_run(tc, 1, 'series'), ses_run(tc, 3, 'motion'), ses_run(tc, 4, 'twin')};
dangle(tc, f{1});
pointer(f{2});
dangle(tc, f{3});
p = ses_params(tc);
msg = not_fetched(tc, @() bcx_convert_xcpd(p), 'bcx_convert_xcpd');
tc.verifyTrue(contains(msg, '3 of the 17 file(s) this conversion reads have no content'));
for k = 1:3, tc.verifyTrue(contains(msg, ['  ' rel(tc, f{k})]), f{k}); end

% the survey does not stop: it counts them, and reads the runs it can
p.input.survey = true;
s = bcx_convert_xcpd(p);
u = s.unfetched;
tc.verifyEqual([u.series u.sidecar u.motion u.twin u.atlas], [1 0 1 1 0]);
tc.verifyEqual(u.runs_not_fully_checked, 3);
tc.verifyEqual(u.runs_not_read, 1);
tc.verifyEqual(s.runs_found, 4);
tc.verifyEqual(s.runs_read, 3);
tc.verifyEqual(s.tr.twin_unusable, 0);        % unfetched, not "no series step"
tc.verifyEqual(s.no_motion_file_runs, 0);     % unfetched, not missing
tc.verifyEqual(s.tr.sources.cifti_twin, 2);
tc.verifyEqual(s.tr.sources.params_rdcm_dt, 1);
tc.verifyTrue(startsWith(s.lines{2}, ['  NOT FETCHED: 3 of 4 run(s) could not be fully ' ...
    'checked (1 not read: the series has no content); files without content: series 1, ' ...
    'sidecar 0, motion 1, twin 1, atlas 0.']));
end

function test_xcpd_survey_no_run_read(tc)
bcx_test_fixtures('xcpd', tc.TestData.root);
for s = 1:3
    pointer(fullfile(tc.TestData.root, 'xcp_d', sprintf('sub-%02d', s), 'func', sprintf( ...
        'sub-%02d_task-rest_space-MNI152NLin6Asym_atlas-Synth10_stat-mean_timeseries.tsv', s)));
end
p = xcpd_params(tc);
p.input.survey = true;
s = bcx_convert_xcpd(p);
tc.verifyEqual(s.runs_read, 0);
tc.verifyEqual(s.unfetched.runs_not_read, 3);
tc.verifyEqual(s.volumes.text, 'no run read');
end

function test_xcpd_unfetched_subject_list(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('list', true));
pointer(fullfile(tc.TestData.root, 'subjects.txt'));
p = ses_params(tc);
p.input.subject_list = 'subjects.txt';
msg = not_fetched(tc, @() bcx_convert_xcpd(p), 'bcx_convert_xcpd');
tc.verifyTrue(contains(msg, '  ../subjects.txt'));
p.input.survey = true;
s = bcx_convert_xcpd(p);
tc.verifyTrue(s.unfetched.subject_list);
tc.verifyEqual(s.runs_found, 4);
tc.verifyEqual(s.lines{2}, '  NOT FETCHED: the subject list has no content: every matching run is surveyed');
end

function test_xcpd_fetched_tree_unchanged(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
p = ses_params(tc);
data = bcx_convert_xcpd(p);
tc.verifyEqual(numel(data.Yall), 4);
p.input.survey = true;
s = bcx_convert_xcpd(p);
u = s.unfetched;
tc.verifyEqual([u.series u.sidecar u.motion u.twin u.atlas u.runs_not_fully_checked], zeros(1, 6));
tc.verifyFalse(any(contains(s.lines, 'NOT FETCHED')));
end

function test_xcpd_missing_motion_keeps_warning(tc)
% A file missing entirely keeps today's behaviour.
bcx_test_fixtures('xcpd', tc.TestData.root);
delete(fullfile(tc.TestData.root, 'xcp_d', 'sub-01', 'func', 'sub-01_task-rest_motion.tsv'));
data = tc.verifyWarning(@() bcx_convert_xcpd(xcpd_params(tc)), 'bcx_convert_xcpd:noMotionFile');
tc.verifyEqual(numel(data.Yall), 3);
end

%% --- the other converters -----------------------------------------------------------

function test_tsv_unfetched_sidecar(tc)
% A pointer sidecar would read as no TR and fall back to params.rdcm.dt.
bcx_test_fixtures('tsv', tc.TestData.root);
pointer(fullfile(tc.TestData.root, 'tsv', 'sub-03_task-rest_atlas-Synth10_timeseries.json'));
p = tc.TestData.p;
p.input.dir = 'tsv';
msg = not_fetched(tc, @() bcx_convert_tsv(p), 'bcx_convert_tsv');
tc.verifyTrue(contains(msg, '1 of the 6 file(s)'));
tc.verifyTrue(contains(msg, '  sub-03_task-rest_atlas-Synth10_timeseries.json'));
end

function test_conn_unfetched_project_and_roi_file(tc)
bcx_test_fixtures('conn', tc.TestData.root);
pointer(fullfile(tc.TestData.root, 'conn_synth.mat'));
pointer(fullfile(tc.TestData.root, 'conn_synth', 'results', 'preprocessing', 'ROI_Subject002_Condition001.mat'));
p = tc.TestData.p;
p.input.dir = 'conn_synth';
msg = not_fetched(tc, @() bcx_convert_conn(p), 'bcx_convert_conn');
tc.verifyTrue(contains(msg, '2 of the 4 file(s)'));
tc.verifyTrue(contains(msg, '  ../conn_synth.mat'));
tc.verifyTrue(contains(msg, '  results/preprocessing/ROI_Subject002_Condition001.mat'));
% a condition by name needs the project file: every condition's files are named
p.input.condition = 'task';
msg = not_fetched(tc, @() bcx_convert_conn(p), 'bcx_convert_conn');
tc.verifyTrue(contains(msg, '2 of the 7 file(s)'));
end

function test_onesubmat_unfetched_mat(tc)
bcx_test_fixtures('onesubmat', tc.TestData.root);
f = fullfile(tc.TestData.root, 'mats', 'sub-02.mat');
dangle(tc, f);
p = tc.TestData.p;
p.input.dir = 'mats';
msg = not_fetched(tc, @() bcx_convert_onesubmat(p), 'bcx_convert_onesubmat');
tc.verifyTrue(contains(msg, '1 of the 3 file(s) this conversion reads has no content'));
tc.verifyTrue(contains(msg, '  sub-02.mat'));
end
