function tests = test_bcx_convert_xcpd_cohort
%% test_bcx_convert_xcpd_cohort — bcx_convert_xcpd on a two-session XCP-D 0.10-style tree (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Every fixture is synthetic,
written under tempname by bcx_test_fixtures('xcpd_ses'): 4 subjects x 2
sessions x 20 parcels, 120-160 volumes, sidecars without a numeric TR, a
.ptseries.nii twin per run carrying the TR, one CuBIDS-style variant run.
Covers the acq filter, the subject list, the TR order (CIFTI twin, the 1.0 s
guard), the empty-parcel policy, the length floor, the survey, the
provenance record, FC equivalence and pairing of the two session cohorts.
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
p.input.atlas = '4S20Parcels';
p.input.acq = '800';
p.input.ses = '1';
tc.TestData.p = p;
end

function teardown(tc)
for d = {tc.TestData.root, fullfile(tc.TestData.root, 'bcx-output')}
    if ismember(d{1}, strsplit(path, pathsep)), rmpath(d{1}); end
end
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

function txt = logtext(p)
txt = fileread(p.log.log_file);
end

%% --- cohorts and ids -------------------------------------------------------

function test_ids_carry_no_session(tc)
truth = bcx_test_fixtures('xcpd_ses', tc.TestData.root);
data = bcx_convert_xcpd(tc.TestData.p);
tc.verifyEqual(data.subject_ids, {'sub-01', 'sub-02', 'sub-03', 'sub-04'});
tc.verifyFalse(any(contains(data.subject_ids, 'ses')));
tc.verifyEmpty(bcx_test_fixtures('contract', data, 4, 20));
tc.verifyEqual(data.all_roi_names, truth.names);
for s = 1:4
    tc.verifyEqual(data.Yall{s}.y, truth.Y{1, s});
end
end

function test_each_session_one_cohort_and_pairing(tc)
% Pipeline 2 pairs the two cohorts by subject_id (interface 1): the ids of
% the two session cohorts must be the same set of strings.
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
p = tc.TestData.p;
d1 = bcx_convert_xcpd(p);
p.input.ses = '2';
d2 = bcx_convert_xcpd(p);
tc.verifyEqual(numel(d1.Yall), 4);
tc.verifyEqual(numel(d2.Yall), 4);
tc.verifyEqual(sort(d1.subject_ids), sort(d2.subject_ids));
tc.verifyEqual(size(d2.Yall{1}.y, 1), 160);
end

function test_both_sessions_duplicate_error_names_ses(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
p = tc.TestData.p;
p.input.ses = '';
try
    bcx_convert_xcpd(p);
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_convert_xcpd:duplicateSubject');
    tc.verifyTrue(contains(ME.message, 'set params.input.ses (one session per run folder)'));
    tc.verifyTrue(contains(ME.message, '8 files for 4 ids'));
end
end

%% --- acq filter --------------------------------------------------------------

function test_acq_exact_variants_and_missing_acq(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('noacq_run', true));
p = tc.TestData.p;
data = bcx_convert_xcpd(p);                          % acq-800 only
tc.verifyEqual(data.subject_ids, {'sub-01', 'sub-02', 'sub-03', 'sub-04'});
p.input.acq_variants = 'include';                    % + acq-800VARIANT*
data = bcx_convert_xcpd(p);
tc.verifyEqual(data.subject_ids, {'sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05'});
p.input.acq = '';                                    % any, and no acq at all
data = bcx_convert_xcpd(p);
tc.verifyEqual(numel(data.Yall), 6);
p.input.acq = '80';                                  % exact: no prefix match
p.input.acq_variants = 'exclude';
try
    bcx_convert_xcpd(p);
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_convert_xcpd:noFiles');
    tc.verifyTrue(contains(ME.message, '(none), 800, 800VARIANTNumVolumes'));
end
p.input.acq_variants = 'sometimes';
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:badOption');
end

%% --- subject list --------------------------------------------------------------

function test_subject_list_counts_no_ids(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('list', true));
p = tc.TestData.p;
p.input.subject_list = 'subjects.txt';
data = bcx_convert_xcpd(p);
tc.verifyEqual(data.subject_ids, {'sub-01', 'sub-02', 'sub-03'});
tc.verifyTrue(contains(logtext(p), ['subject list: 3 listed subject(s) found, 1 listed ' ...
    'with no matching file, 1 file(s) left out (not listed)']));
tc.verifyEmpty(regexp(logtext(p), 'sub-\d', 'once'));    % no ids at verbose 1
r = data.converter_record;
tc.verifyEqual([r.subject_list.listed, r.subject_list.found, r.subject_list.missing, ...
    r.subject_list.files_not_listed], [4 3 1 1]);
tc.verifyEqual(r.runs.excluded.not_listed, 1);
% absolute path, and the other session: the same list, sub-04 still left out
p.input.subject_list = fullfile(tc.TestData.root, 'subjects.txt');
p.input.ses = '2';
data = bcx_convert_xcpd(p);
tc.verifyEqual(numel(data.Yall), 3);
end

function test_subject_list_errors(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
p = tc.TestData.p;
p.input.subject_list = 'nope.txt';
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noSubjectList');
fid = fopen(fullfile(tc.TestData.root, 'empty.txt'), 'w');
fprintf(fid, '# only a comment\n\n   \n');
fclose(fid);
p.input.subject_list = 'empty.txt';
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:emptySubjectList');
fid = fopen(fullfile(tc.TestData.root, 'other.txt'), 'w');
fprintf(fid, 'sub-77\n');
fclose(fid);
p.input.subject_list = 'other.txt';
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noListedFiles');
end

%% --- TR ----------------------------------------------------------------------

function test_tr_from_cifti_twin(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('ms', true));   % 800 x 10^-3
data = bcx_convert_xcpd(tc.TestData.p);
tc.verifyEqual(data.Yall{1}.dt, 0.8, 'AbsTol', 1e-12);
tc.verifyTrue(contains(logtext(tc.TestData.p), 'the CIFTI twin 4,'));
tc.verifyEqual(data.converter_record.tr.sources.cifti_twin, 4);
end

function test_tr_twin_checked_against_params(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('step', 0.9));
tc.verifyError(@() bcx_convert_xcpd(tc.TestData.p), 'bcx_convert_xcpd:trParams');
end

function test_tr_sidecar_and_twin_must_agree(tc)
root = tc.TestData.root;
bcx_test_fixtures('xcpd_ses', fullfile(root, 'agree'), struct('sidecar_tr', 0.8));
p = tc.TestData.p;
p.input.dir = fullfile(root, 'agree', 'xcp_d');
data = bcx_convert_xcpd(p);
tc.verifyEqual(data.converter_record.tr.sources.sidecar_checked_against_twin, 4);
tc.verifyTrue(contains(logtext(p), 'series sidecar 4 (checked against the CIFTI twin in 4)'));
bcx_test_fixtures('xcpd_ses', fullfile(root, 'differ'), struct('sidecar_tr', 0.8, 'step_run', [2 1 0.9]));
p.input.dir = fullfile(root, 'differ', 'xcp_d');
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:trSources');
end

function test_tr_one_twin_differs(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('step_run', [3 1 0.9]));
tc.verifyError(@() bcx_convert_xcpd(tc.TestData.p), 'bcx_convert_xcpd:trMismatch');
end

function test_tr_no_twin_falls_to_params_or_errors(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('no_twin', true));
p = tc.TestData.p;
data = bcx_convert_xcpd(p);                          % (d) params.rdcm.dt
tc.verifyEqual(data.Yall{1}.dt, 0.8);
tc.verifyEqual(data.converter_record.tr.sources.params_rdcm_dt, 4);
p.input.require_source_tr = true;
try
    bcx_convert_xcpd(p);
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_convert_xcpd:noSourceTR');
    tc.verifyTrue(contains(ME.message, '4 of 4 run(s)'));
end
p.input.require_source_tr = false;
p.rdcm.dt = 0;
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noTR');
end

function test_twin_unknown_unit_warns_once(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('unit', 'HERTZ'));
data = tc.verifyWarning(@() bcx_convert_xcpd(tc.TestData.p), 'bcx_convert_xcpd:ciftiNoStep');
tc.verifyEqual(data.Yall{1}.dt, 0.8);                 % falls to params.rdcm.dt
tc.verifyEqual(count(logtext(tc.TestData.p), 'give no series step'), 1);
tc.verifyTrue(contains(logtext(tc.TestData.p), '4 of 4 CIFTI twin(s)'));
tc.verifyTrue(contains(logtext(tc.TestData.p), 'series unit HERTZ: 4'));
end

function test_one_second_placeholder(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('step', 1.0));
p = tc.TestData.p;                                   % params.rdcm.dt = 0.8
try
    bcx_convert_xcpd(p);
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_convert_xcpd:trParams');
    tc.verifyTrue(contains(ME.message, '1.0 s is a common placeholder TR written by some pipelines'));
end
p.rdcm.dt = [];                                       % unset: a warning
data = tc.verifyWarning(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:placeholderTR');
tc.verifyEqual(data.Yall{1}.dt, 1);
p.rdcm.dt = 1;                                        % set to 1.0: no warning
tc.verifyWarningFree(@() bcx_convert_xcpd(p));
end

%% --- empty parcels ---------------------------------------------------------

function test_empty_parcel_policies(tc)
truth = bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('empty', true));
p = tc.TestData.p;
% keep (today): every run passes; diagnose's exclude_ROI drops both parcels
data = bcx_convert_xcpd(p);
tc.verifyEqual([numel(data.Yall), numel(data.all_roi_names)], [4 20]);
d = bcx_test_fixtures('diagnose', data, p);
tc.verifyEqual([numel(d.Yall), numel(d.all_roi_names)], [4 18]);
% exclude_run alone: 3 runs out, 20 parcels kept
p.input.empty_parcels = 'exclude_run';
data = bcx_convert_xcpd(p);
tc.verifyEqual([numel(data.Yall), numel(data.all_roi_names)], [1 20]);
tc.verifyEqual(data.subject_ids, {'sub-04'});
r = data.converter_record;
tc.verifyEqual(r.runs.excluded.empty_parcel, 3);
per = [r.empty_parcels.excluded_runs_per_parcel{:}];
tc.verifyEqual({per.parcel}, {truth.empty_parcel, truth.empty_parcel2});
tc.verifyEqual([per.runs], [3 1]);
% drop_rois + exclude_run: 1 run out, 19 parcels; nothing left for diagnose
p.input.drop_rois = {truth.empty_parcel};
data = bcx_convert_xcpd(p);
tc.verifyEqual([numel(data.Yall), numel(data.all_roi_names)], [3 19]);
tc.verifyFalse(ismember(truth.empty_parcel, data.all_roi_names));
tc.verifyEqual(data.subject_ids, {'sub-01', 'sub-02', 'sub-04'});
per = [data.converter_record.empty_parcels.excluded_runs_per_parcel{:}];
tc.verifyEqual({per.parcel}, {truth.empty_parcel2});
d = bcx_test_fixtures('diagnose', data, p);
tc.verifyEmpty(d.ROIs.ROIs_problem.name);
tc.verifyEqual([numel(d.Yall), numel(d.all_roi_names)], [3 19]);
% the survey's per-parcel counts match
p.input.survey = true;
s = bcx_convert_xcpd(p);
tc.verifyEqual({s.empty.by_parcel.parcel}, {truth.empty_parcel, truth.empty_parcel2});
tc.verifyEqual([s.empty.by_parcel.runs], [3 1]);
tc.verifyEqual([s.empty.runs_by_n_empty.n_empty; s.empty.runs_by_n_empty.runs], [1 2; 2 1]);
tc.verifyEqual(s.excluded.exclude_run_alone, 3);
tc.verifyEqual(s.excluded.drop_rois_and_exclude_run, 1);
tc.verifyEqual(s.kept_under_settings, 3);
end

function test_drop_rois_unknown_name(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
p = tc.TestData.p;
p.input.drop_rois = {'Cerebellum_1', 'No_Such_Parcel'};
try
    bcx_convert_xcpd(p);
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_convert_xcpd:unknownDropROI');
    tc.verifyTrue(contains(ME.message, '"No_Such_Parcel"'));
end
p.input.drop_rois = 'Cerebellum_1';                  % a char is one name
data = bcx_convert_xcpd(p);
tc.verifyEqual(numel(data.all_roi_names), 19);
end

%% --- length floor -----------------------------------------------------------

function test_min_volumes_excludes_and_counts(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root);     % ses-1: 120 130 140 160
p = tc.TestData.p;
data = bcx_convert_xcpd(p);                          % default []: all kept
tc.verifyEqual(numel(data.Yall), 4);
tc.verifyTrue(contains(logtext(p), ['volumes per run (4 kept): min 120, median 135, max 160; ' ...
    '120: 1 run(s), 130: 1 run(s), 140: 1 run(s), 160: 1 run(s)']));
p.input.min_volumes = 135;
data = bcx_convert_xcpd(p);
tc.verifyEqual(data.subject_ids, {'sub-03', 'sub-04'});
tc.verifyEqual(data.converter_record.runs.excluded.length_floor, 2);
tc.verifyEqual(data.converter_record.min_volumes.floor, 135);
p.input.min_volumes = 'splithalf';
p.splithalf.min_timepoints = 62;                     % floor 124
data = bcx_convert_xcpd(p);
tc.verifyEqual(data.subject_ids, {'sub-02', 'sub-03', 'sub-04'});
p.input.min_volumes = 200;
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noRunsLeft');
p.input.min_volumes = 'long';
tc.verifyError(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:badOption');
end

%% --- survey -------------------------------------------------------------------

function test_survey_counts_only(tc)
bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('empty', true));
p = tc.TestData.p;
p.input.ses = '';
p.input.acq = '';
p.input.survey = true;
p.input.min_volumes = 135;
s = bcx_convert_xcpd(p);
tc.verifyFalse(isfield(s, 'Yall'));
tc.verifyEqual(s.runs_found, 9);
tc.verifyEqual({s.acq_seen.acq}, {'800', '800VARIANTNumVolumes'});
tc.verifyEqual([s.acq_seen.runs], [8 1]);
tc.verifyEqual(s.tr.values, 0.8);
tc.verifyEqual(s.tr.runs, 9);
tc.verifyEqual(s.tr.sources.cifti_twin, 9);
tc.verifyEqual([s.parcels.per_run.parcels, s.parcels.per_run.runs], [20 9]);
tc.verifyEqual([s.volumes.min, s.volumes.median, s.volumes.max], [120 140 160]);
tc.verifyEqual(s.ids_with_several_runs, 4);
tc.verifyEqual(s.excluded.length_floor, 4);           % 120, 130, 125 (ses-1), 130 (ses-2)
tc.verifyEqual(s.excluded.under_settings, 4);         % keep + floor 135
tc.verifyEqual(s.kept_under_settings, 5);
txt = strjoin(s.lines, newline);
tc.verifyTrue(contains(txt, 'acq values among the matching runs (acq filter aside): 800 8, 800VARIANTNumVolumes 1'));
tc.verifyEmpty(regexp(txt, 'sub-\d', 'once'));
tc.verifyEmpty(regexp(logtext(p), 'sub-\d', 'once'));
end

%% --- provenance record --------------------------------------------------------

function test_record_fields_and_json_has_no_path(tc)
truth = bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('empty', true, 'list', true));
p = tc.TestData.p;
p.input.subject_list = 'subjects.txt';
p.input.drop_rois = {truth.empty_parcel};
p.input.empty_parcels = 'exclude_run';
p.input.min_volumes = 'splithalf';
data = bcx_convert_xcpd(p);
r = data.converter_record;
tc.verifyEqual(r.converter, 'bcx_convert_xcpd');
tc.verifyEqual(r.version, bcx_version());
tc.verifyTrue(~isempty(regexp(r.code_commit, '^[0-9a-f]{40}$', 'once')) || strcmp(r.code_commit, 'unavailable'));
tc.verifyEqual(r.source.generated_by, 'xcp_d');
tc.verifyEqual(r.source.generated_by_version, '0.10.0');
tc.verifyEqual(r.source.git_commit, '');              % tempname is not a checkout
tc.verifyEqual(r.selection.atlas, '4S20Parcels');
tc.verifyEqual(r.selection.acq, '800');
tc.verifyEqual(r.tr.value, 0.8);
tc.verifyEqual(r.parcels.drop_rois, {truth.empty_parcel});
tc.verifyEqual(r.parcels.converted, 19);
tc.verifyEqual(r.empty_parcels.policy, 'exclude_run');
tc.verifyEqual(r.min_volumes.setting, 'splithalf');
tc.verifyEqual(r.min_volumes.floor, 50);
tc.verifyEqual(r.runs.matched, 4);
tc.verifyEqual(r.runs.converted, 2);                   % sub-04 not listed, sub-03 empty
tc.verifyEqual([r.runs.excluded.not_listed, r.runs.excluded.empty_parcel, ...
    r.runs.excluded.length_floor], [1 1 0]);
js = jsonencode(r);
tc.verifyEmpty(regexp(js, 'sub-\d', 'once'));
tc.verifyEmpty(slash_values(jsondecode(js), ''));
end

function bad = slash_values(v, where)
% Every string value with a '/', except the file pattern.
bad = {};
if isstruct(v)
    for i = 1:numel(v)
        f = fieldnames(v);
        for k = 1:numel(f)
            bad = [bad, slash_values(v(i).(f{k}), [where '.' f{k}])]; %#ok<AGROW>
        end
    end
elseif iscell(v)
    for i = 1:numel(v), bad = [bad, slash_values(v{i}, where)]; end %#ok<AGROW>
elseif (ischar(v) || isstring(v)) && contains(v, '/') && ~strcmp(where, '.selection.pattern')
    bad = {where};
end
end

function test_record_source_git_commit(tc)
[st, ~] = system('git --version');
tc.assumeEqual(st, 0, 'git is not available');
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
x = fullfile(tc.TestData.root, 'xcp_d');
[st, out] = system(sprintf(['git -C "%s" init -q && git -C "%s" -c user.name=t -c user.email=t@t ' ...
    'commit -q --allow-empty -m synthetic && git -C "%s" rev-parse HEAD'], x, x, x));
tc.assumeEqual(st, 0, out);
data = bcx_convert_xcpd(tc.TestData.p);
tc.verifyEqual(data.converter_record.source.git_commit, strtrim(out));
end

function test_record_source_git_commit_not_from_enclosing_repo(tc)
% An XCP-D folder that is a plain subfolder of a larger repository: not that
% repository's commit.
[st, ~] = system('git --version');
tc.assumeEqual(st, 0, 'git is not available');
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
r = tc.TestData.root;
[st, out] = system(sprintf(['git -C "%s" init -q && git -C "%s" -c user.name=t -c user.email=t@t ' ...
    'commit -q --allow-empty -m synthetic'], r, r));
tc.assumeEqual(st, 0, out);
data = bcx_convert_xcpd(tc.TestData.p);
tc.verifyEqual(data.converter_record.source.git_commit, '');
end

function test_setup_writes_converter_record(tc)
root = tc.TestData.root;
truth = bcx_test_fixtures('xcpd_ses', root, struct('empty', true));
write_set_params(root, {'params.convert_input_fn = ''bcx_convert_xcpd'';', ...
    'params.input.dir = ''xcp_d'';', 'params.input.atlas = ''4S20Parcels'';', ...
    'params.input.ses = ''1'';', 'params.input.acq = ''800'';', ...
    sprintf('params.input.drop_rois = {''%s''};', truth.empty_parcel), ...
    'params.input.empty_parcels = ''exclude_run'';'});
evalc('bcx_setup(root)');
f = fullfile(root, 'bcx-output', 'converter_record.json');
tc.verifyTrue(isfile(f));
r = jsondecode(fileread(f));
tc.verifyEqual([r.final.n_runs, r.final.n_parcels], [3 19]);
tc.verifyEqual([r.final.runs_dropped_by_diagnose, r.final.parcels_dropped_by_diagnose], [0 0]);
tc.verifyEqual(r.final.diagnose_ROIs, 'exclude_ROI');
tc.verifyEqual(r.version, bcx_version());
tc.verifyEmpty(slash_values(r, ''));
tc.verifyEmpty(regexp(fileread(f), 'sub-\d', 'once'));
end

function test_setup_record_cannot_write(tc)
% A folder where converter_record.json should go: fopen fails, and setup
% says which file, not "Invalid file identifier".
root = tc.TestData.root;
truth = bcx_test_fixtures('xcpd_ses', root, struct('empty', true));
write_set_params(root, {'params.convert_input_fn = ''bcx_convert_xcpd'';', ...
    'params.input.dir = ''xcp_d'';', 'params.input.atlas = ''4S20Parcels'';', ...
    'params.input.ses = ''1'';', 'params.input.acq = ''800'';', ...
    sprintf('params.input.drop_rois = {''%s''};', truth.empty_parcel), ...
    'params.input.empty_parcels = ''exclude_run'';'});
mkdir(fullfile(root, 'bcx-output', 'converter_record.json'));
try
    evalc('bcx_setup(root)');
    tc.verifyFail('no error');
catch ME
    tc.verifyEqual(ME.identifier, 'bcx_setup:cannotWrite');
    tc.verifyTrue(contains(ME.message, 'converter_record.json'), 'the message names the file');
end
end

function test_no_network_labels_warns(tc)
% Parcel names that are not all Schaefer-style and no dseg.tsv: nothing to
% write. The warning fires, and a file from an earlier run is left as it is
% (and named in the warning).
bcx_test_fixtures('xcpd_ses', tc.TestData.root);
p = tc.TestData.p;
p.input.write_network_labels = true;
p.filenames.network_labels = 'networks.csv';
f = fullfile(tc.TestData.root, 'networks.csv');
tc.verifyWarning(@() bcx_convert_xcpd(p), 'bcx_convert_xcpd:noNetworkLabels');
tc.verifyFalse(isfile(f));
fid = fopen(f, 'w');
fprintf(fid, 'Stale\n');
fclose(fid);
ws = warning('off', 'bcx_convert_xcpd:noNetworkLabels');
restore = onCleanup(@() warning(ws));
lastwarn('');
bcx_convert_xcpd(p);
[msg, id] = lastwarn;
tc.verifyEqual(id, 'bcx_convert_xcpd:noNetworkLabels');
tc.verifyTrue(contains(msg, 'left unchanged'));
tc.verifyEqual(fileread(f), sprintf('Stale\n'));
end

function test_setup_refuses_survey(tc)
root = tc.TestData.root;
bcx_test_fixtures('xcpd_ses', root);
write_set_params(root, {'params.convert_input_fn = ''bcx_convert_xcpd'';', ...
    'params.input.dir = ''xcp_d'';', 'params.input.atlas = ''4S20Parcels'';', ...
    'params.input.ses = ''1'';', 'params.input.survey = true;'});
tc.verifyError(@() evalc(sprintf('bcx_setup(''%s'')', root)), 'bcx_setup:survey');
end

function write_set_params(root, input_lines)
fid = fopen(fullfile(root, 'set_params.m'), 'w');
fprintf(fid, '%s\n', ...
    'function params = set_params()', ...
    sprintf('params.dirs.root = ''%s'';', root), ...
    'params.filenames.roi_list = '''';', ...
    'params.filenames.network_labels = '''';', ...
    input_lines{:}, ...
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
    'params.log_mode = ''file'';', ...
    'end');
fclose(fid);
end

%% --- FC equivalence ---------------------------------------------------------

function test_fc_equals_corr_of_the_tsv(tc)
% Pearson FC of each converted run (bcx_fc_single) equals corr of the TSV
% read directly, after drop_rois.
truth = bcx_test_fixtures('xcpd_ses', tc.TestData.root, struct('empty', true));
p = tc.TestData.p;
p.input.drop_rois = {truth.empty_parcel};
p.input.empty_parcels = 'exclude_run';
data = bcx_convert_xcpd(p);
for i = 1:numel(data.Yall)
    s = str2double(regexprep(data.subject_ids{i}, '^sub-', ''));
    f = truth.files{1, s};
    hdr = strsplit(strtrim(fgetl_first(f)), sprintf('\t'));
    raw = readmatrix(f, 'FileType', 'text', 'Delimiter', '\t', 'NumHeaderLines', 1, ...
        'TreatAsMissing', 'n/a');
    [~, idx] = ismember(data.all_roi_names, hdr);
    fc = bcx_fc_single(data.Yall{i}, p);
    tc.verifyLessThan(max(abs(fc.FC(:) - reshape(pearson(raw(:, idx)), [], 1))), 1e-12);
end
end

function R = pearson(X)
% corr (Statistics Toolbox) when present, else the same formula by hand:
% either way not corrcoef, which bcx_fc_single uses.
if exist('corr', 'file') == 2
    R = corr(X);
else
    Z = (X - mean(X, 1)) ./ std(X, 0, 1);
    R = (Z' * Z) / (size(X, 1) - 1);
end
end

function line = fgetl_first(f)
fid = fopen(f, 'r');
line = fgetl(fid);
fclose(fid);
end
