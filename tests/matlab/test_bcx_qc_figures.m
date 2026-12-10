function tests = test_bcx_qc_figures
%% test_bcx_qc_figures — QC figures, results save, manifest versions (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Covers bcx_path_guard (a
self-removing flip.m like FieldTrip's compat copy, and one that stays), the
visual-QC PDF content switch and its defaults on params without the fields,
that bcx_pipeline saves results_<run_id>.mat before the figures, the
network-labels length check in bcx_visual_qc, and the manifest's TAPAS / rDCM
and brainconnx-estimate version lines. Release-gate fixes of sitting 04:
bcx_visual_qc puts groot's DefaultFigureVisible back on return and on error
(R163); network_labels is read as text, trimmed, by one reader for setup and
the figures (R166: numeric labels, padded labels, and a text file read as the
earlier readtable read it). The rest of sitting 04: a partition with no
ICC in a subject that is not hard-gated reads NO ICC, never FAIL, in the
report, the roster, the deep-dive and the visual QC (R152), and panel 4's
Advisory A line uses the advisory's own subjects (R160); every figure,
roster, deep-dive and PDF name follows the bundle's rule (R162, R165); the
feature CSVs' ids are the bundle's (R157); report counts and wording (R153 -
R156). Synthetic data only. The tests that need a
pipeline run (all but the guard's, the label reader's and setup's) need TAPAS
on the path and are skipped without it.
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
tc.TestData.run = [];
if tc.TestData.has_tapas
    % one 6-subject run (violin needs >= 5), no figures, shared by the tests
    tc.TestData.run = make_run(tempname, true);
end
end

function teardownOnce(tc)
if ~isempty(tc.TestData.run) && isfolder(tc.TestData.run.root)
    rmdir(tc.TestData.run.root, 's');
end
end

function setup(tc)
tc.TestData.tmp = tempname;
mkdir(tc.TestData.tmp);
tc.TestData.old_path = path;           % every test may change the path
end

function teardown(tc)
close all force
path(tc.TestData.old_path);            % before the folders on it go
if isfolder(tc.TestData.tmp), rmdir(tc.TestData.tmp, 's'); end
end

%% --- A: FieldTrip compat guard -------------------------------------------

function test_guard_removes_self_removing_folder(tc)
% (the guard acts only on */compat/matlablt* folders, as FieldTrip names them)
fake = fullfile(tc.TestData.tmp, 'compat', 'matlablt2016b');
mkdir(fake);
% Like FieldTrip's compat flip.m: take its own folder off the path, then
% hand over to MATLAB's flip.
write_lines(fullfile(fake, 'flip.m'), { ...
    'function varargout = flip(varargin)', ...
    'rmpath(fileparts(mfilename(''fullpath'')));', ...
    '[varargout{1:nargout}] = feval(''flip'', varargin{:});', ...
    'end'});
addpath(fake);
tc.assertEqual(fileparts(which('flip')), fake);

p = bcx_test_fixtures('params', tc.TestData.tmp);
notes = bcx_path_guard(p);

tc.verifyTrue(startsWith(which('flip'), matlabroot));
tc.verifyFalse(ismember(fake, strsplit(path, pathsep)));
tc.verifyTrue(any(contains(notes, fake)));
tc.verifyTrue(contains(fileread(p.log.log_file), ['Path guard: removed ' fake]));
tc.verifyEmpty(bcx_path_guard(), 'a second call finds nothing left to remove');

f = figure('Visible', 'off');
ax = axes(f);
imagesc(ax, magic(4));
cb = colorbar(ax);                                   % reaches flip through flipud
tc.verifyClass(cb, 'matlab.graphics.illustration.ColorBar');
end

function test_guard_warns_when_still_shadowed(tc)
fake = fullfile(tc.TestData.tmp, 'sticky', 'compat', 'matlablt2013b');
mkdir(fake);
write_lines(fullfile(fake, 'flip.m'), { ...
    'function x = flip(x, varargin)', ...
    'end'});
addpath(fake);
tc.verifyWarning(@() bcx_path_guard(), 'bcx_path_guard:shadowed');
tc.verifyTrue(ismember(fake, strsplit(path, pathsep)), ...
    'the guard removes no path entry itself');
end

%% --- B: PDF content ------------------------------------------------------

function test_pdf_default_is_image_on_old_params(tc)
[results, params, rs] = redraw_inputs(tc);
params.report = rmfield(params.report, {'pdf_content', 'pdf_dpi'});  % as in an older run
results.params = params;
bcx_visual_qc(results, params, rs);
pdfs = qc_pdfs(params);
tc.verifyNumElements(pdfs, size(results.grid, 2));
txt = fileread(pdfs{1});
tc.verifyEmpty(strfind(txt, '/Font'), 'image pages carry no font objects');
end

function test_pdf_vector_switch(tc)
[results, params, rs] = redraw_inputs(tc);
params.report.pdf_content = 'vector';
bcx_visual_qc(results, params, rs);
pdfs = qc_pdfs(params);
tc.verifyNumElements(pdfs, size(results.grid, 2));
tc.verifyNotEmpty(strfind(fileread(pdfs{1}), '/Font'), 'vector pages keep text as text');
end

function test_pdf_content_must_be_known(tc)
[results, params, rs] = redraw_inputs(tc);
params.report.pdf_content = 'svg';
tc.verifyError(@() bcx_visual_qc(results, params, rs), 'bcx_visual_qc:badPdfContent');
end

function test_pdf_dpi_must_be_positive(tc)
[results, params, rs] = redraw_inputs(tc);
for bad = {0, -150, NaN, '150'}
    params.report.pdf_dpi = bad{1};
    tc.verifyError(@() bcx_visual_qc(results, params, rs), 'bcx_visual_qc:badPdfDpi');
end
end

%% --- C: results saved before the figures ---------------------------------

function test_results_saved_before_plotting_error(tc)
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
% A plotting step that records whether the results file exists, then fails.
fake = fullfile(tc.TestData.tmp, 'failing_plot');
mkdir(fake);
write_lines(fullfile(fake, 'bcx_plot_qc_distributions.m'), { ...
    'function bcx_plot_qc_distributions(results, params, roi_subsets) %#ok<INUSD>', ...
    'f = fullfile(params.dirs.output, sprintf(''results_%s.mat'', params.log.run_id));', ...
    'fid = fopen(fullfile(params.dirs.output, ''plot_saw_results.txt''), ''w'');', ...
    'fprintf(fid, ''%d'', isfile(f));', ...
    'fclose(fid);', ...
    'error(''test:injectedPlotFailure'', ''injected plotting failure'');', ...
    'end'});
addpath(fake);
run = make_run(fullfile(tc.TestData.tmp, 'ws'), false);
tc.verifyEqual(fileread(fullfile(run.out_dir, 'plot_saw_results.txt')), '1', ...
    'results_<run_id>.mat existed when plotting started');
tc.verifyTrue(isfile(fullfile(run.out_dir, sprintf('results_%s.mat', run.run_id))));
plog = fileread(fullfile(run.out_dir, 'logs', sprintf('pipeline_%s.log', run.run_id)));
tc.verifyTrue(contains(plog, 'bcx_plot_qc_distributions failed: injected plotting failure'));
tc.verifyLessThan(strfind(plog, 'Section 9: Save Results'), strfind(plog, 'Section 10: Reporting'));
end

%% --- D: network-labels length check --------------------------------------

function test_network_labels_one_short_skips_blocks(tc)
[results, params, rs] = redraw_inputs(tc);
params = with_labels(tc, params, 5);                 % the ROI list has 6
spy_network_sort(tc);
tc.verifyWarning(@() bcx_visual_qc(results, params, rs), ...
    'bcx_visual_qc:networkLabelsLength');
seen = getappdata(groot, 'bcx_test_net_labels');
tc.verifyNotEmpty(seen);
tc.verifyTrue(all(cellfun(@isempty, seen)), 'pages drawn without network labels');
tc.verifyNumElements(qc_pdfs(params), size(results.grid, 2));
end

function test_network_labels_right_length_draws_blocks(tc)
[results, params, rs] = redraw_inputs(tc);
params = with_labels(tc, params, 6);
spy_network_sort(tc);
tc.verifyWarningFree(@() bcx_visual_qc(results, params, rs));
seen = getappdata(groot, 'bcx_test_net_labels');
tc.verifyNotEmpty(seen);
tc.verifyTrue(all(cellfun(@numel, seen) == 6), 'every page gets its 6 labels');
end

function test_network_labels_absolute_path(tc)
% An absolute params.filenames.network_labels (as bcx_convert_xcpd writes
% it) is read as given, not joined to params.dirs.root.
[results, params, rs] = redraw_inputs(tc);
params = with_labels(tc, params, 6);
elsewhere = fullfile(tc.TestData.tmp, 'labels_elsewhere');
mkdir(elsewhere);
movefile(fullfile(tc.TestData.tmp, 'net_labels.csv'), fullfile(elsewhere, 'net_labels.csv'));
params.filenames.network_labels = fullfile(elsewhere, 'net_labels.csv');
spy_network_sort(tc);
tc.verifyWarningFree(@() bcx_visual_qc(results, params, rs));
seen = getappdata(groot, 'bcx_test_net_labels');
tc.verifyNotEmpty(seen);
tc.verifyTrue(all(cellfun(@numel, seen) == 6), 'every page gets its 6 labels');
end

function test_roi_list_absolute_with_header(tc)
% An absolute params.filenames.roi_list with a header line: read as setup
% reads it (bcx_read_roi_list), so the 6 labels still line up.
[results, params, rs] = redraw_inputs(tc);
params = with_labels(tc, params, 6);
elsewhere = fullfile(tc.TestData.tmp, 'list_elsewhere');
mkdir(elsewhere);
names = strtrim(strsplit(strtrim(fileread(fullfile(tc.TestData.tmp, 'rois.csv'))), newline));
write_lines(fullfile(elsewhere, 'rois.csv'), [{'roi_name'}, names]);
params.filenames.roi_list = fullfile(elsewhere, 'rois.csv');
spy_network_sort(tc);
tc.verifyWarning(@() bcx_visual_qc(results, params, rs), 'bcx_visual_qc:roiListHeader');
seen = getappdata(groot, 'bcx_test_net_labels');
tc.verifyNotEmpty(seen);
tc.verifyTrue(all(cellfun(@numel, seen) == 6), 'every page gets its 6 labels');
end

%% --- F: figure visibility restored (R163) ---------------------------------

function test_visual_qc_restores_figure_visible(tc)
[results, params, rs] = redraw_inputs(tc);
keep_default_figure_visible(tc);
for before = {'off', 'on'}
    set(groot, 'DefaultFigureVisible', before{1});
    bcx_visual_qc(results, params, rs);
    f = figure;
    tc.verifyEqual(char(f.Visible), before{1}, 'a new figure after the call');
    close(f);
end
end

function test_visual_qc_restores_figure_visible_on_error(tc)
[results, params, rs] = redraw_inputs(tc);
keep_default_figure_visible(tc);
broken = fullfile(tc.TestData.tmp, 'broken');   % bcx_network_sort that errors
mkdir(broken);
write_lines(fullfile(broken, 'bcx_network_sort.m'), { ...
    'function varargout = bcx_network_sort(varargin) %#ok<STOUT>', ...
    'error(''test:injected'', ''injected failure'');', ...
    'end'});
addpath(broken);
for before = {'on', 'off'}
    set(groot, 'DefaultFigureVisible', before{1});
    tc.verifyError(@() bcx_visual_qc(results, params, rs), 'test:injected');
    f = figure;
    tc.verifyEqual(char(f.Visible), before{1}, 'a new figure after the error');
    close(f);
end
end

%% --- G: network labels read as text (R166) ------------------------------

function test_label_reader_numeric_as_text(tc)
f = fullfile(tc.TestData.tmp, 'nets.csv');
write_lines(f, {'1', '2', '2', '7'});
tc.verifyEqual(read_labels(f), {'1', '2', '2', '7'});
end

function test_label_reader_padded_trimmed(tc)
f = fullfile(tc.TestData.tmp, 'nets.csv');
write_lines(f, {' DMN', 'DMN ', sprintf('\tVis'), 'Vis'});
tc.verifyEqual(read_labels(f), {'DMN', 'DMN', 'Vis', 'Vis'});
end

function test_label_reader_text_files_as_before(tc)
% Text files of labels the earlier reader (readtable, first column, strtrim)
% read: the same labels, in the same places (a first line is kept, an empty
% first field keeps its place, trailing blank lines are dropped).
files = { ...
    'plain.csv',   {'Vis', 'Vis', 'SomMot', 'Default'}; ...    % as bcx_convert_xcpd writes it
    'header.csv',  {'network', 'Vis', 'Default'}; ...
    'twocol.csv',  {'Vis,ROI_1', 'Default,ROI_2'}; ...
    'quoted.csv',  {'"Vis, left"', '"Default"'}; ...
    'empty1.csv',  {'Vis,a', ',b', 'Default,c'}; ...
    'trailing.csv',{'Vis', 'Default', '', ''}; ...
    'plain.txt',   {'Vis', 'Default'}};
for k = 1:size(files, 1)
    f = fullfile(tc.TestData.tmp, files{k, 1});
    write_lines(f, files{k, 2});
    tbl = readtable(f, 'ReadVariableNames', false, 'Delimiter', ',');
    before = reshape(strtrim(table2cell(tbl(:, 1))), 1, []);
    tc.verifyEqual(read_labels(f), before, files{k, 1});
end
end

function test_setup_reads_numeric_labels(tc)
% Setup (bcx_define_roisets) stopped with MATLAB:strtrim:InputClass.
p = bcx_test_fixtures('params', tc.TestData.tmp);
write_lines(fullfile(tc.TestData.tmp, 'rois.csv'), {'ROI_1', 'ROI_2', 'ROI_3'});
write_lines(fullfile(tc.TestData.tmp, 'nets.csv'), {'1', '2', ' 2'});
p.filenames.roi_list = 'rois.csv';
p.filenames.network_labels = 'nets.csv';
p.roi_subsets_preset = struct('label', {'whole_brain'}, 'roi_names', {'all'});
names = {'ROI_1', 'ROI_2', 'ROI_3'};
rs = tc.verifyWarningFree(@() define_quiet(p, names));
tc.verifyEqual(rs(1).roi_names, names);
end

function test_numeric_labels_draw_blocks(tc)
% The figures stopped for every subject with MATLAB:UNIQUE:InputClass.
[results, params, rs] = redraw_inputs(tc);
params = with_label_lines(tc, params, {'1', '2', '3', '1', '2', '3'});
spy_network_sort(tc);
tc.verifyWarningFree(@() bcx_visual_qc(results, params, rs));
seen = getappdata(groot, 'bcx_test_net_labels');
tc.verifyNotEmpty(seen);
tc.verifyTrue(all(cellfun(@(c) isequal(sort(unique(c(:)))', {'1', '2', '3'}), seen)), ...
    'every page gets the labels "1" .. "3" as text');
tc.verifyNumElements(qc_pdfs(params), size(results.grid, 2));
end

function test_padded_labels_one_block(tc)
[results, params, rs] = redraw_inputs(tc);
params = with_label_lines(tc, params, {' NetA', 'NetA', 'NetB', 'NetB ', 'NetA', 'NetB'});
spy_network_sort(tc);
tc.verifyWarningFree(@() bcx_visual_qc(results, params, rs));
seen = getappdata(groot, 'bcx_test_net_labels');
tc.verifyNotEmpty(seen);
tc.verifyTrue(all(cellfun(@(c) isequal(sort(unique(c(:)))', {'NetA', 'NetB'}), seen)), ...
    '" NetA" and "NetA" are one block');
end

%% --- E: toolbox versions in the manifest ---------------------------------

function test_manifest_toolbox_versions(tc)
[results, params, rs] = redraw_inputs(tc);
labels = arrayfun(@(r) r.label, rs, 'UniformOutput', false);
out = bcx_export_manifest(results.qc, labels, params, fullfile(tc.TestData.tmp, 'm1'));
[tapas_l, rdcm_l] = version_lines(out);
tc.verifyMatches(tapas_l, '^TAPAS version : \d+(\.\d+)+$');
tc.verifyMatches(rdcm_l, '^rDCM version  : v?\d+(\.\d+)*  \(\w+/CHANGELOG\.md\)$');
above = fileparts(fileparts(fileparts(which('tapas_rdcm_estimate'))));
tc.verifyFalse(contains(rdcm_l, above), 'folder name only, no path');
end

function test_manifest_names_the_version(tc)
[results, params, rs] = redraw_inputs(tc);
labels = arrayfun(@(r) r.label, rs, 'UniformOutput', false);
out = bcx_export_manifest(results.qc, labels, params, fullfile(tc.TestData.tmp, 'm3'));
txt = strsplit(fileread(out), newline);
k = find(startsWith(txt, 'Code '));
tc.verifyEqual(numel(k), 3, 'version, commit and dirty lines');
tc.verifyEqual(txt{k(1)}, ['Code version  : brainconnx-estimate ' bcx_version()]);
tc.verifyMatches(txt{k(2)}, '^Code commit   : ([0-9a-f]{40}|unavailable)$');
tc.verifyMatches(txt{k(3)}, '^Code dirty    : (yes|no|unavailable)$');
end

function test_manifest_versions_unknown_without_tapas(tc)
[results, params, rs] = redraw_inputs(tc);
rmpath(fileparts(which('tapas_rdcm_estimate')));    % teardown restores the path
if exist('tapas_get_current_version', 'file') == 2
    rmpath(fileparts(which('tapas_get_current_version')));
end
labels = arrayfun(@(r) r.label, rs, 'UniformOutput', false);
out = bcx_export_manifest(results.qc, labels, params, fullfile(tc.TestData.tmp, 'm2'));
tc.verifyTrue(isfile(out));
[tapas_l, rdcm_l] = version_lines(out);
tc.verifyEqual(tapas_l, 'TAPAS version : unknown');
tc.verifyEqual(rdcm_l, 'rDCM version  : unknown');
end

%% --- F: non-gated tier 0, file names, feature ids, report counts --------

function test_no_icc_in_report(tc)
% A subject with no between-ROI ICC, not hard-gated, in the second ROI set
% only: NO ICC, never FAIL, in the cross-ROI-set table; listed under SUBJECTS
% TO CHECK; counted in the appendix's own row and the glance table's column.
[results, params, rs] = no_icc_inputs(tc);
txt = report_text(results, params, rs);
lines = strsplit(txt, newline);
row = lines(startsWith(strtrim(lines), 'sub-02 '));
tc.verifyNotEmpty(row, 'the subject has a row in the cross-ROI-set table');
tc.verifyTrue(contains(row{1}, 'NO ICC'), row{1});
tc.verifyFalse(contains(row{1}, 'FAIL'), row{1});
tc.verifyTrue(contains(txt, 'NO ICC = no reliability estimate in that partition and ROI set'));
tc.verifyFalse(contains(txt, 'NO ICC IN ONE PARTITION'), ...
    'SUBJECTS TO CHECK is for the top ROI set, whole_brain, which has none');
tier0 = lines(contains(lines, 'Tier 0 — No ICC (not hard-gated)'));
tc.verifyNumElements(tier0, 2, 'one row per ROI set');
tc.verifyEqual(sscanf(tier0{1}(strfind(tier0{1}, ')')+1:end), '%d')', [0 0], 'whole_brain');
tc.verifyEqual(sscanf(tier0{2}(strfind(tier0{2}, ')')+1:end), '%d')', [1 0], 'copy_set');
glance = lines(startsWith(strtrim(lines), 'ROI SET'));
tc.verifyTrue(contains(glance{1}, 'NO ICC') && contains(glance{1}, 'FAIL'));
noi = lines(startsWith(strtrim(lines), 'sub-02 ') & contains(lines, 'NOI'));
tc.verifyNotEmpty(noi, 'the per-subject table prints NOI, not -');
% The same subject in the top ROI set: listed under SUBJECTS TO CHECK.
results.qc{1} = results.qc{2};
results = tier_matrices(results);
txt = report_text(results, params, rs);
tc.verifyTrue(contains(txt, 'NO ICC IN ONE PARTITION'));
tc.verifyTrue(contains(txt, 'NO ICC (between-ROI): sub-02'));
tc.verifyTrue(contains(txt, 'NO ICC (self): (none)'));
end

function test_no_icc_in_roster_and_deep_dive(tc)
[results, params, rs] = no_icc_inputs(tc);
bcx_report_subject(results, params, rs);
bcx_report_subject(results, params, rs, 'sub-02');
ex = fullfile(params.dirs.output, 'export');
rid = params.log.run_id;
ros = strsplit(fileread(fullfile(ex, sprintf('subject_roster_copy_set_%s.txt', rid))), newline);
row = ros(startsWith(ros, 'sub-02 '));
tc.verifyNotEmpty(row);
tok = strsplit(strtrim(row{1}));
tc.verifyEqual(tok(2:3), {'NOI', 'PAS'}, 'bt NOI, sf PAS; no FAIL');
tc.verifyTrue(any(contains(ros, 'NOI   = NO ICC')), 'the key names NO ICC');
tc.verifyTrue(any(startsWith(strtrim(ros), 'Tier 0 — No ICC (not gated)')));
dd = fileread(fullfile(ex, sprintf('subject_report_sub-02_copy_set_%s.txt', rid)));
tc.verifyTrue(contains(dd, 'between-ROI: NO ICC — no reliability estimate in this partition'));
tc.verifyTrue(contains(dd, '--> NO ICC: no estimate in this partition (not hard-gated).'));
s7 = strsplit(dd(strfind(dd, 'SECTION 7'):end), newline);
r7 = s7(startsWith(strtrim(s7), 'copy_set'));
tc.verifyTrue(contains(r7{1}, 'NOI') && ~contains(r7{1}, 'FAIL'), r7{1});
end

function test_no_icc_in_visual_qc_status(tc)
% The status line names NO ICC in its own colour (not FAIL's grey), and the
% subject gets the review page although it is neither Tier 1 nor flagged.
[results, params, rs] = no_icc_inputs(tc);
spy_annotation(tc);
bcx_visual_qc(results, params, rs);
seen = getappdata(groot, 'bcx_test_annotation');
strs = cellfun(@(c) c{1}, seen, 'UniformOutput', false);
k = find(startsWith(strs, 'QC STATUS:  between-ROI NO ICC'));
tc.verifyNumElements(k, 1, 'one page with a between-ROI NO ICC status');
tc.verifyFalse(contains(strs{k}, 'FAIL'));
tc.verifyEqual(seen{k}{2}, [0.48 0.22 0.62], 'the NO ICC colour');
tc.verifyNotEqual(seen{k}{2}, [0.35 0.35 0.35], 'not the FAIL colour');
rv = find(startsWith(strs, 'REVIEW — sub-02'));
tc.verifyNumElements(rv, 1, 'sub-02 gets the review page in the NO ICC set');
tc.verifyTrue(any(contains(strs, 'Flagged because: NO ICC (between-ROI)')));
end

function test_adv_a_line_uses_advisory_subjects(tc)
% A ref_set subject without a between-ROI cc and with an extreme logF: the
% drawn line leaves it out, as Advisory A does (ref_valid).
[results, params, rs] = no_icc_inputs(tc);
q = results.qc{2};
tc.assertTrue(q.ref_set(2) && isnan(q.cc_offdiag(2)), 'the case under test');
q.logF(2) = min(q.logF) - 1000;
spy_xline(tc);
% Only sub-02 in the reference set: Advisory A has no subjects (its threshold
% is NaN in bcx_rdcm_qc_group), so no line is drawn; the bias line (r--) is.
q.ref_set(:) = false;  q.ref_set(2) = true;
results.qc = {q};                                   % the NO ICC set alone
bcx_plot_qc_distributions(results, params, rs(2));
seen = getappdata(groot, 'bcx_test_xline');
red = seen(cellfun(@(c) strcmp(c{2}, 'r--'), seen));
tc.verifyNumElements(red, 1, 'the bias line only');
% With other reference subjects (a between-ROI cc each), the line is theirs.
q.ref_set(isfinite(q.cc_offdiag)) = true;
results.qc = {q};
setappdata(groot, 'bcx_test_xline', {});
bcx_plot_qc_distributions(results, params, rs(2));
seen = getappdata(groot, 'bcx_test_xline');
red = seen(cellfun(@(c) strcmp(c{2}, 'r--'), seen));
v = q.ref_set(:) & ~isnan(q.cc_offdiag(:));
thr = mean(q.logF(v), 'omitnan') - 2 * std(q.logF(v), 0, 'omitnan');
tc.verifyEqual(red{1}{1}, thr, 'AbsTol', 1e-12, 'the first r-- line is Advisory A''s');
old = mean(q.logF(q.ref_set), 'omitnan') - 2 * std(q.logF(q.ref_set), 0, 'omitnan');
tc.verifyGreaterThan(abs(red{1}{1} - old), 1, 'not the ref_set line');
end

function test_file_names_follow_the_bundle(tc)
% ROI-set labels 'net-a' and '7net', and a raw subject string unlike its id:
% every figure, roster, deep-dive and PDF name uses makeValidName and the
% bundle subject_id.
[results, params, rs] = two_set_inputs(tc, 'copy_set');
rs(1).label = 'net-a';  rs(2).label = '7net';
results.grid{1, 1}.subj = 'sub-01_task-rest';   % raw string; id is sub-01
results.qc{1}.review_recommended(:) = false;
bcx_plot_qc_distributions(results, params, rs);
bcx_report_subject(results, params, rs);
bcx_report_subject(results, params, rs, 'sub-01');
bcx_visual_qc(results, params, rs);
ex = fullfile(params.dirs.output, 'export');
rid = params.log.run_id;
want = {fullfile('qc_figures', sprintf('qc_dist_net_a_%s.png', rid)), ...
        fullfile('qc_figures', sprintf('qc_dist_x7net_%s.png', rid)), ...
        sprintf('subject_roster_net_a_%s.txt', rid), ...
        sprintf('subject_roster_x7net_%s.txt', rid), ...
        sprintf('subject_report_sub-01_net_a_%s.txt', rid), ...
        sprintf('subject_report_sub-01_x7net_%s.txt', rid), ...
        fullfile('qc_figures', sprintf('qc_sub-01_%s.pdf', rid))};
for k = 1:numel(want)
    tc.verifyTrue(isfile(fullfile(ex, want{k})), want{k});
end
tc.verifyEmpty(dir(fullfile(ex, 'qc_figures', 'qc_sub-01_task-rest*')), 'no raw-string PDF');
tc.verifyEmpty(dir(fullfile(ex, '**', '*net-a*')), 'no raw label');
for k = 1:2
    tc.verifyEqual(matlab.lang.makeValidName(rs(k).label), ...
        regexprep(want{2+k}, sprintf('^subject_roster_(.*)_%s\\.txt$', rid), '$1'), ...
        'the roster label is the bundle''s file label');
end
end

function test_file_names_unchanged_for_ordinary_names(tc)
% whole_brain / sub-01: the names are those of 0.1.0's earlier rule.
[results, params, rs] = redraw_inputs(tc);
results.qc{1}.review_recommended(:) = false;
bcx_plot_qc_distributions(results, params, rs);
bcx_report_subject(results, params, rs);
bcx_report_subject(results, params, rs, 'sub-01');
bcx_visual_qc(results, params, rs);
ex = fullfile(params.dirs.output, 'export');
rid = params.log.run_id;
old_rule = @(s) regexprep(s, '[^A-Za-z0-9_\-]', '_');
tc.verifyEqual(matlab.lang.makeValidName('whole_brain'), old_rule('whole_brain'));
want = {fullfile('qc_figures', sprintf('qc_dist_whole_brain_%s.png', rid)), ...
        sprintf('subject_roster_whole_brain_%s.txt', rid), ...
        sprintf('subject_report_sub-01_whole_brain_%s.txt', rid)};
for s = 1:size(results.grid, 2)
    want{end+1} = fullfile('qc_figures', sprintf('qc_sub-%02d_%s.pdf', s, rid)); %#ok<AGROW>
end
for k = 1:numel(want)
    tc.verifyTrue(isfile(fullfile(ex, want{k})), want{k});
end
end

function test_feature_ids_are_bundle_ids(tc)
% With ses_in_id true, two sessions of one subject keep two ids in the
% feature CSVs (the bundle's subject_id), where the old rule gave one.
[results, params, ~] = redraw_inputs(tc);
r = load(fullfile(tc.TestData.run.out_dir, 'roi_subsets.mat'));
rs = r.roi_subsets;
N = size(results.grid, 2);
for s = 1:N
    results.grid{1, s}.subj = sprintf('sub-%02d_ses-%d_task-rest', ceil(s/2), 2 - mod(s, 2));
end
params.input.ses_in_id = true;
report_text(results, params, rs);
ids = bcx_subject_id(results, 1, params, rs(1).label);
tc.verifyEqual(ids{2}, 'sub-01_ses-2', 'the bundle id keeps the session');
ex = fullfile(params.dirs.output, 'export');
d = dir(fullfile(ex, 'features_*.csv'));
tc.verifyNotEmpty(d);
for k = 1:numel(d)
    T = readcell(fullfile(ex, d(k).name), 'Delimiter', ',');
    got = T(2:end, 1);
    q = results.qc{1};
    if contains(d(k).name, '_offdiag_group'),          inc = q.include_group_offdiag;
    elseif contains(d(k).name, '_offdiag_individual'), inc = q.include_individual_offdiag;
    elseif contains(d(k).name, '_self_group'),         inc = q.include_group_diag;
    else,                                               inc = q.include_individual_diag;
    end
    tc.verifyEqual(got(:), ids(logical(inc(:))), d(k).name);
    tc.verifyEqual(numel(unique(got)), numel(got), 'no repeated id');
end
end

function test_feature_ids_duplicate_refused(tc)
% Two rows with one id: refused before the report is written, as the
% exporters refuse them.
[results, params, rs] = redraw_inputs(tc);
results.grid{1, 2}.subj = results.grid{1, 1}.subj;
tc.verifyError(@() report_text(results, params, rs), 'bcx_subject_id:duplicateId');
tc.verifyEmpty(dir(fullfile(params.dirs.output, 'export', 'qc_report_*.txt')), ...
    'no report written');
tc.verifyEmpty(dir(fullfile(params.dirs.output, 'export', 'features_*.csv')));
end

function test_upstream_table_counts_scored_subjects(tc)
% A hard-gated subject and a NO ICC (between-ROI) subject are not scored in
% the EC-ok / FC-ok table; a "not scored" line counts them.
[results, params, rs] = redraw_inputs(tc);
q = results.qc{1};
tc.assumeTrue(isfield(q, 'ec_vs_fc') && q.ec_vs_fc.fc_available, 'needs FC');
q = gate_subject(q, 3);
q = no_icc_subject(q, 2);
results.qc{1} = recount(q);
txt = report_text(results, params, rs);
lines = strsplit(txt, newline);
k = find(contains(lines, 'UPSTREAM DATA PROBLEM, OR INVERSION PROBLEM?'), 1);
cells = [sscanf(regexprep(lines{k+2}, '^\s*FC ok', ''), '%d'); ...
         sscanf(regexprep(lines{k+3}, '^\s*FC degraded', ''), '%d')];
N = q.N_subs;
tc.verifyEqual(sum(cells), N - 2, 'only the scored subjects are counted');
tc.verifyEqual(strtrim(lines{k+4}), ...
    'not scored: 2  (hard-gated 1; no between-ROI ICC 1; no FC 0)');
end

function test_report_resolution_and_mask_text(tc)
% R154: one pairing = 1/(2(na-1)) of the scorable subjects. R156: the
% leave-one-out paragraph prints for top_k too, and the method is the run's.
[results, params, rs] = redraw_inputs(tc);
na = sum(isfinite(results.qc{1}.null_offdiag_pctile));
tc.assumeEqual(na, sum(isfinite(results.qc{1}.null_diag_pctile)));
txt = report_text(results, params, rs);
tc.verifyTrue(contains(txt, sprintf('(~%.1f%%, %d scorable subjects)', ...
    100/(2*(na-1)), na)));
tc.verifyTrue(contains(txt, 'BUILT FROM THE OTHER SUBJECTS'));
tc.verifyFalse(contains(txt, 'Tier 1 — Fail'), 'R153: no Fail label on ICC_c cuts');
tc.verifyTrue(contains(txt, 'ICC_c below 0.40'));
if isfield(params.qc, 'mask_method')                % the run's method still read
    params.qc = rmfield(params.qc, 'mask_method');
end
results.qc{1}.params_used.mask_method = 'top_k';
txt = report_text(results, params, rs);
tc.verifyTrue(contains(txt, 'Method: top-k connections'));
tc.verifyTrue(contains(txt, 'BUILT FROM THE OTHER SUBJECTS'), 'LOO text for top_k too');
end

%% --- helpers for section F ----------------------------------------------

function [results, params, rs] = two_set_inputs(tc, label2)
% The shared run with its ROI set copied under a second label, every per-row
% cell row included, so a cross-ROI-set table is printed.
[results, params, rs] = redraw_inputs(tc);
rs(2) = rs(1);
rs(2).label = label2;
results.qc{2} = results.qc{1};
for f = {'grid', 'sh', 'fc', 'fit'}
    if isfield(results, f{1}), results.(f{1})(2, :) = results.(f{1})(1, :); end
end
results = tier_matrices(results);
end

function [results, params, rs] = no_icc_inputs(tc)
% Subject 2 has no between-ROI ICC in the second ROI set, not hard-gated,
% self tier 3 there; no advisories on it.
[results, params, rs] = two_set_inputs(tc, 'copy_set');
for k = 1:2                         % sub-02 PASS in both partitions first
    results.qc{k}.tier_offdiag(2) = 3;  results.qc{k}.tier_diag(2) = 3;
    results.qc{k}.null_offdiag_pctile(2) = 1;  results.qc{k}.null_diag_pctile(2) = 1;
    results.qc{k}.fail_reason{2} = '';
    results.qc{k} = recount(results.qc{k});
end
q = no_icc_subject(results.qc{2}, 2);
q.tier_diag(2) = 3;  q.null_diag_pctile(2) = 1;
q.include_group_diag(2) = true;  q.include_individual_diag(2) = true;
results.qc{2} = recount(q);
results.qc{1}.review_recommended(:) = false;
results = tier_matrices(results);
end

function q = no_icc_subject(q, i)
q.tier_offdiag(i) = 0;
q.icc_s_offdiag_masked(i) = NaN;  q.null_offdiag_pctile(i) = NaN;
q.cc_offdiag(i) = NaN;  q.cc_offdiag_rank(i) = NaN;
q.include_group_offdiag(i) = false;  q.include_individual_offdiag(i) = false;
q.hard_gate_flag(i) = false;
q.ref_set(i) = true;
for f = {'adv_logF', 'adv_reliability', 'adv_bias', 'adv_ec_outlier', 'adv_crossnet', ...
        'review_recommended', 'outlier_flag'}
    q.(f{1})(i) = false;
end
q.fail_reason{i} = '';
end

function q = gate_subject(q, i)
q.hard_gate_flag(i) = true;
q.hard_gate_type{i} = 'cosine';
q.exclusion_reason{i} = 'synthetic gate';
q.tier_offdiag(i) = 0;  q.tier_diag(i) = 0;
q.ref_set(i) = false;
for f = {'include_all', 'include_group_offdiag', 'include_individual_offdiag', ...
        'include_group_diag', 'include_individual_diag'}
    q.(f{1})(i) = false;
end
end

function q = recount(q)
to = q.tier_offdiag(:);  td = q.tier_diag(:);
q.N_fail_partition       = [sum(to == 0), sum(td == 0)];
q.N_unreliable_partition = [sum(to == 1), sum(td == 1)];
q.N_marginal_partition   = [sum(to == 2), sum(td == 2)];
q.N_pass_partition       = [sum(to == 3), sum(td == 3)];
end

function results = tier_matrices(results)
% As bcx_pipeline builds them: NaN for tier 0.
n = numel(results.qc);
results.tier_matrix_offdiag = NaN(n, results.qc{1}.N_subs);
results.tier_matrix_diag    = NaN(n, results.qc{1}.N_subs);
for k = 1:n
    to = double(results.qc{k}.tier_offdiag(:)');  to(to == 0) = NaN;
    td = double(results.qc{k}.tier_diag(:)');     td(td == 0) = NaN;
    results.tier_matrix_offdiag(k, :) = to;
    results.tier_matrix_diag(k, :)    = td;
end
end

function txt = report_text(results, params, rs) %#ok<INUSD> used inside evalc
% The QC report's text, its console copy captured (and dropped).
evalc('bcx_report_qc(results, params, rs)');
d = dir(fullfile(params.dirs.output, 'export', 'qc_report_*.txt'));
txt = fileread(fullfile(d(1).folder, d(1).name));
end

function spy_annotation(tc)
% Shadow annotation with a recorder of each call's String and Color; it draws
% nothing (bcx_visual_qc never uses the handle).
spy = fullfile(tc.TestData.tmp, 'spy_annot');
mkdir(spy);
write_lines(fullfile(spy, 'annotation.m'), { ...
    'function varargout = annotation(varargin)', ...
    'str = ''''; col = [];', ...
    'for k = 1:numel(varargin)-1', ...
    '    if ischar(varargin{k}) && strcmpi(varargin{k}, ''String''), str = varargin{k+1}; end', ...
    '    if ischar(varargin{k}) && strcmpi(varargin{k}, ''Color''), col = varargin{k+1}; end', ...
    'end', ...
    'if ~isempty(str)', ...
    '    seen = getappdata(groot, ''bcx_test_annotation'');', ...
    '    seen{end+1} = {char(str), col};', ...
    '    setappdata(groot, ''bcx_test_annotation'', seen);', ...
    'end', ...
    'varargout = cell(1, nargout);', ...
    'end'});
addpath(spy);
setappdata(groot, 'bcx_test_annotation', {});
tc.addTeardown(@() rmappdata(groot, 'bcx_test_annotation'));
end

function spy_xline(tc)
% Shadow xline with a recorder of each value and line spec; it draws nothing.
spy = fullfile(tc.TestData.tmp, 'spy_xline');
mkdir(spy);
write_lines(fullfile(spy, 'xline.m'), { ...
    'function varargout = xline(ax, x, spec, varargin) %#ok<INUSL>', ...
    'seen = getappdata(groot, ''bcx_test_xline'');', ...
    'seen{end+1} = {x, spec};', ...
    'setappdata(groot, ''bcx_test_xline'', seen);', ...
    'varargout = cell(1, nargout);', ...
    'end'});
addpath(spy);
setappdata(groot, 'bcx_test_xline', {});
tc.addTeardown(@() rmappdata(groot, 'bcx_test_xline'));
end

%% --- helpers -------------------------------------------------------------

function run = make_run(root, skip_plots)
% A scripted setup + bcx_run on bcx_smoke_convert's synthetic data (6
% subjects x 6 ROIs), as bcx_smoke does.
mkdir(root);
names = arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false);
write_lines(fullfile(root, 'rois.csv'), names);
write_lines(fullfile(root, 'set_params.m'), { ...
    'function params = set_params()', ...
    sprintf('params.dirs.root = ''%s'';', root), ...
    'params.filenames.roi_list = ''rois.csv'';', ...
    'params.filenames.network_labels = '''';', ...
    'params.convert_input_fn = ''bcx_smoke_convert'';', ...
    'params.smoke.N_subs = 6;', ...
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
    sprintf('params.report.skip_plots = %s;', mat2str(skip_plots)), ...
    'params.verbose = 1;', ...
    'params.log_mode = ''file'';', ...
    'end'});
run.root    = root;
run.out_dir = fullfile(root, 'bcx-output');
try
    evalc('bcx_setup(root)');
    rmpath(root);
    evalc('bcx_run(run.out_dir)');
catch ME
    if ismember(root, strsplit(path, pathsep)), rmpath(root); end
    rethrow(ME);
end
g = load(fullfile(run.out_dir, 'bcx_grid.mat'), 'grid');
run.run_id = g.grid.run_id;
end

function [results, params, rs] = redraw_inputs(tc)
% The shared run's results and ROI sets, as a redraw loads them, with the
% output folder moved to this test's temp folder and subject 1 flagged for a
% review page.
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
run = tc.TestData.run;
S = load(fullfile(run.out_dir, sprintf('results_%s.mat', run.run_id)));
r = load(fullfile(run.out_dir, 'roi_subsets.mat'));
results = S.results;
results.qc{1}.review_recommended(1) = true;
params = results.params;
params.dirs.output = fullfile(tc.TestData.tmp, 'out');
params.dirs.logs   = fullfile(params.dirs.output, 'logs');
mkdir(params.dirs.logs);
params.log.log_file = fullfile(params.dirs.logs, 'redraw.log');
rs = r.roi_subsets;
end

function params = with_labels(tc, params, n)
% A network_labels file of n lines next to a copy of the ROI list.
params.dirs.root = tc.TestData.tmp;
copyfile(fullfile(tc.TestData.run.root, 'rois.csv'), fullfile(tc.TestData.tmp, 'rois.csv'));
nets = repmat({'NetA', 'NetB', 'NetC'}, 1, 2);
write_lines(fullfile(tc.TestData.tmp, 'net_labels.csv'), nets(1:n));
params.filenames.roi_list       = 'rois.csv';
params.filenames.network_labels = 'net_labels.csv';
end

function params = with_label_lines(tc, params, lines)
% A network_labels file holding LINES next to a copy of the ROI list.
params = with_labels(tc, params, 6);
write_lines(fullfile(tc.TestData.tmp, 'net_labels.csv'), lines);
end

function labels = read_labels(f)
labels = bcx_read_roi_list(f, {}, struct(), 'test', 'network_labels');
end

function rs = define_quiet(p, names) %#ok<INUSD> used inside evalc
% bcx_define_roisets with its console output captured (and dropped).
[~, rs] = evalc('bcx_define_roisets(p, names, names)');
end

function keep_default_figure_visible(tc)
% put the session's default back after the test, whatever it sets
old = get(groot, 'DefaultFigureVisible');
tc.addTeardown(@() set(groot, 'DefaultFigureVisible', old));
end

function spy_network_sort(tc)
% Shadow bcx_network_sort with a copy that records the labels it is given,
% then sorts as the real one does (its code, under another name).
spy = fullfile(tc.TestData.tmp, 'spy');
mkdir(spy);
src = fileread(which('bcx_network_sort'));
src = regexprep(src, 'function \[perm_idx, blk_lbl, blk_s, blk_e\] = bcx_network_sort', ...
    'function [perm_idx, blk_lbl, blk_s, blk_e] = real_network_sort', 'once');
fid = fopen(fullfile(spy, 'real_network_sort.m'), 'w');
fwrite(fid, src);
fclose(fid);
write_lines(fullfile(spy, 'bcx_network_sort.m'), { ...
    'function [perm_idx, blk_lbl, blk_s, blk_e] = bcx_network_sort(roi_names, network_labels)', ...
    'seen = getappdata(groot, ''bcx_test_net_labels'');', ...
    'seen{end+1} = network_labels;', ...
    'setappdata(groot, ''bcx_test_net_labels'', seen);', ...
    '[perm_idx, blk_lbl, blk_s, blk_e] = real_network_sort(roi_names, network_labels);', ...
    'end'});
addpath(spy);
setappdata(groot, 'bcx_test_net_labels', {});
tc.addTeardown(@() rmappdata(groot, 'bcx_test_net_labels'));
end

function pdfs = qc_pdfs(params)
d = dir(fullfile(params.dirs.output, 'export', 'qc_figures', 'qc_*.pdf'));
pdfs = fullfile({d.folder}, {d.name});
end

function [tapas_l, rdcm_l] = version_lines(manifest)
lines = strtrim(strsplit(fileread(manifest), newline));
tapas_l = lines{startsWith(lines, 'TAPAS version')};
rdcm_l  = lines{startsWith(lines, 'rDCM version')};
end

function write_lines(path_, lines)
fid = fopen(path_, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);
end
