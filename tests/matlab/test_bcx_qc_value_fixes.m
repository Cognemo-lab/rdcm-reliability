function tests = test_bcx_qc_value_fixes
%% test_bcx_qc_value_fixes — QC-summary value fixes of 0.1.0 (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Covers:
  - the per-subject upper/lower triangle r pairs each connection with its
    mirror: a symmetric EC matrix gives r = 1 per subject and
    symmetry_mean_r = 1, an antisymmetric one gives -1
  - icc_c_null has no diagonal fields (diag_mean / diag_p95); the
    off-diagonal fields are all there
  - the self-connection ICC_c is computed when only 2 subjects are
    off-diagonal tier >= 2 but 3 or more are diagonal tier >= 2
  - R_mean_diag / snr_mean_diag are averaged over the diagonal group set,
    the off-diagonal means over the off-diagonal group set
  - a session too short to split keeps its full-session FC with FC1 / FC2
    absent; any other split error is still raised; the FC export writes
    that subject's fc row and NaN fc1 / fc2 rows, as a subject with no FC
    gets NaN rows and a too-short subject gets NaN a1 / a2 rows
  - end to end (needs TAPAS): a cohort with one session too short to split
    exports that subject's fc row, with NaN fc1 / fc2 and a1 / a2 rows
Synthetic data only (matrices made here, bcx_smoke_convert).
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
tc.TestData.old_path = path;
end

function teardown(tc)
path(tc.TestData.old_path);
clear('set_params');
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

%% --- R45: upper/lower triangle pairing ----------------------------------

function test_symmetric_ec_gives_r_one(tc)
qc = run_qc(tc, cohort(6, 'symmetric'));
ev = qc.ec_vs_fc;
ok = isfinite(ev.uppertri_lowertri_corr);
tc.assertGreaterThanOrEqual(sum(ok), 3);
tc.verifyEqual(ev.uppertri_lowertri_corr(ok), ones(sum(ok), 1), 'AbsTol', 1e-12);
tc.verifyEqual(ev.symmetry_mean_r, 1, 'AbsTol', 1e-12);
okm = isfinite(ev.uppertri_lowertri_corr_masked);
tc.verifyEqual(ev.uppertri_lowertri_corr_masked(okm), ones(sum(okm), 1), 'AbsTol', 1e-12);
tc.verifyFalse(ev.asymmetry_informative);
end

function test_antisymmetric_ec_gives_r_minus_one(tc)
qc = run_qc(tc, cohort(6, 'antisymmetric'));
ev = qc.ec_vs_fc;
ok = isfinite(ev.uppertri_lowertri_corr);
tc.assertGreaterThanOrEqual(sum(ok), 3);
tc.verifyEqual(ev.uppertri_lowertri_corr(ok), -ones(sum(ok), 1), 'AbsTol', 1e-12);
tc.verifyEqual(ev.symmetry_mean_r, -1, 'AbsTol', 1e-12);
end

%% --- R37: no diagonal ICC_c null ----------------------------------------

function test_icc_c_null_has_no_diagonal_fields(tc)
qc = run_qc(tc, cohort(6, 'plain'));
cn = qc.icc_c_null;
tc.assertGreaterThan(cn.n_perm, 0);
tc.verifyFalse(isfield(cn, 'diag_mean'));
tc.verifyFalse(isfield(cn, 'diag_p95'));
expected = {'n_perm', 'offdiag_mean', 'offdiag_sd', 'offdiag_p95', 'offdiag_p99', ...
    'n_above_p95', 'n_offdiag', 'n_offdiag_used', 'pct_of_null_at_fail', ...
    'pct_of_null_at_pass'};
tc.verifyEqual(sort(fieldnames(cn))', sort(expected));
tc.verifyTrue(all(isfinite(cellfun(@(f) cn.(f), expected))));
end

%% --- R41 / R43: diagonal group set differs from the off-diagonal one ----

function test_diag_icc_c_with_two_offdiag_subjects(tc)
[qc, c] = run_qc(tc, cohort(8, 'two_offdiag'));
tc.assertEqual(sum(qc.include_group_offdiag), 2);
tc.assertGreaterThanOrEqual(sum(qc.include_group_diag), 3);
tc.verifyTrue(isnan(qc.icc_c_mean_offdiag));          % off-diagonal block skipped
tc.verifyTrue(all(isfinite(qc.icc_c_diag)));
tc.verifyTrue(isfinite(qc.icc_c_mean_diag));
% the same ICC_c, recomputed here over the diagonal group set
gd = find(qc.include_group_diag);
d1 = cell2mat(cellfun(@(s) diag(s.A1)', c.sh(gd), 'UniformOutput', false)');
d2 = cell2mat(cellfun(@(s) diag(s.A2)', c.sh(gd), 'UniformOutput', false)');
tc.verifyEqual(qc.icc_c_diag(1), icc_sb_ref(d1(:, 1), d2(:, 1)), 'AbsTol', 1e-12);
end

function test_diag_posterior_means_use_diag_group_set(tc)
[qc, c] = run_qc(tc, cohort(8, 'two_offdiag'));
go = find(qc.include_group_offdiag);
gd = find(qc.include_group_diag);
tc.assertNotEqual(numel(go), numel(gd));
r = cellfun(@(f) f.R_A(1, 1), c.fit);                 % R_A = r_i * ones(N)
tc.verifyEqual(qc.R_mean_diag,    mean(r(gd)), 'AbsTol', 1e-12);
tc.verifyEqual(qc.R_mean_offdiag, mean(r(go)), 'AbsTol', 1e-12);
z = zeros(numel(gd), 1);                              % sigma2_A = 1, mu0 = -0.5 on the diagonal
for k = 1:numel(gd)
    z(k) = mean(abs(diag(c.ec{gd(k)}.A) + 0.5));
end
tc.verifyEqual(qc.snr_mean_diag, mean(z), 'AbsTol', 1e-12);
end

%% --- R6: session too short to split -------------------------------------

function test_too_short_session_keeps_full_fc(tc)
Y.y = randn(RandStream('mt19937ar', 'Seed', 3), 80, 4);  % halves of 40 < 50
Y.subj = 'sub-01';
fc = bcx_fc_single(Y, struct('splithalf', struct('min_timepoints', 50)));
tc.verifyEqual(fc.FC, corrcoef(Y.y), 'AbsTol', 1e-12);
tc.verifyFalse(isfield(fc, 'FC1'));
tc.verifyFalse(isfield(fc, 'FC2'));
tc.verifyTrue(isnan(fc.N_TRs_half));
tc.verifyTrue(contains(fc.warning, 'below minimum'));
% long enough: halves present, as before
fc2 = bcx_fc_single(Y, struct('splithalf', struct('min_timepoints', 20)));
tc.verifyEqual(fc2.FC1, corrcoef(Y.y(1:40, :)), 'AbsTol', 1e-12);
tc.verifyEqual(fc2.FC2, corrcoef(Y.y(41:80, :)), 'AbsTol', 1e-12);
tc.verifyEqual(fc2.N_TRs_half, 40);
end

function test_other_split_errors_still_raised(tc)
Y.y = randn(RandStream('mt19937ar', 'Seed', 4), 80, 4);
Y.subj = 'sub-01';
ME = [];
try
    bcx_fc_single(Y, struct('splithalf', 5));         % not a struct: fails inside the split
catch ME
end
tc.assertNotEmpty(ME);
tc.verifyNotEqual(ME.identifier, 'bcx_split_halves:tooShort');
end

function test_export_writes_fc_row_and_nan_halves(tc)
N = 4;
names = arrayfun(@(r) sprintf('ROI_%d', r), 1:N, 'UniformOutput', false);
rs = struct('label', 'whole_brain', 'roi_names', {names}); %#ok<NASGU> used inside evalc
p = struct('splithalf', struct('min_timepoints', 50));
s = RandStream('mt19937ar', 'Seed', 5);
long = struct('y', randn(s, 200, N), 'subj', 'sub-01');
short = struct('y', randn(s, 80, N), 'subj', 'sub-02');
results.fc = {bcx_fc_single(long, p), bcx_fc_single(short, p), []};
results.sh = {struct('subj', 'sub-01', 'A1', randn(s, N), 'A2', randn(s, N)), ...
    struct('subj', 'sub-02', 'failed', true, 'N_TRs_half', NaN, 'warning', ''), ...
    struct('subj', 'sub-03', 'failed', true, 'N_TRs_half', NaN, 'warning', '')};
results.qc = {struct('N_subs', 3)};
params.dirs.output = tc.TestData.root;
params.sub_id_pattern = 'sub-[0-9]+';
params.verbose  = 1;
params.log_mode = 'file';
params.log.log_file = fullfile(tc.TestData.root, 'export.log'); %#ok<STRNU> used inside evalc
evalc('bcx_export_fc(results, params, rs);');
evalc('bcx_export_splithalf(results, params, rs);');
exp_dir = fullfile(tc.TestData.root, 'export');
M = @(k) parquet_values(fullfile(exp_dir, sprintf('%s_whole_brain.parquet', k)));
fc = M('fc'); fc1 = M('fc1'); fc2 = M('fc2'); a1 = M('a1'); a2 = M('a2');
tc.verifyEqual(fc(2, :), results.fc{2}.FC(:)', 'AbsTol', 1e-12);   % kept
tc.verifyTrue(all(isnan([fc1(2, :), fc2(2, :)])));                 % halves NaN
tc.verifyTrue(all(isnan([a1(2, :), a2(2, :)])));                   % as a1 / a2
tc.verifyTrue(all(isnan([fc(3, :), fc1(3, :), fc2(3, :)])));       % no FC at all
tc.verifyTrue(all(isfinite([fc(1, :), fc1(1, :), fc2(1, :)])));
end

function test_pipeline_too_short_session_exports_fc(tc)
tc.assumeTrue(tc.TestData.has_tapas, 'needs TAPAS on the path');
out_dir = make_short_setup(tc.TestData.root);
[~, results] = evalc('bcx_run(out_dir)');
fc_s = results.fc{1, 3};
tc.verifyTrue(isfield(fc_s, 'FC'));
tc.verifyFalse(isfield(fc_s, 'FC1'));
tc.verifyFalse(isfield(results.sh{1, 3}, 'A1'));
tc.verifyTrue(isfield(results.grid{1, 3}, 'A'));
exp_dir = fullfile(out_dir, 'export');
M = @(k) parquet_values(fullfile(exp_dir, sprintf('%s_whole_brain.parquet', k)));
fc = M('fc'); fc1 = M('fc1'); a1 = M('a1');
tc.verifyTrue(all(isfinite(fc(3, :))));
tc.verifyTrue(all(isnan(fc1(3, :))));
tc.verifyTrue(all(isnan(a1(3, :))));
tc.verifyTrue(all(isfinite(fc1(1, :))));
end

%% --- helpers -------------------------------------------------------------

function c = cohort(n_subs, kind)
% n_subs synthetic subjects, 5 ROIs. kind:
%   'plain'          A = subject matrix, halves = A + small noise
%   'symmetric'      the same with A symmetric
%   'antisymmetric'  off-diagonal part antisymmetric (diagonal -0.5 + noise)
%   'two_offdiag'    subjects 1-2 agree half to half everywhere; the rest
%                    agree on the diagonal only (off-diagonal halves are
%                    sign-flipped, so far below their null): 2 subjects
%                    off-diagonal tier >= 2, all n_subs diagonal tier >= 2.
%                    R_A = r_i * ones(N), r_i distinct.
N = 5;
rs = RandStream('mt19937ar', 'Seed', 11);
off = ~eye(N);
c.ec = cell(1, n_subs); c.fit = c.ec; c.sh = c.ec;
for i = 1:n_subs
    K = 0.2 * randn(rs, N);
    dg = diag(-0.5 + 0.2 * randn(rs, N, 1));
    switch kind
        case 'symmetric',     A = (K + K') / 2 .* off + dg;
        case 'antisymmetric', A = (K - K') / 2 .* off + dg;
        otherwise,            A = K .* off + dg;
    end
    e1 = 0.02 * randn(rs, N); e2 = 0.02 * randn(rs, N);
    switch kind
        case 'symmetric',     e1 = (e1 + e1') / 2; e2 = (e2 + e2') / 2;
        case 'antisymmetric', e1 = (e1 - e1') / 2 .* off + diag(diag(e1));
                              e2 = (e2 - e2') / 2 .* off + diag(diag(e2));
    end
    A1 = A + e1; A2 = A + e2;
    if strcmp(kind, 'two_offdiag') && i > 2
        A2 = -A .* off + dg + e2;
    end
    r_i = 0.1 + 0.05 * i;
    c.ec{i}  = struct('A', A, 'subj', sprintf('sub-%02d', i));
    c.fit{i} = struct('cosine_sim_mean', 0.5, 'logF', -100 + randn(rs), ...
        'mu0_A', -0.5 * eye(N), 'sigma20_A', ones(N), ...
        'R_A', r_i * ones(N), 'sigma2_A', ones(N));
    c.sh{i}  = struct('A1', A1, 'A2', A2, 'subj', c.ec{i}.subj, ...
        'N_TRs_half', 100, 'N_ROIs', N);
end
end

function [qc, c] = run_qc(tc, c)
params.verbose  = 1;
params.log_mode = 'file';
params.dirs.logs = tc.TestData.root;
params.log.run_id   = 'qc';
params.log.log_file = fullfile(tc.TestData.root, 'qc.log'); %#ok<STRNU> used inside evalc
ec = c.ec; fit = c.fit; sh = c.sh; %#ok<NASGU> used inside evalc
[~, qc] = evalc('bcx_rdcm_qc_group(ec, fit, sh, params)');
end

function v = icc_sb_ref(x, y)
% ICC(3,1) for two columns, Spearman-Brown stepped up (as bcx_rdcm_qc_group).
X = [x(:), y(:)];
n = size(X, 1);
gm = mean(X(:));
ss_r = 2 * sum((mean(X, 2) - gm).^2);
ss_c = n * sum((mean(X, 1) - gm).^2);
ss_e = sum((X(:) - gm).^2) - ss_r - ss_c;
ms_r = ss_r / (n - 1);
ms_e = ss_e / (n - 1);
r = (ms_r - ms_e) / (ms_r + ms_e);
v = 2 * r / (1 + r);
end

function V = parquet_values(path_)
T = parquetread(path_);
V = table2array(T(:, 2:end));
end

function out_dir = make_short_setup(root)
% bcx_setup on bcx_smoke_convert's data (3 subjects x 6 ROIs x 200 volumes),
% with the third subject cut to 80 volumes (halves of 40 < 50).
names = arrayfun(@(r) sprintf('ROI_%d', r), 1:6, 'UniformOutput', false);
write_lines(fullfile(root, 'rois.csv'), names);
write_lines(fullfile(root, 'short_convert.m'), { ...
    'function data = short_convert(params)', ...
    'data = bcx_smoke_convert(params);', ...
    'data.Yall{3}.y = data.Yall{3}.y(1:80, :);', ...
    'end'});
write_lines(fullfile(root, 'set_params.m'), { ...
    'function params = set_params()', ...
    sprintf('params.dirs.root = ''%s'';', root), ...
    'params.filenames.roi_list = ''rois.csv'';', ...
    'params.filenames.network_labels = '''';', ...
    'params.convert_input_fn = ''short_convert'';', ...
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
    'end'});
clear('set_params', 'short_convert');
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
