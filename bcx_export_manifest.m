function out_path = bcx_export_manifest(qc_results, roi_set_names, params, out_dir)
%% Preamble
%{
Writes a human-readable pipeline manifest file summarising every decision
made during a single pipeline run.

The manifest is a plain-text file structured as labelled sections so it can
be read at a glance, grepped programmatically, or diff'd between runs.  It
is NOT a substitute for the per-subject qc_metrics_<label>.csv (written by
bcx_export_ec) — it summarises decisions at the run / group / ROI-set level.

Structure of the output file:
  ── HEADER              run timestamp, MATLAB version, TAPAS and rDCM
                         versions, the brainconnx-estimate version
                         (bcx_version), code commit + dirty flag of the
                         folder holding bcx_pipeline.m (if it is a git
                         repository's top level)
  ── PIPELINE PARAMETERS all params fields, recursively formatted; an
                         absolute path is shown relative to params.dirs.root
                         (by its folder name when outside it), and a subject
                         id list (include_subs, *_ids) by its count
  ── QC DECISION SUMMARY per ROI set: thresholds used, tier counts, gate counts
  ── EC VS FC CHECKLIST  per ROI set: two-question result + ec_preferred
  ── ADVISORY SUMMARY    per ROI set: per-advisory flag counts
  ── POSTERIOR INFO      per ROI set: R and posterior-SNR summary scalars
  ── CROSS-ROI-SET       number of subjects flagged by adv_crossnet (if set)
  ── REPRODUCIBILITY     the one random draw (the ICC_c null: its seed and
                         permutation count), every qc.params_used value

The REPRODUCIBILITY section enumerates params_used generically rather than
naming fields one by one, so that adding or removing a QC parameter in
bcx_rdcm_qc_group.m cannot silently break the manifest again.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
qc_results    := {1 x R} cell array of qc structs from bcx_rdcm_qc_group.
roi_set_names := {1 x R} cell array of ROI set name strings.
params        := pipeline params struct (full, including params.qc subfields).
out_dir       := char — output directory. Created if it does not exist.
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
out_path := char — full path of the manifest_<run_id>.txt written to
            out_dir (params.log.run_id; the timestamp if no run_id is set).
            Safe to call with no output argument.
---------------------------------------------------------------------------
NOTES
---------------------------------------------------------------------------
  * bcx_log is called at verbosity level 2 for the final "wrote" message.
  * Thresholds are printed with 2 or 3 decimals (%.2f / %.3f), percentages
    with 1 (%.1f), counts as integers, and every other number to 4
    significant figures (%.4g).
  * Manifests are shared: no absolute path and no subject id is printed.
  * The manifest format is stable across pipeline versions: new sections are
    always appended; existing section headers are never renamed.  Downstream
    grep / diff scripts can key on section header lines (lines starting with
    '==').
%}

narginchk(4, 4);

if ~exist(out_dir, 'dir'), mkdir(out_dir); end

R = numel(qc_results);
if numel(roi_set_names) ~= R
    error('bcx_export_manifest: roi_set_names length must match qc_results.');
end

%% --- Build output filename -------------------------------------------

ts       = datestr(now, 'yyyymmdd_HHMMSS'); %#ok<TNOW1,DATST>
if isfield(params, 'log') && isfield(params.log, 'run_id') && ~isempty(params.log.run_id)
    run_id = params.log.run_id;
else
    run_id = ts;
end
out_path = fullfile(out_dir, sprintf('manifest_%s.txt', run_id));

fid = fopen(out_path, 'w');
if fid < 0
    error('bcx_export_manifest: cannot open file for writing: %s', out_path);
end

try
    write_manifest(fid, qc_results, roi_set_names, params, ts, R);
catch ME
    fclose(fid);
    rethrow(ME);
end

fclose(fid);
bcx_log(params, 2, 'bcx_export_manifest: wrote %s\n', out_path);

end % main function

%% ====================================================================
%  Toolbox versions (best effort, never an error)
%% ====================================================================

function s = tapas_version_str()
% TAPAS's own version function reads misc/log_tapas.txt in its folder.
s = 'unknown';
try
    if exist('tapas_get_current_version', 'file') ~= 2, return; end
    v = strtrim(char(tapas_get_current_version()));
    if ~isempty(v), s = v; end
catch
end
end

function s = rdcm_version_str()
% The first '## [x.y]' line of the CHANGELOG.md beside tapas_rdcm_estimate
% (in its folder or the one above, where TAPAS keeps it), named by folder.
s = 'unknown';
try
    est = which('tapas_rdcm_estimate');
    if isempty(est), return; end
    code_dir = fileparts(est);
    for d = {code_dir, fileparts(code_dir)}
        cl = fullfile(d{1}, 'CHANGELOG.md');
        if exist(cl, 'file') ~= 2, continue; end
        fid = fopen(cl, 'r');
        if fid < 0, continue; end
        c = onCleanup(@() fclose(fid));
        ln = fgetl(fid);
        while ischar(ln)
            tok = regexp(ln, '^##\s*\[\s*v?([^\]\s]+)\s*\]', 'tokens', 'once');
            if ~isempty(tok)
                [~, folder] = fileparts(d{1});
                s = sprintf('%s  (%s/CHANGELOG.md)', tok{1}, folder);
                return
            end
            ln = fgetl(fid);
        end
        clear c
    end
catch
end
end

%% ====================================================================
%  Internal writer
%% ====================================================================

function write_manifest(fid, qc_results, roi_set_names, params, ts, R)

% The ICC_c null's random stream, as bcx_rdcm_qc_group sets it (n_perm_iccc,
% rs_null); the qc struct carries only n_perm. test_bcx_export_fixes checks
% that these match that file.
ICC_C_NULL_N_PERM = 20;
ICC_C_NULL_STREAM = 'mt19937ar';
ICC_C_NULL_SEED   = 20240501;

sep_major = repmat('=', 1, 72);
sep_minor = repmat('-', 1, 72);

%% ── HEADER -----------------------------------------------------------

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'brainconnx-estimate (rDCM) PIPELINE MANIFEST\n');
fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'Generated     : %s\n', ts);
fprintf(fid, 'MATLAB version: %s\n', version());
fprintf(fid, 'Platform      : %s\n', computer());

% Toolbox versions, best effort: 'unknown' on any failure. Sources are named
% by folder only (manifests are shared; absolute paths are private).
fprintf(fid, 'TAPAS version : %s\n', tapas_version_str());
fprintf(fid, 'rDCM version  : %s\n', rdcm_version_str());

% Code version: the release (bcx_version, holds without git), then the git
% commit of the folder holding the pipeline code, not of the current folder
% (on a cluster that is the output folder). Best-effort, silent on failure.
[git_hash, git_dirty] = bcx_code_version();
fprintf(fid, 'Code version  : brainconnx-estimate %s\n', bcx_version());
fprintf(fid, 'Code commit   : %s\n', git_hash);
fprintf(fid, 'Code dirty    : %s\n', git_dirty);

% Pipeline script name (if in params)
if isfield(params, 'pipeline_script') && ~isempty(params.pipeline_script)
    fprintf(fid, 'Pipeline script: %s\n', params.pipeline_script);
end

fprintf(fid, 'ROI sets (%d) : %s\n', R, strjoin(roi_set_names, ' | '));
fprintf(fid, '\n');

%% ── PIPELINE PARAMETERS ---------------------------------------------

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'PIPELINE PARAMETERS\n');
fprintf(fid, '%s\n', sep_major);
root = '';
if isfield(params, 'dirs') && isfield(params.dirs, 'root') && ischar(params.dirs.root)
    root = params.dirs.root;
end
print_struct(fid, params, '', root);
fprintf(fid, '\n');

%% ── QC DECISION SUMMARY (per ROI set) --------------------------------

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'QC DECISION SUMMARY\n');
fprintf(fid, '%s\n', sep_major);

for r = 1:R
    qc  = qc_results{r};
    rn  = roi_set_names{r};
    pu  = qc.params_used;

    fprintf(fid, '\nROI SET: %s\n', rn);
    fprintf(fid, '%s\n', sep_minor);

    % --- Thresholds used ---
    fprintf(fid, '  Thresholds\n');
    if isfield(pu, 'tier_rule')
        fprintf(fid, '    tier rule                           : %s\n', pu.tier_rule);
    end
    if isfield(pu, 'mask_source')
        fprintf(fid, '    mask source                         : %s\n', pu.mask_source);
    end
    fprintf(fid, '    outlier_z  (Tier 2 / Advisory B)    : %.2f\n', pu.outlier_z);
    fprintf(fid, '    icc_c_fail                          : %.2f\n', pu.icc_c_fail);
    fprintf(fid, '    icc_c_pass                          : %.2f\n', pu.icc_c_pass);
    fprintf(fid, '    bias_threshold (Advisory C)         : %.2f\n', pu.bias_threshold);
    fprintf(fid, '    adv_d_pca_variance                  : %.2f\n', pu.adv_d_pca_variance);
    fprintf(fid, '    adv_d_alpha                         : %.3f\n', pu.adv_d_alpha);
    fprintf(fid, '\n');

    % --- connection mask ---
    fprintf(fid, '  Best-determined connection mask\n');
    if isfield(pu, 'mask_criterion')
        fprintf(fid, '    criterion                           : %s\n', pu.mask_criterion);
    end
    fprintf(fid, '    method                              : %s\n',  pu.mask_method);
    if strcmpi(pu.mask_method, 'top_k')
        fprintf(fid, '    k                                   : %d\n', pu.mask_k);
    else
        fprintf(fid, '    p (quantile)                        : %.2f\n', pu.mask_p);
    end
    fprintf(fid, '    min_connections                     : %d\n',  pu.mask_min_connections);
    fprintf(fid, '    median connections selected         : %d\n',  qc.mask_n_median);
    fprintf(fid, '\n');

    % --- Subject counts ---
    N_subs = qc.N_subs;
    fprintf(fid, '  Subject counts (N = %d)\n', N_subs);
    fprintf(fid, '    Tier 3 — pass           : %d  (%.1f%%)\n', ...
        qc.N_pass,     100*qc.N_pass/N_subs);
    fprintf(fid, '    Tier 2 — marginal       : %d  (%.1f%%)\n', ...
        qc.N_marginal, 100*qc.N_marginal/N_subs);
    fprintf(fid, '    Tier 1 — unreliable     : %d  (%.1f%%)\n', ...
        qc.N_unreliable, 100*qc.N_unreliable/N_subs);
    fprintf(fid, '    Tier 0 — fail (gated)   : %d  (%.1f%%)\n', ...
        qc.N_fail,       100*qc.N_fail/N_subs);
    fprintf(fid, '    Prop usable (T2+T3)     : %.3f\n', qc.prop_usable);
    fprintf(fid, '\n');
    fprintf(fid, '  Inclusion vectors\n');
    fprintf(fid, '    include_all (full fit and split halves succeeded) : %d subjects\n', sum(qc.include_all));
    fprintf(fid, '    include_group      (T2+T3)  between-ROI %d | self %d\n', ...
        sum(qc.include_group_offdiag), sum(qc.include_group_diag));
    fprintf(fid, '    include_individual (T3)     between-ROI %d | self %d\n', ...
        sum(qc.include_individual_offdiag), sum(qc.include_individual_diag));
    fprintf(fid, '\n');

    % --- Hard gate breakdown ---
    % Only Gate 1a and Gate 1b hard-gate. Low reliability gives Tier 1, not
    % Tier 0: the subject keeps a valid estimate and stays in include_all.
    fprintf(fid, '  Hard gate breakdown (Tier 0 only)\n');
    n_gate_cos = sum(cellfun(@(x) contains(x,'cosine'),         qc.hard_gate_type));
    n_gate_nor = sum(cellfun(@(x) contains(x,'no_reliability'), qc.hard_gate_type));
    fprintf(fid, '    Gate 1a (inversion failed, cosine < 0) : %d subjects\n', n_gate_cos);
    fprintf(fid, '    Gate 1b (no reliability estimate)      : %d subjects\n', n_gate_nor);
    fprintf(fid, '\n');

    % --- ICC summary ---
    valid = ~qc.hard_gate_flag;
    if isfield(qc, 'ref_set'), n_ref = sum(qc.ref_set); else, n_ref = NaN; end
    fprintf(fid, '  ICC summary (non-hard-gated subjects, N=%d)\n', sum(valid));
    if isfinite(n_ref)
        fprintf(fid, '    (group reference set for Adv A/B/D statistics: N=%d)\n', n_ref);
    end
    fprintf(fid, '    between-ROI ICC / null / above-chance : %.4g / %.4g / %.4g\n', ...
        mean(qc.icc_s_offdiag_masked(valid),'omitnan'), ...
        mean(qc.null_offdiag_mean(valid),'omitnan'), ...
        mean(qc.cc_offdiag(valid),'omitnan'));
    fprintf(fid, '    self ICC / null / above-chance       : %.4g / %.4g / %.4g\n', ...
        mean(qc.icc_s_diag_masked(valid),'omitnan'), ...
        mean(qc.null_diag_mean(valid),'omitnan'), ...
        mean(qc.cc_diag(valid),'omitnan'));
    fprintf(fid, '    ICC_offdiag_M mean ± SD : %.4g ± %.4g\n', ...
        mean(qc.icc_s_offdiag_masked(valid),'omitnan'), std(qc.icc_s_offdiag_masked(valid),0,'omitnan'));
    fprintf(fid, '    ICC_diag_M    mean ± SD : %.4g ± %.4g\n', ...
        mean(qc.icc_s_diag_masked(valid),'omitnan'), std(qc.icc_s_diag_masked(valid),0,'omitnan'));
    fprintf(fid, '    Pearson_r_M   mean ± SD : %.4g ± %.4g\n', ...
        mean(qc.pearson_r_masked(valid),'omitnan'), std(qc.pearson_r_masked(valid),0,'omitnan'));
    fprintf(fid, '    Bias_index    mean ± SD : %.4g ± %.4g\n', ...
        mean(qc.bias_index(valid),'omitnan'),    std(qc.bias_index(valid),0,'omitnan'));
    fprintf(fid, '\n');

    % --- Per-connection ICC ---
    fprintf(fid, '  Per-connection ICC (N_group = %d subjects)\n', sum(qc.include_group_offdiag));
    fprintf(fid, '    ICC_c mean (all off-diag)   : %.4g\n', qc.icc_c_mean_offdiag);
    fprintf(fid, '    ICC_c mean (best-determined)      : %.4g\n', qc.icc_c_mean_masked);
    fprintf(fid, '    ICC_c mean (self-conns)     : %.4g\n', qc.icc_c_mean_diag);
    if ~all(isnan(qc.icc_c(:)))
        all_od  = qc.icc_c(~eye(size(qc.icc_c,1)));
        fin     = all_od(isfinite(all_od));
        if ~isempty(fin)
            n_t3 = sum(fin >= qc.params_used.icc_c_pass);
            n_t2 = sum(fin >= qc.params_used.icc_c_fail & fin < qc.params_used.icc_c_pass);
            n_t1 = sum(fin <  qc.params_used.icc_c_fail);
            fprintf(fid, '    Conn tier 3 (pass)          : %d  (%.1f%%)\n', n_t3, 100*n_t3/numel(fin));
            fprintf(fid, '    Conn tier 2 (marginal)      : %d  (%.1f%%)\n', n_t2, 100*n_t2/numel(fin));
            fprintf(fid, '    Conn tier 1 (fail)          : %d  (%.1f%%)\n', n_t1, 100*n_t1/numel(fin));
        end
    end
    fprintf(fid, '\n');
end

%% ── EC VS FC CHECKLIST -----------------------------------------------

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'EC VS FC INFORMATIONAL GAIN CHECKLIST\n');
fprintf(fid, '%s\n', sep_major);

for r = 1:R
    qc = qc_results{r};
    ev = qc.ec_vs_fc;
    rn = roi_set_names{r};

    fprintf(fid, '\nROI SET: %s\n', rn);
    fprintf(fid, '%s\n', sep_minor);
    fprintf(fid, '  Q1 — Directionality reliably non-trivial ?\n');
    fprintf(fid, '    (paired t-test per connection pair, Benjamini-Hochberg FDR)\n');
    fprintf(fid, '    Pairs tested (all)                : %d\n',    numel(ev.direction_pvals_unmasked));
    fprintf(fid, '    Significant after FDR (all)       : %.1f%%\n', ev.direction_pct_sig_unmasked);
    fprintf(fid, '    Pairs tested (best-determined)          : %d\n',    numel(ev.direction_pvals_masked));
    fprintf(fid, '    Significant after FDR (masked)    : %.1f%%\n', ev.direction_pct_sig_masked);
    fprintf(fid, '    ANSWER                            : %s\n',   yn_str(ev.directionality_nontrivial));
    fprintf(fid, '\n');
    fprintf(fid, '  Q2 — EC matrix meaningfully asymmetric ?\n');
    fprintf(fid, '    Mean upper/lower triangle r       : %.4g\n', ev.symmetry_mean_r);
    fprintf(fid, '    Mean upper/lower r (best-determined)    : %.4g\n', ev.symmetry_mean_r_masked);
    fprintf(fid, '    ANSWER                            : %s\n',   yn_str(ev.asymmetry_informative));
    fprintf(fid, '\n');
    fprintf(fid, '  YES count                           : %d / %d\n', ev.n_yes, ev.n_questions);
    fprintf(fid, '  EC PREFERRED over FC ?              : %s\n\n',   yn_str(ev.ec_preferred));
end

%% ── ADVISORY SUMMARY -------------------------------------------------

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'ADVISORY FLAG SUMMARY\n');
fprintf(fid, '%s\n', sep_major);

for r = 1:R
    qc  = qc_results{r};
    rn  = roi_set_names{r};
    valid = ~qc.hard_gate_flag;
    n_v   = sum(valid);

    fprintf(fid, '\nROI SET: %s  (non-gated N=%d)\n', rn, n_v);
    fprintf(fid, '%s\n', sep_minor);
    fprintf(fid, '  Adv A — logF anomalously low        : %d  (%.1f%%)\n', ...
        sum(qc.adv_logF(valid)),        pct(qc.adv_logF(valid)));
    fprintf(fid, '  Adv B — reliability outlier (low tail): %d  (%.1f%%)\n', ...
        sum(qc.adv_reliability(valid)), pct(qc.adv_reliability(valid)));
    fprintf(fid, '  Adv C — bias index below threshold  : %d  (%.1f%%)\n', ...
        sum(qc.adv_bias(valid)),        pct(qc.adv_bias(valid)));
    fprintf(fid, '  Adv D — EC outlier (Mahalanobis)    : %d  (%.1f%%)\n', ...
        sum(qc.adv_ec_outlier(valid)),  pct(qc.adv_ec_outlier(valid)));
    fprintf(fid, '  Adv E — cross-network discordance   : %d  (%.1f%%)\n', ...
        sum(qc.adv_crossnet(valid)),    pct(qc.adv_crossnet(valid)));
    fprintf(fid, '  Review recommended (>= 2 advisories): %d  (%.1f%%)\n', ...
        sum(qc.review_recommended(valid)), pct(qc.review_recommended(valid)));
    fprintf(fid, '\n');

    % Advisory co-occurrence (A-D only)
    adv_mat = [qc.adv_logF(valid), qc.adv_reliability(valid), ...
               qc.adv_bias(valid), qc.adv_ec_outlier(valid)];
    labels  = {'A','B','C','D'};
    fprintf(fid, '  Advisory co-occurrence (non-gated only):\n');
    for i = 1:4
        for j = (i+1):4
            n_both = sum(adv_mat(:,i) & adv_mat(:,j));
            if n_both > 0
                fprintf(fid, '    %s ∩ %s : %d subjects\n', labels{i}, labels{j}, n_both);
            end
        end
    end
    fprintf(fid, '\n');
end

%% ── POSTERIOR INFORMATIVENESS ----------------------------------------

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'POSTERIOR INFORMATIVENESS\n');
fprintf(fid, '%s\n', sep_major);
fprintf(fid, '  (R = posterior/prior variance ratio;\n');
fprintf(fid, '   posterior SNR = |posterior mean - prior mean| / posterior SD)\n');
fprintf(fid, '  Values near 1 for R indicate prior-dominated connections.\n');
fprintf(fid, '  Values >> 1 for posterior SNR indicate data-informed connections.\n\n');

for r = 1:R
    qc = qc_results{r};
    rn = roi_set_names{r};
    fprintf(fid, '  ROI SET: %s\n', rn);
    fprintf(fid, '    R_mean (all off-diag)    : %.4g\n', qc.R_mean_offdiag);
    fprintf(fid, '    R_mean (best-determined)       : %.4g\n', qc.R_mean_masked);
    fprintf(fid, '    R_mean (self-conns)      : %.4g\n', qc.R_mean_diag);
    fprintf(fid, '    SNR_mean (all off-diag)  : %.4g\n', qc.snr_mean_offdiag);
    fprintf(fid, '    SNR_mean (best-determined) : %.4g\n', qc.snr_mean_masked);
    fprintf(fid, '    SNR_mean (self-conns)    : %.4g\n', qc.snr_mean_diag);
    fprintf(fid, '\n');
end

%% ── CROSS-ROI-SET ADVISORY -------------------------------------------

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'CROSS-ROI-SET ADVISORY (Adv E)\n');
fprintf(fid, '%s\n', sep_major);
fprintf(fid, '\n');
fprintf(fid, '  Adv E is set externally by the pipeline orchestrator\n');
fprintf(fid, '  after all ROI sets are processed. The counts below\n');
fprintf(fid, '  reflect the state at manifest write time.\n\n');

for r = 1:R
    qc  = qc_results{r};
    rn  = roi_set_names{r};
    n_e = sum(qc.adv_crossnet);
    fprintf(fid, '  %s : %d subject(s) flagged by Adv E\n', rn, n_e);
end
fprintf(fid, '\n');

%% ── REPRODUCIBILITY --------------------------------------------------

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'REPRODUCIBILITY\n');
fprintf(fid, '%s\n', sep_major);
fprintf(fid, '\n');
fprintf(fid, '  The QC is reproducible: identical inputs give identical values. Its one\n');
fprintf(fid, '  random draw is the ICC_c null, which permutes subject labels %d times\n', ICC_C_NULL_N_PERM);
fprintf(fid, '  from a fixed-seed stream (%s, seed %d; bcx_rdcm_qc_group).\n', ICC_C_NULL_STREAM, ICC_C_NULL_SEED);
fprintf(fid, '  Advisory D uses a deterministic SVD; the EC-vs-FC directionality\n');
fprintf(fid, '  test uses a paired t-test with Benjamini-Hochberg FDR (the earlier\n');
fprintf(fid, '  permutation test, and its n_perm_asymmetry parameter, are gone).\n\n');

for r = 1:R
    qc  = qc_results{r};
    pu  = qc.params_used;
    rn  = roi_set_names{r};

    fprintf(fid, '  ROI SET: %s\n', rn);
    flds = fieldnames(pu);
    for k = 1:numel(flds)
        v = pu.(flds{k});
        if ischar(v)
            fprintf(fid, '    %-30s: %s\n', flds{k}, v);
        elseif isnumeric(v) && isscalar(v)
            fprintf(fid, '    %-30s: %.4g\n', flds{k}, v);
        elseif islogical(v) && isscalar(v)
            fprintf(fid, '    %-30s: %s\n', flds{k}, tf_str(v));
        end
    end
    fprintf(fid, '    %-30s: %d\n', 'mask_n_median', qc.mask_n_median);
    n_perm = 0;
    if isfield(qc, 'icc_c_null') && isfield(qc.icc_c_null, 'n_perm')
        n_perm = qc.icc_c_null.n_perm;
    end
    if n_perm > 0
        fprintf(fid, '    %-30s: %d (seed %d)\n', 'icc_c_null permutations', n_perm, ICC_C_NULL_SEED);
    else
        fprintf(fid, '    %-30s: 0 (null not formed)\n', 'icc_c_null permutations');
    end
    fprintf(fid, '\n');
end

fprintf(fid, '%s\n', sep_major);
fprintf(fid, 'END OF MANIFEST\n');
fprintf(fid, '%s\n', sep_major);

end % write_manifest

%% ====================================================================
%  Local helpers
%% ====================================================================

function print_struct(fid, s, prefix, root)
% Recursively print all fields of a struct. Absolute paths are shown
% relative to root (shared_path); subject id lists by their count.
fields = fieldnames(s);
for i = 1:numel(fields)
    f   = fields{i};
    val = s.(f);
    key = [prefix f];
    if isstruct(val)
        print_struct(fid, val, [key '.'], root);
    elseif is_id_list(f) && (iscell(val) || isstring(val))
        fprintf(fid, '  %-45s : %d id(s) (ids not printed)\n', key, numel(val));
    elseif islogical(val) && isscalar(val)
        fprintf(fid, '  %-45s : %s\n', key, tf_str(val));
    elseif isnumeric(val) && isscalar(val)
        if isnan(val)
            fprintf(fid, '  %-45s : NaN\n', key);
        elseif isinf(val)
            fprintf(fid, '  %-45s : %s\n', key, num2str(val));
        else
            fprintf(fid, '  %-45s : %.4g\n', key, val);
        end
    elseif isnumeric(val) && numel(val) <= 10
        fprintf(fid, '  %-45s : [%s]\n', key, num2str(val(:)', '%.4g '));
    elseif ischar(val) || (isstring(val) && isscalar(val))
        fprintf(fid, '  %-45s : %s\n', key, shared_path(char(val), root));
    elseif iscell(val) && numel(val) <= 8
        str_parts = cellfun(@(v) val_to_str(v, root), val, 'UniformOutput', false);
        fprintf(fid, '  %-45s : {%s}\n', key, strjoin(str_parts, ', '));
    else
        fprintf(fid, '  %-45s : [%s, %s]\n', key, class(val), mat2str(size(val)));
    end
end
end

function tf = is_id_list(field)
% A params field that holds subject ids: include_subs / exclude_subs, or a
% name ending in _ids (report.deep_dive_ids, subject_ids).
tf = any(strcmp(field, {'include_subs', 'exclude_subs', 'subject_ids'})) || endsWith(field, '_ids');
end

function p = shared_path(p, root)
% An absolute path as a shared manifest shows it: relative to root when
% inside it, else '.../' and its last folder or file name (root itself is
% '.../<its folder name>'). Any other text is returned as it is.
is_abs = startsWith(p, {'/', '\', '~'}) || ~isempty(regexp(p, '^[A-Za-z]:[\\/]', 'once'));
if ~is_abs, return; end
q = regexprep(strrep(p, '\', '/'), '/+$', '');
r = regexprep(strrep(root, '\', '/'), '/+$', '');
if ~isempty(r) && ~strcmp(q, r) && startsWith(q, [r '/'])
    p = q(numel(r) + 2:end);
    return
end
parts = strsplit(q, '/');
parts = parts(~cellfun(@isempty, parts));
if isempty(parts)
    p = '...';
else
    p = ['.../' parts{end}];
end
end

function s = val_to_str(v, root)
if ischar(v) || (isstring(v) && isscalar(v))
    s = shared_path(char(v), root);
elseif isnumeric(v) && isscalar(v)
    s = sprintf('%.4g', v);
elseif islogical(v) && isscalar(v)
    s = tf_str(v);
else
    s = sprintf('[%s %s]', class(v), mat2str(size(v)));
end
end

function s = tf_str(x)
if x, s = 'true'; else, s = 'false'; end
end

function s = yn_str(x)
if x, s = 'YES'; else, s = 'NO'; end
end

function p = pct(vec)
% Percentage of true values in a logical vector.
n = numel(vec);
if n == 0, p = 0; else, p = 100 * sum(vec) / n; end
end
