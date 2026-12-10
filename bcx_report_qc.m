function bcx_report_qc(results, params, roi_subsets)
%% Preamble
%{
Generates a human-readable QC report summarising model fit and split-half
reliability across all ROI sets.

The report is written as a plain-text file to params.dirs.output/export/
and also printed to the console/log at verbosity level 1.

Report structure:
  HEADER         run ID, date
  WHAT TO DO     plain-language recommendation per partition, IN SHORT
  AT A GLANCE    per-ROI-set tier counts, both partitions (no single
                 usability verdict), and the tier legend
  CROSS-ROI-SET AGREEMENT  (with more than one ROI set) subjects whose tier
                 differs between ROI sets
  SUBJECTS TO CHECK  FAIL / UNRELIABLE / NO ICC (when any) / MARGINAL /
                 CLEAR rosters for the top ROI set
  APPENDIX — DETAILED RESULTS PER ROI SET, per ROI set:
    1. Acquisition context
    2. Subject summary (tier counts, inclusion vectors, gate breakdown)
    3. Advisory flag summary (A-E, co-occurrence of A-D, review-recommended)
    4. Reliability summary — BETWEEN-ROI and SELF reported separately and
       never pooled, each next to its null; Pearson r and bias index; no
       overall figure
    5. Per-connection ICC summary + tier breakdown
    6. Posterior informativeness (R, prior-referenced posterior SNR);
       6b. EC vs FC (when FC is stored)
    7. Directionality / asymmetry (one question: is directionality reliably
       non-trivial?)
    8. Per-subject table (non-hard-gated)
    9. Tier 0 (FAIL) subject list with exclusion reasons
   10. Feature-set CSV export
  APPENDIX — HOW THIS WAS DETERMINED   methodology

The function does NOT produce figures. Visualisation is done separately
via bcx_plot_qc_distributions using results.qc directly.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
results     := struct from bcx_pipeline
  .qc       {N_roisets x 1} cell of qc structs from bcx_rdcm_qc_group
  .grid     {N_roisets x N_subs} cell of EC_out structs
  .fit      {N_roisets x N_subs} cell of fit_out structs
  .params   struct
  .data_meta struct

params      := struct — pipeline params (log routing, thresholds, dirs)

roi_subsets := struct array from bcx_define_roisets
%}

%% --- Setup -----------------------------------------------------------

if ~isfield(params, 'sub_id_pattern')
    params.sub_id_pattern = 'sub-[A-Za-z0-9]+';
end

report_dir = fullfile(params.dirs.output, 'export');
if ~isfolder(report_dir), mkdir(report_dir); end

if isfield(params, 'log') && isfield(params.log, 'run_id')
    run_id = params.log.run_id;
elseif isfield(params, 'run_id')
    run_id = params.run_id;
else
    run_id = 'unknown';
    warning('bcx_report_qc: run_id not found; using "unknown".');
end

% The feature CSVs' subject_id is the bundle's (bcx_subject_id). Resolved for
% every ROI set BEFORE the report is opened, so a run whose ids are not unique
% is refused (bcx_subject_id:duplicateId) before anything is written, as the
% exporters refuse it; bcx_pipeline refuses such a run before it starts.
feat_ids = cell(numel(roi_subsets), 1);
for i_rs_id = 1:numel(roi_subsets)
    feat_ids{i_rs_id} = bcx_subject_id(results, i_rs_id, params, ...
        roi_subsets(i_rs_id).label);
end

report_path = fullfile(report_dir, sprintf('qc_report_%s.txt', run_id));
fid = fopen(report_path, 'w');
if fid == -1
    error('bcx_report_qc: cannot write report: %s', report_path);
end

sep_major = repmat('=', 1, 72);
sep_minor = repmat('-', 1, 72);

% Nested wlog writes to file AND console simultaneously
function wlog(fmt, varargin)
    line = sprintf(fmt, varargin{:});
    fprintf(fid, '%s', line);
    bcx_log(params, 1, fmt, varargin{:});
end

% Read QC thresholds (used throughout)
% icc_floor / icc_s_pass are obsolete — tiering is null-referenced per
% partition (see the appendix). bcx_rdcm_qc_group warns if they are still set.
icc_c_fail = get_param_safe(params, 'qc', 'icc_c_fail', 0.40);
icc_c_pass = get_param_safe(params, 'qc', 'icc_c_pass', 0.60);
outlier_z = get_param_safe(params, 'qc', 'outlier_z', 3.5);
bias_thr = get_param_safe(params, 'qc', 'bias_threshold', -0.10);

% The mask settings the QC actually ran with: qc.params_used (bcx_rdcm_qc_group
% records them); params.qc only when a qc struct lacks them, then
% bcx_rdcm_qc_group's own defaults ('top_quartile', p = 0.85).
kmeth = local_mask_param(results.qc{1}, params, 'mask_method', 'top_quartile');
k_p = local_mask_param(results.qc{1}, params, 'mask_p', 0.85);
k_min_conn = local_mask_param(results.qc{1}, params, 'mask_min_connections', 20);

%% --- Header ----------------------------------------------------------

wlog('%s\n', sep_major);
wlog('rDCM PIPELINE QC REPORT\n');
wlog('Run ID : %s\n', run_id);
wlog('Date   : %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS')); %#ok<TNOW1,DATST>
wlog('%s\n\n', sep_major);

%% --- WHAT TO DO (recommendations only, no jargon) ----------------------
% This section exists because the tiering is genuinely complicated — two
% partitions, each scored against its own null — and a reader should not have
% to reconstruct a recommendation from four counts and a percentile. Every
% number and every verdict here is derived from the data; nothing is fixed
% text about any particular dataset.

wlog('WHAT TO DO\n');
wlog('%s\n', sep_minor);
wlog('\n');

n_rs_all = numel(roi_subsets);
rec_grp  = zeros(n_rs_all, 2);   % [between self] usable for group
rec_ind  = zeros(n_rs_all, 2);   % [between self] usable for individual
rec_cc   = nan(n_rs_all, 2);     % above-chance reliability
rec_N    = zeros(n_rs_all, 1);

for i_rs = 1:n_rs_all
    q = results.qc{i_rs};
    rec_N(i_rs)     = q.N_subs;
    rec_grp(i_rs,:) = [sum(q.include_group_offdiag), sum(q.include_group_diag)];
    rec_ind(i_rs,:) = [sum(q.include_individual_offdiag), sum(q.include_individual_diag)];
    if isfield(q.icc_s_summary, 'cc_offdiag')
        rec_cc(i_rs,1) = q.icc_s_summary.cc_offdiag.mean;
    end
    if isfield(q.icc_s_summary, 'cc_diag')
        rec_cc(i_rs,2) = q.icc_s_summary.cc_diag.mean;
    end

    wlog(' %s  (%d ROIs, %d subjects)\n', ...
        roi_subsets(i_rs).label, numel(roi_subsets(i_rs).roi_names), rec_N(i_rs));
    pnames = {'Connections between ROIs', 'Self-connections'};
    % Saturation is per partition: pp=1 between-ROI, pp=2 self-connections.
    sat_pp  = [q.null_offdiag_saturated,    q.null_diag_saturated];
    ceil_pp = [q.null_offdiag_ceiling_frac, q.null_diag_ceiling_frac];
    for pp = 1:2
        wlog('   %s\n', pnames{pp});
        % Group comparison pools subjects and needs only that they clear chance,
        % so a saturated significance test does not undermine it — everyone
        % being above chance genuinely supports a group analysis.
        wlog('     Compare groups of subjects : %d of %d subjects — %s\n', ...
            rec_grp(i_rs,pp), rec_N(i_rs), ...
            local_support_word(rec_grp(i_rs,pp) / max(rec_N(i_rs),1)));
        % Individual-level: the count of subjects SIGNIFICANTLY above chance
        % (Tier 3). When the null percentile is saturated this count is the
        % whole cohort and cannot rank anyone, so the viability VERDICT is
        % deferred to cohort reliability below and no support word is attached
        % to the count. When it is not saturated the count is informative and
        % keeps its word, so a cohort gets a truthful verdict either way.
        if sat_pp(pp)
            wlog('     Look at one subject alone  : %d of %d subjects significantly above\n', ...
                rec_ind(i_rs,pp), rec_N(i_rs));
            wlog('                                  chance — but the significance test is\n');
            wlog('                                  SATURATED (%.0f%% of subjects beat all\n', ...
                100*ceil_pp(pp));
            wlog('                                  but at most one pairing of their null),\n');
            wlog('                                  so it cannot rank them;\n');
            wlog('                                  see cohort reliability.\n');
        else
            wlog('     Look at one subject alone  : %d of %d subjects — %s\n', ...
                rec_ind(i_rs,pp), rec_N(i_rs), ...
                local_support_word(rec_ind(i_rs,pp) / max(rec_N(i_rs),1)));
        end
        % Cohort reliability (mean cc) — the dataset-level answer to "is
        % individual-level analysis viable at all?". Unlike the significance
        % count it keeps varying after the percentile saturates, so it is the
        % figure that carries the verdict on a high-signal cohort.
        if isfinite(rec_cc(i_rs,pp))
            wlog('     Cohort reliability         : %.2f — individual-level analysis %s\n', ...
                rec_cc(i_rs,pp), local_cohort_cc_verdict(rec_cc(i_rs,pp)));
            wlog('                                  (mean chance-corrected reliability;\n');
            wlog('                                  0 = chance, 1 = perfect)\n');
        end
    end
    wlog('\n');
end

wlog(' IN SHORT\n');

pshort = {'between-ROI', 'self-connection'};

n_grp_ok = sum(rec_grp(:) ./ repmat(max(rec_N,1), 2, 1) >= 0.80);
if n_grp_ok == numel(rec_grp)
    wlog('   Group comparisons are well supported everywhere.\n');
elseif n_grp_ok == 0
    wlog('   No ROI set / partition has enough subjects for a group comparison.\n');
else
    wlog('   Group comparisons are well supported in %d of %d ROI-set/partition\n', ...
        n_grp_ok, numel(rec_grp));
    wlog('   combinations; check the per-set numbers above before choosing.\n');
end

% Best ROI set / partition for single-subject work, ranked by cohort
% reliability (mean cc) rather than the count of subjects above chance. That
% count saturates on a high-signal cohort — every subject Tier 3 — and then
% cannot separate ROI sets or partitions, while cohort cc keeps varying.
if all(~isfinite(rec_cc(:)))
    wlog('   Cohort reliability could not be computed for any ROI set.\n');
else
    [best_cc, best_lin] = max(rec_cc(:));
    [b_rs, b_pp] = ind2sub(size(rec_cc), best_lin);
    wlog('   Best supported for single-subject work: %s, %s (cohort reliability\n', ...
        roi_subsets(b_rs).label, pshort{b_pp});
    wlog('   %.2f — %s).\n', best_cc, local_cohort_cc_verdict(best_cc));
end

if all(isfinite(rec_cc(:)))
    if mean(rec_cc(:,2)) > mean(rec_cc(:,1))
        wlog('   Self-connections are measured further above chance than\n');
        wlog('   between-ROI connections. Treat them as separate analyses.\n');
    else
        wlog('   Between-ROI connections are measured further above chance than\n');
        wlog('   self-connections. Treat them as separate analyses.\n');
    end
end

n_any_unrel = 0;
for i_rs = 1:n_rs_all
    q = results.qc{i_rs};
    n_any_unrel = n_any_unrel + sum(q.tier_offdiag == 1 | q.tier_diag == 1);
end
if n_any_unrel > 0
    wlog('   %d subject-by-ROI-set case(s) are no better than chance and must be\n', ...
        n_any_unrel);
    wlog('   left out of the affected analysis — see SUBJECTS TO CHECK.\n');
else
    wlog('   No subject scored at or below chance anywhere.\n');
end

% Saturated case: reliability is high across the cohort, so a null result is
% more likely genuine than a reliability artifact. This is the answer to the
% flow's "if the analysis is null, check the marginal subjects" step when the
% tier has saturated and there are no marginal subjects to check.
any_sat = false;
for i_rs = 1:n_rs_all
    q = results.qc{i_rs};
    any_sat = any_sat || q.null_offdiag_saturated || q.null_diag_saturated;
end
if any_sat
    wlog('   If a group analysis comes up null here, that is more likely a true\n');
    wlog('   null or a power issue than a reliability problem — reliability is\n');
    wlog('   high across the cohort (the significance tier is saturated).\n');
end
wlog('\n');
wlog(' Everything below is detail. Read it only if you need to know how these\n');
wlog(' recommendations were reached, or which specific subjects are affected.\n');
wlog('\n');
wlog('%s\n\n', sep_major);

%% --- AT A GLANCE -------------------------------------------------------

wlog('AT A GLANCE\n');
wlog('%s\n', sep_minor);
wlog('\n');

% The "usable overall?" verdict and its percent_usable_threshold are gone.
% With the partitions tiered separately there is no single usability answer
% for a ROI set, and collapsing to one would have to pick a partition
% silently. The table prints both rows instead.

N_roisets = numel(roi_subsets);
glance_n_exclude   = nan(N_roisets, 1);
glance_n_fail      = nan(N_roisets, 1);
glance_n_unrel     = nan(N_roisets, 1);
glance_n_pass      = nan(N_roisets, 1);
glance_n_marginal  = nan(N_roisets, 1);
glance_prop_usable = nan(N_roisets, 1);
glance_conn_all    = nan(N_roisets, 1);
glance_conn_best   = nan(N_roisets, 1);

for i_rs = 1:N_roisets
    qc_i = results.qc{i_rs};
    % Sorting uses the between-ROI partition; both are printed below.
    glance_n_fail(i_rs)      = qc_i.N_fail_partition(1);
    glance_n_unrel(i_rs)     = qc_i.N_unreliable_partition(1);
    glance_n_exclude(i_rs)   = glance_n_fail(i_rs) + glance_n_unrel(i_rs);
    glance_n_pass(i_rs)      = qc_i.N_pass_partition(1);
    glance_n_marginal(i_rs)  = qc_i.N_marginal_partition(1);
    glance_prop_usable(i_rs) = qc_i.prop_usable;

    % Report connection reliability BOTH ways. The masked figure is computed
    % over connections selected for large |mu - mu0|, and between-subject
    % variance is the ICC numerator — so quoting it alone puts a partly
    % circular number in the most prominent slot in the report. The unmasked
    % figure is the unbiased one and is listed first.
    offdiag_i  = ~logical(eye(numel(roi_subsets(i_rs).roi_names)));
    tier_off_i = qc_i.icc_c_tier(offdiag_i);
    n_est_i    = sum(isfinite(tier_off_i));
    if n_est_i > 0
        glance_conn_all(i_rs) = 100 * sum(tier_off_i >= 2) / n_est_i;
    end
    n_masked_i = sum(qc_i.mask_c(offdiag_i));
    if n_masked_i > 0
        glance_conn_best(i_rs) = 100 * sum(qc_i.icc_c_tier(qc_i.mask_c) >= 2) / n_masked_i;
    end
end

% Sort: (UNRELIABLE + FAIL) ascending, then PASS descending, on the
% between-ROI partition — that is the one most analyses use.
[~, sort_idx] = sortrows([glance_n_exclude, -glance_n_pass]);

% TWO ROWS PER ROI SET. Between-ROI and self-connections are tiered
% independently (see the final section), so there is no single "usable
% overall" answer for a ROI set — a subject can be usable for one partition
% and not the other. Reporting one number would have to pick a partition
% silently.
% FAIL is the hard gate only. A partition with no ICC in a subject that is
% not hard-gated (tier 0 there, R30) is counted under NO ICC, not FAIL; the
% two columns together are N_fail_partition.
wlog(' %-20s %-9s %6s %7s %7s %6s %6s %9s %10s\n', ...
    'ROI SET', 'PARTITION', 'PASS', 'MARG', 'UNREL', 'NO ICC', 'FAIL', 'C-R all', 'C-R best');

for k = 1:N_roisets
    i_rs = sort_idx(k);
    qc_i = results.qc{i_rs};
    conn_all_str  = local_pct_str(glance_conn_all(i_rs));
    conn_best_str = local_pct_str(glance_conn_best(i_rs));

    n_gated_i = sum(qc_i.hard_gate_flag);
    n_noicc_i = local_n_no_icc(qc_i);
    % Connection-level figures describe between-ROI connections only.
    wlog(' %-20s %-9s %6d %7d %7d %6d %6d %9s %10s\n', ...
        roi_subsets(i_rs).label, 'between', ...
        qc_i.N_pass_partition(1), qc_i.N_marginal_partition(1), ...
        qc_i.N_unreliable_partition(1), n_noicc_i(1), n_gated_i, ...
        conn_all_str, conn_best_str);
    wlog(' %-20s %-9s %6d %7d %7d %6d %6d %9s %10s\n', ...
        '', 'self', ...
        qc_i.N_pass_partition(2), qc_i.N_marginal_partition(2), ...
        qc_i.N_unreliable_partition(2), n_noicc_i(2), n_gated_i, '-', '-');
end

wlog('\n');
wlog(' PARTITION  -> between = between-ROI connections; self = self-connections.\n');
wlog('               They are tiered SEPARATELY and are not interchangeable: a\n');
wlog('               subject unreliable between-ROI is not thereby unreliable on\n');
wlog('               self-connections. Analyse them separately.\n');
wlog(' PASS       -> usable for individual-level and group analysis, in that partition.\n');
wlog(' MARGINAL   -> above chance but not significantly; usable for group analysis,\n');
wlog('               not individual-level. (MARG column above.)\n');
wlog(' UNRELIABLE -> the two halves agree no better than a mismatched pairing with\n');
wlog('               another subject. Kept in include_all for descriptive counts only.\n');
wlog(' NO ICC     -> no reliability estimate in that partition, but not\n');
wlog('               hard-gated (the other partition has one). Unusable in that\n');
wlog('               partition; still in include_all.\n');
wlog(' FAIL       -> hard-gated: no usable estimate at all. Dropped from everything.\n');
wlog(' C-R all  -> percent of ALL between-ROI connections with at least marginal\n');
wlog('             reliability (ICC_c >= %.2f). This is the unbiased figure.\n', icc_c_fail);
wlog(' C-R best -> the same percentage among best-determined connections only.\n');
wlog('             Higher by construction: those connections were selected for\n');
wlog('             large between-subject spread, which is the ICC numerator.\n');
wlog('             Read it as "how much does selection buy", not as a better\n');
wlog('             estimate. See the final section.\n');
wlog('             C-R is between-ROI only; self rows show "-" because\n');
wlog('             per-connection ICC_c is computed off-diagonal.\n');
wlog(' Table sorted by UNRELIABLE+NO ICC+FAIL (low to high), then PASS (high to low).\n');
wlog('\n');

%% --- CROSS-ROI-SET AGREEMENT (G) ---------------------------------
% A subject can be usable in one ROI set and not another, and nothing else
% in the report surfaces that automatically — Adv E gives a count but not a
% roster. Placed before SUBJECTS TO CHECK deliberately: a reader should meet
% it while still deciding which ROI set to trust.
%
% Deliberately NOT the pairwise Jaccard overlap the original design asked
% for. That is R(R-1)/2 rows — 1 at R=2 but 28 at R=8 — and the pairwise
% framing is the part that scales badly, not the useful part. Two things
% instead, both linear in R: one agreement scalar, and the rows that differ.

if N_roisets > 1
    wlog('CROSS-ROI-SET AGREEMENT\n');
    wlog('%s\n', sep_minor);
    wlog('\n');

    tm = cell(1,2); pname_g = {'between-ROI connections', 'self-connections'};
    if isfield(results, 'tier_matrix_offdiag'), tm{1} = results.tier_matrix_offdiag; end
    if isfield(results, 'tier_matrix_diag'),    tm{2} = results.tier_matrix_diag;    end

    if isempty(tm{1}) || isempty(tm{2})
        wlog(' Tier matrices unavailable — re-run the pipeline to populate them.\n\n');
    else
        N_subs_g = size(tm{1}, 2);
        sub_ids_g = local_glance_sub_ids(results.qc{1}, N_subs_g);

        % Agreement scalar: same USABILITY (Tier >= 2) in every ROI set.
        % That is the question a reader actually has — am I analysing the
        % same people? — and it ignores 2-vs-3 moves that change nothing
        % about who is in the group sample.
        wlog(' Subjects whose group-analysis usability is identical across all %d ROI sets:\n', ...
            N_roisets);
        for pp = 1:2
            T = tm{pp};
            usable = T >= 2;  usable(isnan(T)) = false;
            same = all(usable == repmat(usable(1,:), N_roisets, 1), 1);
            wlog('   %-24s : %d / %d (%.1f%%)\n', pname_g{pp}, ...
                sum(same), N_subs_g, 100*sum(same)/N_subs_g);
        end
        wlog('\n');

        % Discordant rows: any subject whose tier is not constant across sets.
        % Tier 0 (NaN in the matrix) is FAIL only when the subject is hard-gated
        % in that ROI set; otherwise that partition has no ICC (R30) and is
        % labelled NO ICC, as in the glance table.
        tlab = {'FAIL','UNREL','MARG','PASS'};
        any_disc = false;
        any_noicc = false;
        for pp = 1:2
            T = tm{pp};
            Tf = T; Tf(isnan(Tf)) = 0;
            disc = find(~all(Tf == repmat(Tf(1,:), N_roisets, 1), 1));
            if isempty(disc), continue; end
            any_disc = true;
            wlog(' Tier differs between ROI sets — %s:\n', pname_g{pp});
            hdr = sprintf('   %-26s', 'Subject');
            for i_rs = 1:N_roisets
                hdr = [hdr sprintf(' %-13s', roi_subsets(i_rs).label)]; %#ok<AGROW>
            end
            wlog('%s\n', hdr);
            for k = disc
                row = sprintf('   %-26s', sub_ids_g{k});
                for i_rs = 1:N_roisets
                    lab_k = tlab{Tf(i_rs,k)+1};
                    if Tf(i_rs,k) == 0 && ~results.qc{i_rs}.hard_gate_flag(k)
                        lab_k = 'NO ICC';
                        any_noicc = true;
                    end
                    row = [row sprintf(' %-13s', lab_k)]; %#ok<AGROW>
                end
                wlog('%s\n', row);
            end
            wlog('\n');
        end
        if ~any_disc
            wlog(' No subject changes tier between ROI sets.\n\n');
        end
        if any_noicc
            wlog(' NO ICC = no reliability estimate in that partition and ROI set, but\n');
            wlog(' not hard-gated; FAIL = hard-gated.\n\n');
        end

        wlog(' A tier that moves between ROI sets is not an error. The ROI sets\n');
        wlog(' differ in size and composition, so each subject is scored against\n');
        wlog(' a different null in each. Use it to decide which ROI set to trust\n');
        wlog(' for a given subject, not to average the two.\n');
        wlog('\n');
        wlog('%s\n\n', sep_major);
    end
end

%% --- SUBJECTS TO CHECK (top ROI set only) ------------------------

best_rs = sort_idx(1);

qc_best = results.qc{best_rs};
N_subs_best = qc_best.N_subs;
if isfield(qc_best, 'subject_ids') && numel(qc_best.subject_ids) == N_subs_best
    sub_ids_best = qc_best.subject_ids;
else
    sub_ids_best = arrayfun(@(k) sprintf('sub_%03d', k), 1:N_subs_best, ...
        'UniformOutput', false);
end

wlog('SUBJECTS TO CHECK (%s)\n', roi_subsets(best_rs).label);
wlog('%s\n', sep_minor);
wlog('\n');

wlog(' FAIL — DO NOT USE\n');
wlog('   No usable estimate: dropped from every analysis, including\n');
wlog('   descriptive counts (not in include_all).\n');
n_fail0 = 0;
for i = 1:N_subs_best
    if qc_best.hard_gate_flag(i)
        wlog('   %-24s reason: %s\n', sub_ids_best{i}, qc_best.exclusion_reason{i});
        n_fail0 = n_fail0 + 1;
    end
end
if n_fail0 == 0, wlog('   (none)\n'); end
wlog('   (N=%d total)\n\n', n_fail0);

wlog(' UNRELIABLE IN AT LEAST ONE PARTITION — DO NOT USE THERE\n');
wlog('   The two halves agree no better than a mismatched pairing with another\n');
wlog('   subject, so the estimate is not demonstrably about this person. The\n');
wlog('   subject is excluded from THAT partition''s group and individual\n');
wlog('   analyses only, and stays usable in the other. Retained in include_all\n');
wlog('   so "successfully inverted" denominators stay correct.\n');
n_unrel = 0;
for i = 1:N_subs_best
    if ~qc_best.hard_gate_flag(i) && ...
            (qc_best.tier_offdiag(i) == 1 || qc_best.tier_diag(i) == 1)
        wlog('   %-24s %s\n', sub_ids_best{i}, qc_best.fail_reason{i});
        n_unrel = n_unrel + 1;
    end
end
if n_unrel == 0, wlog('   (none)\n'); end
wlog('   (N=%d total)\n\n', n_unrel);

% NO ICC: tier 0 in one partition without a hard gate (the other partition
% has an ICC, or gate 1b would have fired). Not FAIL; whether such a subject
% should be gated is R30's question. Listed only when there is one.
noicc_best = [qc_best.tier_offdiag(:) == 0, qc_best.tier_diag(:) == 0] & ...
    ~qc_best.hard_gate_flag(:);
if any(noicc_best(:))
    wlog(' NO ICC IN ONE PARTITION — NOT USABLE THERE\n');
    wlog('   No reliability estimate in that partition (no ICC or no null\n');
    wlog('   percentile), but not hard-gated: the other partition has one.\n');
    wlog('   Not usable in that partition; retained in include_all.\n');
    pname_nb = {'between-ROI', 'self'};
    for pp = 1:2
        idx_nb = find(noicc_best(:, pp));
        if isempty(idx_nb)
            wlog('   NO ICC (%s): (none)\n', pname_nb{pp});
        else
            wlog('   NO ICC (%s): %s\n', pname_nb{pp}, ...
                strjoin(sub_ids_best(idx_nb), ', '));
        end
    end
    wlog('   (N=%d total)\n\n', sum(any(noicc_best, 2)));
end

wlog(' MARGINAL — CHECK BEFORE INDIVIDUAL USE (between-ROI connections)\n');
wlog('   Above chance but not significantly so, so usable for group analysis\n');
wlog('   but not individual-level. Check the notes below.\n');
n_yellow = 0;
for i = 1:N_subs_best
    if qc_best.tier_offdiag(i) == 2
        % The percentile is the tier criterion, so it always leads. Advisories
        % are appended, never substituted — a subject with an advisory still
        % needs its percentile shown or the tier looks unexplained.
        adv_parts = {sprintf('halves beat %.0f%% of its own null pairings', ...
            100*qc_best.null_offdiag_pctile(i))};
        if qc_best.adv_logF(i), adv_parts{end+1} = plain_reason('logF low'); end %#ok
        if qc_best.adv_reliability(i), adv_parts{end+1} = plain_reason('reliability outlier'); end %#ok
        if qc_best.adv_bias(i), adv_parts{end+1} = plain_reason('bias index'); end %#ok
        if qc_best.adv_ec_outlier(i), adv_parts{end+1} = plain_reason('EC outlier'); end %#ok
        wlog('   %-24s %s\n', sub_ids_best{i}, strjoin(adv_parts, '; '));
        n_yellow = n_yellow + 1;
    end
end
wlog('   (N=%d total)\n\n', n_yellow);

wlog(' CLEAR TO USE (individual-level)\n');
wlog('   between-ROI connections : %d subjects\n', sum(qc_best.tier_offdiag == 3));
wlog('   self-connections        : %d subjects\n\n', sum(qc_best.tier_diag == 3));
wlog('%s\n\n', sep_major);

%% --- APPENDIX: detailed per-ROI-set results ---------------------------

wlog('APPENDIX — DETAILED RESULTS PER ROI SET\n');
wlog('%s\n\n', sep_major);

for i_rs = 1:N_roisets

    rs       = roi_subsets(i_rs);
    rs_label = rs.label;
    rs_field = matlab.lang.makeValidName(rs_label);
    N_ROIs   = numel(rs.roi_names);
    qc_i     = results.qc{i_rs};
    N_subs_i = qc_i.N_subs;

    % Subject IDs
    if isfield(qc_i, 'subject_ids') && numel(qc_i.subject_ids) == N_subs_i
        sub_ids = qc_i.subject_ids;
    else
        sub_ids = arrayfun(@(k) sprintf('sub_%03d', k), 1:N_subs_i, ...
            'UniformOutput', false);
    end

    wlog('%s\n', sep_major);
    wlog('ROI SET: %s  (%d ROIs)\n', rs_label, N_ROIs);
    wlog('%s\n', sep_minor);

    %% 1. Acquisition context
    fc_cells_i = {};
    if isfield(results, 'fc'), fc_cells_i = results.fc(i_rs, :); end
    local_print_acq_context(@wlog, params, N_ROIs, N_subs_i, sep_minor, fc_cells_i);

    %% 2. Subject summary
    wlog(' SUBJECT SUMMARY\n');
    wlog(' %s\n', sep_minor);
    wlog('   Total subjects            : %d\n', N_subs_i);
    wlog('\n');
    n_hg = sum(qc_i.hard_gate_flag);
    wlog(' Tier 0 — Fail       : %d [hard-gated; not in include_all]\n', n_hg);

    % Gate-type breakdown — which hard gate sent each Tier 0 subject there
    n_cos = sum(cellfun(@(x) contains(x,'cosine'),          qc_i.hard_gate_type));
    n_nor = sum(cellfun(@(x) contains(x,'no_reliability'),  qc_i.hard_gate_type));
    if n_hg > 0
        wlog('     Gate 1a (inversion failed, cosine < 0) : %d\n', n_cos);
        wlog('     Gate 1b (no reliability in either partition) : %d\n', n_nor);
    end
    wlog('\n');
    wlog('   Tiers are assigned SEPARATELY per partition, against that\n');
    wlog('   partition''s own mismatched-pair null. See the final section.\n');
    wlog('\n');
    wlog('   %-38s %8s %8s\n', '', 'between', 'self');
    n_noicc_rs = local_n_no_icc(qc_i);
    wlog('   %-38s %8d %8d\n', 'Tier 0 — No ICC (not hard-gated)', ...
        n_noicc_rs(1), n_noicc_rs(2));
    wlog('   %-38s %8d %8d\n', 'Tier 1 — Unreliable (<= 50th pct)', ...
        qc_i.N_unreliable_partition(1), qc_i.N_unreliable_partition(2));
    wlog('   %-38s %8d %8d\n', 'Tier 2 — Marginal   (p >= 0.05)', ...
        qc_i.N_marginal_partition(1), qc_i.N_marginal_partition(2));
    wlog('   %-38s %8d %8d\n', 'Tier 3 — Pass       (p <  0.05)', ...
        qc_i.N_pass_partition(1), qc_i.N_pass_partition(2));
    wlog('\n');
    wlog('   include_all                          : %d subjects\n', sum(qc_i.include_all));
    wlog('   %-36s %8d %8d\n', 'include_group      (Tier 2+3)', ...
        sum(qc_i.include_group_offdiag), sum(qc_i.include_group_diag));
    wlog('   %-36s %8d %8d\n', 'include_individual (Tier 3)', ...
        sum(qc_i.include_individual_offdiag), sum(qc_i.include_individual_diag));

    %% 3. Advisory flag summary
    wlog('\n');
    wlog(' ADVISORY FLAGS\n');
    wlog(' %s\n', sep_minor);
    valid = ~qc_i.hard_gate_flag;
    n_v   = sum(valid);
    wlog('   (non-hard-gated N = %d)\n\n', n_v);

    wlog('   Adv A  logF anomalously low           : %d  (%.1f%%)\n', ...
        sum(qc_i.adv_logF(valid)),        pct(qc_i.adv_logF(valid)));
    wlog('   Adv B  reliability outlier (low tail)  : %d  (%.1f%%)\n', ...
        sum(qc_i.adv_reliability(valid)), pct(qc_i.adv_reliability(valid)));
    wlog('   Adv C  bias index below threshold      : %d  (%.1f%%)\n', ...
        sum(qc_i.adv_bias(valid)),        pct(qc_i.adv_bias(valid)));
    wlog('   Adv D  EC Mahalanobis outlier          : %d  (%.1f%%)\n', ...
        sum(qc_i.adv_ec_outlier(valid)),  pct(qc_i.adv_ec_outlier(valid)));
    wlog('   Adv E  cross-ROI-set tier discordance  : %d  (%.1f%%)\n', ...
        sum(qc_i.adv_crossnet(valid)),    pct(qc_i.adv_crossnet(valid)));
    wlog('   Review recommended (>= 2 advisories)  : %d  (%.1f%%)\n', ...
        sum(qc_i.review_recommended(valid)), pct(qc_i.review_recommended(valid)));

    % Advisory co-occurrence (A-D)
    adv_mat = [qc_i.adv_logF(valid), qc_i.adv_reliability(valid), ...
               qc_i.adv_bias(valid), qc_i.adv_ec_outlier(valid)];
    adv_labels = {'A','B','C','D'};
    has_cooccur = false;
    for ai = 1:4
        for aj = (ai+1):4
            n_both = sum(adv_mat(:,ai) & adv_mat(:,aj));
            if n_both > 0
                if ~has_cooccur
                    wlog('\n   Advisory co-occurrence:\n');
                    has_cooccur = true;
                end
                wlog('     Adv %s ∩ Adv %s : %d subject(s)\n', ...
                    adv_labels{ai}, adv_labels{aj}, n_both);
            end
        end
    end

    %% 4. Reliability summary
    wlog('\n');
    wlog(' SUBJECT-LEVEL STABILITY (split-half reliability)\n');
    wlog(' %s\n', sep_minor);
    ig = qc_i.include_group_offdiag;
    n_ig = sum(ig);

    if n_ig > 0
        s = qc_i.icc_s_summary;
        wlog(' Spearman-Brown corrected ICC(3,1), Fisher-z averaged over subjects.\n');
        wlog(' Between-ROI and self-connections are reported separately and are never\n');
        wlog(' pooled — a pooled figure is dominated by the gap between the two priors\n');
        wlog(' and sits near 1.00 for everyone regardless of data quality.\n');
        wlog('\n');
        wlog(' READ THE ICC NEXT TO ITS NULL, NEVER ALONE. "Null" is the same ICC\n');
        wlog(' computed by pairing one subject''s FIRST half with a DIFFERENT\n');
        wlog(' subject''s SECOND half — shared parcellation geometry and prior, no\n');
        wlog(' shared subject. It is the floor an ICC has to clear, and it is not\n');
        wlog(' zero. "Above chance" is the chance-corrected column: 0 = chance,\n');
        wlog(' 1 = perfect. It is the only figure comparable across partitions and\n');
        wlog(' across ROI sets.\n');
        wlog('\n');
        wlog('  %-38s %8s %8s %8s %11s\n', ...
            'BETWEEN-ROI CONNECTIONS', 'Mean', 'Min', 'Max', 'vs null');
        wlog('  %-38s %8.3f %8.3f %8.3f\n', '  all connections', ...
            s.icc_s_offdiag.mean, s.icc_s_offdiag.min, s.icc_s_offdiag.max);
        wlog('  %-38s %8.3f %8.3f %8.3f %11.3f\n', '  best-determined only', ...
            s.icc_s_offdiag_masked.mean, s.icc_s_offdiag_masked.min, ...
            s.icc_s_offdiag_masked.max, s.cc_offdiag.mean);
        wlog('  %-38s %8.3f %8.3f %8.3f\n', '    mismatched-pair null', ...
            s.null_offdiag.mean, s.null_offdiag.min, s.null_offdiag.max);
        wlog('  %-38s %8.3f %8.3f %8.3f\n', '  Pearson r (best-determined)', ...
            s.pearson_r_masked.mean, s.pearson_r_masked.min, s.pearson_r_masked.max);
        wlog('  %-38s %8.3f %8.3f %8.3f\n', '  bias index (ICC minus Pearson r)', ...
            s.bias_index.mean, s.bias_index.min, s.bias_index.max);
        wlog('\n');
        wlog('  %-38s %8s %8s %8s %11s\n', ...
            'SELF-CONNECTIONS', 'Mean', 'Min', 'Max', 'vs null');
        wlog('  %-38s %8.3f %8.3f %8.3f %11.3f\n', '  all self-connections (never masked)', ...
            s.icc_s_diag.mean, s.icc_s_diag.min, s.icc_s_diag.max, s.cc_diag.mean);
        wlog('  %-38s %8.3f %8.3f %8.3f\n', '    mismatched-pair null', ...
            s.null_diag.mean, s.null_diag.min, s.null_diag.max);
        wlog('\n');
        wlog(' Chance-corrected reliability, between-ROI : %.3f\n', s.cc_offdiag.mean);
        wlog(' Chance-corrected reliability, self        : %.3f\n', s.cc_diag.mean);
        wlog('\n');
        wlog(' No Cicchetti grade is given. Those benchmarks are for TEST-RETEST\n');
        wlog(' reliability and assume a measure whose floor is zero; this one has a\n');
        wlog(' floor of %.2f (between-ROI) and %.2f (self). Grading the raw ICC\n', ...
            s.null_offdiag.mean, s.null_diag.mean);
        wlog(' against them would overstate it by roughly the size of the null.\n');
        % Adv B is assigned to every non-hard-gated subject, but this line is
        % restricted to include_group_offdiag. A Tier 1 subject can therefore
        % carry Adv B and not be counted here — which reads as a contradiction
        % against the advisory table unless both totals are shown.
        n_out_grp = sum(qc_i.outlier_flag(ig));
        n_out_all = sum(qc_i.outlier_flag(~qc_i.hard_gate_flag));
        wlog(' Reliability outliers (Adv B, z < -%.1f)\n', outlier_z);
        wlog('   within include_group_offdiag : %d / %d\n', n_out_grp, n_ig);
        if n_out_all > n_out_grp
            wlog('   all non-hard-gated subjects  : %d / %d  (%d already Tier 1,\n', ...
                n_out_all, sum(~qc_i.hard_gate_flag), n_out_all - n_out_grp);
            wlog('       so excluded from the group set and not counted above)\n');
        end
    else
        wlog(' No include_group_offdiag subjects — ICC summary not computed.\n');
    end

    % Fit metrics
    wlog('\n');
    wlog('   Fit metrics (all non-hard-gated subjects, N=%d):\n', n_v);
    cos_v  = qc_i.cosine_sim(valid);
    logF_v = qc_i.logF(valid);
    wlog('   cosine_sim_mean  : mean=%.3f  min=%.3f  max=%.3f\n', ...
        mean(cos_v,'omitnan'), min(cos_v,[],'omitnan'), max(cos_v,[],'omitnan'));
    wlog('   logF             : mean=%.2f  min=%.2f  max=%.2f\n', ...
        mean(logF_v,'omitnan'), min(logF_v,[],'omitnan'), max(logF_v,[],'omitnan'));

    % connection mask note
    wlog('\n');
    if strcmpi(kmeth, 'top_quartile')
        wlog(' Best-determined mask: %s, keeping the top %.0f%% of between-ROI\n', ...
            kmeth, 100*(1-k_p));
    else
        wlog(' Best-determined mask: %s of between-ROI\n', kmeth);
    end
    wlog(' connections; median %d selected. Self-connections are never masked.\n', ...
        qc_i.mask_n_median);
    if qc_i.mask_n_median < k_min_conn
        wlog(' NOTE: median mask size below configured minimum (%d) — see log warnings.\n', k_min_conn);
    end

    %% 5. Per-connection ICC
    wlog('\n');
    wlog(' CONNECTION-LEVEL STABILITY (per-connection ICC_c; diagnostic only)\n');
    wlog(' %s\n', sep_minor);

    if ~isnan(qc_i.icc_c_mean_offdiag)
        wlog(' Mean ICC_c (between-ROI, all)             : %.3f   <- unbiased\n', ...
            qc_i.icc_c_mean_offdiag);
        wlog(' Mean ICC_c (between-ROI, best-determined) : %.3f   <- selected\n', ...
            qc_i.icc_c_mean_masked);
        wlog(' Mean ICC_c (self-connections, never masked): %.3f\n', ...
            qc_i.icc_c_mean_diag);
        wlog(' The two partitions are reported side by side, not differenced.\n');
        wlog(' They carry different priors, scales and item counts, so a\n');
        wlog(' self-minus-between contrast is not a meaningful quantity.\n');
        % Sensitivity line only when reliability outliers actually exist —
        % otherwise it reproduces the "all" figure exactly, every run.
        if any(qc_i.outlier_flag(qc_i.include_group_offdiag))
            wlog(' Mean ICC_c (between-ROI, reliability outliers excluded) : %.3f\n', ...
                qc_i.icc_c_mean_offdiag_no_outlier);
        end

        offdiag = ~logical(eye(N_ROIs));
        icc_c_v = qc_i.icc_c(offdiag);
        icc_ct  = qc_i.icc_c_tier(offdiag);
        n_off_total = sum(offdiag(:));
        n_finite    = sum(isfinite(icc_c_v));
        n_ct1 = sum(icc_ct == 1, 'omitnan');
        n_ct2 = sum(icc_ct == 2, 'omitnan');
        n_ct3 = sum(icc_ct == 3, 'omitnan');

        wlog('\n');
        wlog('   Connection breakdown (off-diagonal, N=%d):\n', n_off_total);
        wlog('   Estimable (>= 3 subjects)        : %d  (%.1f%%)\n', ...
            n_finite, 100*n_finite/n_off_total);
        if n_finite > 0
            % Absolute cuts on ICC_c, not subject tiers: no Fail / Pass words,
            % which mean the hard gate and subject Tier 3 elsewhere.
            wlog('   ICC_c below %.2f                : %d  (%.1f%% of estimable)\n', ...
                icc_c_fail, n_ct1, 100*n_ct1/n_finite);
            wlog('   ICC_c %.2f to below %.2f        : %d  (%.1f%% of estimable)\n', ...
                icc_c_fail, icc_c_pass, n_ct2, 100*n_ct2/n_finite);
            wlog('   ICC_c %.2f and above            : %d  (%.1f%% of estimable)\n', ...
                icc_c_pass, n_ct3, 100*n_ct3/n_finite);
        end

        % ICC_c null — measured, not assumed. See the appendix.
        if isfield(qc_i, 'icc_c_null') && isfield(qc_i.icc_c_null, 'n_perm') ...
                && qc_i.icc_c_null.n_perm > 0
            cn = qc_i.icc_c_null;
            wlog('\n');
            wlog('   ICC_c null (subject labels permuted, %d draws):\n', cn.n_perm);
            wlog('     mean %+.3f   SD %.3f   95th pct %+.3f   99th pct %+.3f\n', ...
                cn.offdiag_mean, cn.offdiag_sd, cn.offdiag_p95, cn.offdiag_p99);
            wlog('     Connections above the null 95th pct : %d / %d (%.1f%%)\n', ...
                cn.n_above_p95, cn.n_offdiag, 100*cn.n_above_p95/cn.n_offdiag);
            wlog('     The null is centred near ZERO — unlike ICC_s, which has a\n');
            wlog('     floor of ~0.4-0.7. Its items are subjects, not connections,\n');
            wlog('     so there is no shared parcellation geometry to inflate it.\n');
            wlog('     But with %d subjects a single ICC_c is very noisy (SD %.2f),\n', ...
                sum(qc_i.include_group_offdiag), cn.offdiag_sd);
            wlog('     so a high value is easy to reach by chance.\n');
            wlog('     The tier cuts land at:\n');
            wlog('       %.2f -> %.1fth percentile of the null  (~p = %.3f)\n', ...
                icc_c_fail, 100*cn.pct_of_null_at_fail, 1-cn.pct_of_null_at_fail);
            wlog('       %.2f -> %.1fth percentile of the null  (~p = %.3f)\n', ...
                icc_c_pass, 100*cn.pct_of_null_at_pass, 1-cn.pct_of_null_at_pass);
            wlog('     Expected chance connections above each cut: %.0f and %.0f.\n', ...
                (1-cn.pct_of_null_at_fail)*cn.n_offdiag, ...
                (1-cn.pct_of_null_at_pass)*cn.n_offdiag);
        end

        n_masked = sum(qc_i.mask_c(offdiag));
        wlog('\n');
        wlog(' connection mask connections : %d / %d\n', n_masked, n_off_total);
        if n_masked > 0
            n_usable_str = sum(qc_i.icc_c_tier(qc_i.mask_c) >= 2, 'omitnan');
            wlog(' Tier 2 & 3 within mask : %d / %d (%.1f%%)\n', n_usable_str, n_masked, 100*n_usable_str/n_masked);
            n_pass_str = sum(qc_i.icc_c_tier(qc_i.mask_c) == 3, 'omitnan');
            wlog(' Tier 3 within mask : %d / %d (%.1f%%)\n', ...
            n_pass_str, n_masked, 100*n_pass_str/n_masked);
        end
    else
        wlog('   Not computed (fewer than 3 include_group_offdiag subjects).\n');
    end

    %% 6. Posterior informativeness
    wlog('\n');
    wlog(' HOW DATA-INFORMED THE MODEL WAS\n');
    wlog(' %s\n', sep_minor);
    wlog('   R (posterior/prior variance ratio):\n');
    wlog('     Mean (between-ROI, all)             : %.4g\n', qc_i.R_mean_offdiag);
    wlog('     Mean (between-ROI, best-determined) : %.4g\n', qc_i.R_mean_masked);
    wlog('     Mean (self-connections)             : %.4g\n', qc_i.R_mean_diag);
    wlog('   Posterior SNR |posterior mean - prior mean| / posterior SD:\n');
    wlog('     Mean (between-ROI, all)             : %.4g\n', qc_i.snr_mean_offdiag);
    wlog('     Mean (between-ROI, best-determined) : %.4g\n', qc_i.snr_mean_masked);
    wlog('     Mean (self-connections)             : %.4g\n', qc_i.snr_mean_diag);
    wlog('\n');
    wlog('   R near 1 means the data barely narrowed the posterior; the prior\n');
    wlog('   dominates. Posterior SNR is how far the data moved each estimate\n');
    wlog('   AWAY FROM ITS PRIOR, in units of the uncertainty that remains, so\n');
    wlog('   it is comparable between self- and between-ROI connections even\n');
    wlog('   though their priors differ (-0.5 vs 0). Values well below 1 mean\n');
    wlog('   no connection is distinguishable from its prior.\n');

    %% 6b. EC vs FC
    if isfield(qc_i, 'ec_vs_fc') && isfield(qc_i.ec_vs_fc, 'fc_available') ...
            && qc_i.ec_vs_fc.fc_available
        ef = qc_i.ec_vs_fc;
        wlog('\n');
        wlog(' EC vs FUNCTIONAL CONNECTIVITY\n');
        wlog(' %s\n', sep_minor);
        wlog(' FC is a plain correlation over the same timeseries rDCM was fitted\n');
        wlog(' to, on the same split halves. It answers whether rDCM is telling\n');
        wlog(' you anything a correlation would not.\n');
        wlog('\n');
        wlog(' HOW MUCH OF EC IS JUST FC?\n');
        wlog('   corr(EC, FC), off-diagonal            : %+.3f\n', ef.ec_fc_corr_mean);
        if isfinite(ef.ec_fc_corr_sym_mean)
            wlog('   corr(symmetric part of EC, FC)        : %+.3f   (R^2 = %.0f%%)\n', ...
                ef.ec_fc_corr_sym_mean, 100*ef.ec_fc_corr_sym_mean^2);
        else
            wlog('   corr(symmetric part of EC, FC)        : n/a\n');
        end
        wlog('   FC is symmetric, so the ANTIsymmetric part of EC — the\n');
        wlog('   directional part — is orthogonal to it by construction and\n');
        wlog('   cannot be predicted from FC at all. The figure above is\n');
        wlog('   therefore the share of EC that a correlation already gives you.\n');
        if isfinite(ef.ec_fc_corr_sym_mean)
            if ef.ec_fc_corr_sym_mean >= 0.95
                wlog('   >> NEAR-IDENTICAL. rDCM has returned essentially a linear\n');
                wlog('      transform of the covariance structure. Treat EC results\n');
                wlog('      as FC results unless the asymmetry carries them.\n');
            elseif ef.ec_fc_corr_sym_mean >= 0.70
                wlog('   >> LARGELY SHARED. The symmetric part of EC is mostly FC;\n');
                wlog('      EC''s value-add is concentrated in the asymmetry.\n');
            else
                wlog('   >> SUBSTANTIALLY DIFFERENT. EC carries structure FC does not,\n');
                wlog('      in the symmetric part as well as the directional one.\n');
            end
        end
        wlog('\n');
        wlog(' IS EC LESS RELIABLE THAN FC ON THE SAME HALVES?\n');
        ec_cc_grp = mean(qc_i.cc_offdiag(qc_i.include_group_offdiag), 'omitnan');
        igo = qc_i.include_group_offdiag;
        wlog('   %-22s %9s %9s %13s\n', '', 'raw ICC', 'its null', 'above chance');
        wlog('   %-22s %9.3f %9.3f %13.3f\n', 'FC split-half', ...
            mean(ef.fc_icc_s(igo), 'omitnan'), ...
            mean(ef.fc_null_mean(igo), 'omitnan'), ef.fc_cc_mean);
        wlog('   %-22s %9.3f %9.3f %13.3f\n', 'EC split-half', ...
            mean(qc_i.icc_s_offdiag_masked(igo), 'omitnan'), ...
            mean(qc_i.null_offdiag_mean(igo), 'omitnan'), ec_cc_grp);
        wlog('   difference (FC - EC)                  : %+.3f\n', ef.ec_reliability_cost);
        wlog('   Both are chance-corrected against their OWN mismatched-pair\n');
        wlog('   nulls. FC has the same floor problem as EC — pairing two\n');
        wlog('   subjects'' FC halves also shares the parcellation — so a raw\n');
        wlog('   ICC difference would subtract one inflated number from another.\n');
        if isfinite(ef.ec_reliability_cost)
            if ef.ec_reliability_cost > 0.05
                wlog('   >> FC is measured further above chance. That gap is what\n');
                wlog('      modelling costs in reliability.\n');
            elseif ef.ec_reliability_cost < -0.05
                wlog('   >> EC is measured further above chance than FC.\n');
            else
                wlog('   >> EC and FC are about equally far above chance.\n');
            end
        end
        wlog('\n');
        wlog(' UPSTREAM DATA PROBLEM, OR INVERSION PROBLEM?\n');
        % Scored: subjects with FC and a between-ROI tier (not hard-gated, and
        % an ICC in that partition). The rest have no cell to go in: counting
        % them as "ok" would credit an estimate or an FC that does not exist.
        fq = qc_i.fc_quality_flag(:);
        eb = qc_i.tier_offdiag(:) == 1;
        sc = ~qc_i.hard_gate_flag(:) & qc_i.tier_offdiag(:) >= 1 & ...
            isfinite(qc_i.fc_mean_abs(:));
        wlog('   %-26s %14s %14s\n', '', 'EC ok', 'EC unreliable');
        wlog('   %-26s %14d %14d\n', 'FC ok',       sum(sc & ~fq & ~eb), sum(sc & ~fq & eb));
        wlog('   %-26s %14d %14d\n', 'FC degraded', sum(sc & fq & ~eb),  sum(sc & fq & eb));
        if any(~sc)
            n_ns_hg = sum(qc_i.hard_gate_flag(:));
            n_ns_ni = sum(~qc_i.hard_gate_flag(:) & qc_i.tier_offdiag(:) == 0);
            n_ns_fc = sum(~qc_i.hard_gate_flag(:) & qc_i.tier_offdiag(:) >= 1 & ...
                ~isfinite(qc_i.fc_mean_abs(:)));
            wlog('   not scored: %d  (hard-gated %d; no between-ROI ICC %d; no FC %d)\n', ...
                sum(~sc), n_ns_hg, n_ns_ni, n_ns_fc);
        end
        wlog('   FC degraded = mean |FC| more than %.1f robust SD below the\n', outlier_z);
        wlog('   reference set. Degraded BOTH points upstream — motion, coverage,\n');
        wlog('   preprocessing. Normal FC with unreliable EC points at the\n');
        wlog('   inversion instead. The two need different responses, and no\n');
        wlog('   other diagnostic here separates them.\n');
        wlog('   mean |FC| across subjects : %.3f  [%.3f .. %.3f]\n', ...
            mean(qc_i.fc_mean_abs, 'omitnan'), ...
            min(qc_i.fc_mean_abs), max(qc_i.fc_mean_abs));
        wlog('\n');
    end

    %% 7. Asymmetry
    wlog('\n');
    wlog(' DIRECTIONALITY / ASYMMETRY\n');
    wlog(' %s\n', sep_minor);
    wlog(' Question: Is directionality reliably non-trivial?\n');
    wlog(' (paired t-test per connection, FDR-BH corrected)\n');
    wlog(' Pairs tested (all)                      : %d\n', numel(qc_i.ec_vs_fc.direction_pvals_unmasked));
    wlog(' Significant after FDR (all)             : %.1f%%\n', qc_i.ec_vs_fc.direction_pct_sig_unmasked);
    wlog(' Pairs tested (best-determined)          : %d\n', numel(qc_i.ec_vs_fc.direction_pvals_masked));
    wlog(' Significant after FDR (best-determined) : %.1f%%\n', qc_i.ec_vs_fc.direction_pct_sig_masked);
    wlog(' Answer                                  : %s\n', yn_str(qc_i.ec_vs_fc.directionality_nontrivial));

    %% 8. Per-subject table
    wlog('\n');
    wlog(' PER-SUBJECT TABLE (non-hard-gated)\n');
    wlog(' %s\n', sep_minor);
    wlog(' Two tiers per subject: between-ROI (bt) and self-connections (sf).\n');
    wlog(' pct = where the subject''s split-half agreement falls in its OWN\n');
    wlog(' mismatched-pair null. Tier 3 needs >= 95%%, Tier 1 is <= 50%%. Resolution\n');
    % One pairing is 1/(2(na-1)), na = the subjects scorable in that
    % partition (as bcx_rdcm_qc_group counts them for the saturation flag).
    na_bt = sum(isfinite(qc_i.null_offdiag_pctile));
    na_sf = sum(isfinite(qc_i.null_diag_pctile));
    if na_bt == na_sf
        res_str = local_res_str(na_bt);
    else
        res_str = sprintf('between-ROI %s, self %s', ...
            local_res_str(na_bt), local_res_str(na_sf));
    end
    wlog(' is one pairing of its null\n');
    wlog('   (%s),\n', res_str);
    wlog(' so subjects either side of a cut by less than that are not meaningfully\n');
    wlog(' different — read the percentile, not the tier.\n');
    wlog(' NOI = NO ICC: no reliability estimate in that partition, not hard-gated.\n');
    wlog(' ccR = rank by chance-corrected reliability (cc) within the cohort, 1 =\n');
    wlog(' most reliable. cc keeps ordering subjects after pct saturates at 100%%.\n');
    % Saturation note: this table is for this ROI set (the appendix loop), so
    % flag it when its percentile column can no longer separate subjects.
    sat_which = {};
    if qc_i.null_offdiag_saturated, sat_which{end+1} = 'between-ROI'; end %#ok
    if qc_i.null_diag_saturated,    sat_which{end+1} = 'self';        end %#ok
    if ~isempty(sat_which)
        wlog(' NOTE: pct is SATURATED here (%s) — most subjects beat all but at\n', ...
            strjoin(sat_which, ' & '));
        wlog(' most one pairing of their null, so pct cannot separate them; order by\n');
        wlog(' ccR instead.\n');
    end
    wlog(' %-26s %4s %4s %7s %5s %4s %7s %5s %4s %7s %7s %6s Adv\n', ...
        'Subject', 'bt', 'sf', 'ICC_bt', 'pct', 'ccR', 'ICC_sf', 'pct', 'ccR', ...
        'cosine', 'logF', 'bias');
    wlog(' %s\n', repmat('-', 1, 116));

    tier_short = {'UNR','MRG','PAS'};   % index = tier (1..3)
    for i = 1:N_subs_i
        if qc_i.hard_gate_flag(i), continue; end
        tb = qc_i.tier_offdiag(i);  ts = qc_i.tier_diag(i);
        if tb >= 1, lb = tier_short{tb}; else, lb = 'NOI'; end
        if ts >= 1, ls = tier_short{ts}; else, ls = 'NOI'; end

        % Advisory string: compact list of fired advisories
        adv_parts = {};
        if qc_i.adv_logF(i),        adv_parts{end+1} = 'A'; end %#ok
        if qc_i.adv_reliability(i), adv_parts{end+1} = 'B'; end %#ok
        if qc_i.adv_bias(i),        adv_parts{end+1} = 'C'; end %#ok
        if qc_i.adv_ec_outlier(i),  adv_parts{end+1} = 'D'; end %#ok
        if qc_i.adv_crossnet(i),    adv_parts{end+1} = 'E'; end %#ok
        if isempty(adv_parts)
            adv_str = '';
        else
            adv_str = ['Adv ' strjoin(adv_parts, '+')];
            if qc_i.review_recommended(i)
                adv_str = [adv_str ' REVIEW']; %#ok
            end
        end

        % cc rank within cohort — '-' when the subject was not scorable.
        if isfinite(qc_i.cc_offdiag_rank(i))
            rbt = sprintf('%d', round(qc_i.cc_offdiag_rank(i)));
        else
            rbt = '-';
        end
        if isfinite(qc_i.cc_diag_rank(i))
            rsf = sprintf('%d', round(qc_i.cc_diag_rank(i)));
        else
            rsf = '-';
        end

        wlog(' %-26s %4s %4s %7.3f %4.0f%% %4s %7.3f %4.0f%% %4s %7.3f %7.2f %6.3f %s\n', ...
            sub_ids{i}, lb, ls, ...
            qc_i.icc_s_offdiag_masked(i), 100*qc_i.null_offdiag_pctile(i), rbt, ...
            qc_i.icc_s_diag_masked(i),    100*qc_i.null_diag_pctile(i),   rsf, ...
            qc_i.cosine_sim(i), qc_i.logF(i), ...
            qc_i.bias_index(i), adv_str);
    end
    wlog(' %s\n', repmat('-', 1, 116));

    %% 9. Hard-gated subject list
    n_hg = sum(qc_i.hard_gate_flag);
    if n_hg > 0
        wlog('\n');
        wlog(' TIER 0 — FAIL (hard-gated; excluded from all analyses)\n');
        wlog(' %s\n', sep_minor);
        wlog(' %-28s %8s  Exclusion reason\n', 'Subject', 'cosine');
        for i = 1:N_subs_i
            if ~qc_i.hard_gate_flag(i), continue; end
            wlog(' %-28s %8.3f  %s\n', sub_ids{i}, ...
                qc_i.cosine_sim(i), plain_reason(qc_i.exclusion_reason{i}));
        end
    end

    %% 10. Feature-set CSV export
    wlog('\n');
    wlog(' FEATURE EXPORT\n');
    wlog(' %s\n', sep_minor);
    local_export_feature_sets(results, roi_subsets, i_rs, ...
        rs_label, rs_field, report_dir, feat_ids{i_rs}, @wlog);

    wlog('\n');

end % i_rs

%% --- Appendix: methodology -----------------------------------------

wlog('APPENDIX — HOW THIS WAS DETERMINED\n');
wlog('%s\n', sep_minor);
wlog('\n');
wlog(' DECISION FLOW\n');
wlog(' THE NULL — read this first; the four stages below all depend on it.\n');
wlog(' Split-half ICC does NOT have a floor of zero. Pairing one subject''s\n');
wlog(' FIRST half with a DIFFERENT subject''s SECOND half shares the\n');
wlog(' parcellation geometry, the prior, and the per-connection shrinkage\n');
wlog(' pattern — everything except that subject''s own signal — and still\n');
wlog(' scores well above zero. Much of a raw split-half ICC can be\n');
wlog(' reproduced by pairing two different people.\n');
wlog(' Each subject is therefore scored against ITS OWN null, built from\n');
wlog(' 2(N-1) such pairings in both directions, and the tier is where its real\n');
wlog(' agreement falls in that distribution.\n');
wlog('\n');
wlog(' Stage 1 — Hard gates: is there a usable estimate at all?\n');
wlog(' Gate 1a: cosine_sim_mean < 0     → model inversion failed   → Tier 0\n');
wlog(' Gate 1b: NEITHER partition has a reliability estimate       → Tier 0\n');
wlog(' Tier 0 subjects are dropped from EVERY inclusion vector, include_all\n');
wlog(' among them. Scoring at chance is NOT a hard gate. One partition being\n');
wlog(' unavailable is not either — the other is still tiered.\n');
wlog('\n');
wlog(' Stage 2 — Tier, assigned SEPARATELY per partition\n');
wlog(' pct = fraction of that subject''s own null pairings its real split-half\n');
wlog('       agreement exceeds.\n');
wlog(' pct <= 50%%  → Tier 1 (unreliable in that partition; include_all only)\n');
wlog(' pct <  95%%  → Tier 2 (marginal — above chance, not significantly)\n');
wlog(' pct >= 95%%  → Tier 3 (pass — above chance at p < 0.05)\n');
wlog('\n');
wlog(' Between-ROI and self-connections get INDEPENDENT tiers. The previous\n');
wlog(' rule used min(ICC_diag, ICC_offdiag), which compares two ICCs whose\n');
wlog(' floors differ — the smaller number does not identify the worse\n');
wlog(' partition. The two also correlate only weakly across subjects, so\n');
wlog(' pooling discarded a nearly independent measurement. A subject\n');
wlog(' unreliable between-ROI is not thereby unreliable on self-connections.\n');
wlog('\n');
wlog(' Absolute thresholds are gone FOR SUBJECT TIERS. They were Cicchetti\n');
wlog(' test-retest benchmarks, which assume a floor of zero; against the null\n');
wlog(' a fixed pass cut such as 0.60 can land at very different percentiles\n');
wlog(' in different ROI sets. Per-CONNECTION tiers (ICC_c) do keep absolute\n');
wlog(' cuts — for a different and measured reason, given at the end of this\n');
wlog(' appendix.\n');
wlog('\n');
wlog(' Stage 3 — Advisory flags (never change the tier)\n');
wlog(' Adv A: logF more than 2 SD below the reference-set mean\n');
wlog(' Adv B: robust z of chance-corrected between-ROI reliability < -%.1f,\n', outlier_z);
wlog('        low tail. Advisory only — the percentile assigns the tier.\n');
wlog(' Adv C: bias index (ICC_off - Pearson_r) < %.2f\n', bias_thr);
wlog(' Adv D: EC matrix Mahalanobis outlier (PCA-reduced)\n');
wlog(' Adv E: cross-ROI-set tier discordance — fires when a subject''s tier\n');
wlog('        spans two levels across ROI sets in EITHER partition. Checked\n');
wlog('        per partition, so a subject concordant between-ROI and\n');
wlog('        discordant on self-connections is still flagged. Set by the\n');
wlog('        pipeline after every ROI set is processed. See CROSS-ROI-SET\n');
wlog('        AGREEMENT above for which subjects and how they differ.\n');
wlog(' review_recommended = true when >= 2 advisories fire\n');
wlog('\n');
wlog(' GROUP REFERENCE SET\n');
wlog(' Every group-relative statistic a subject is judged against — the Adv A\n');
wlog(' logF mean/SD, the Adv B robust-z centre and scale, and the Adv D PCA\n');
wlog(' basis — is computed from non-hard-gated subjects that are ALSO above\n');
wlog(' chance in BOTH partitions. Tier 1 subjects are scored against that\n');
wlog(' reference but do not define it, so known-bad estimates cannot widen\n');
wlog(' the distribution and mask genuine outliers.\n');
wlog('\n');
wlog(' Stage 4 — Posterior informativeness (dataset context, not per-subject)\n');
wlog(' R (posterior/prior variance ratio) and the prior-referenced posterior\n');
wlog(' SNR, |posterior mean - prior mean| / posterior SD,\n');
wlog(' are group-level scalars. Values near 1 for R indicate the prior\n');
wlog(' dominates; high posterior SNR indicates data-informed connections.\n');
wlog(' NOT mu/sigma: that measures distance from zero, which coincides with\n');
wlog(' distance from the prior only for between-ROI connections (prior 0) and\n');
wlog(' is meaningless for self-connections (prior -0.5).\n');
wlog('\n');
wlog(' INCLUSION VECTORS\n');
wlog(' include_all         — Tier 1 + 2 + 3. Every subject with a valid model\n');
wlog('                       inversion. Use as the denominator for "how many\n');
wlog('                       subjects produced an estimate", NOT for analysis.\n');
wlog(' include_group_offdiag / _diag       — Tier 2 + 3, per partition\n');
wlog(' include_individual_offdiag / _diag  — Tier 3 only, per partition\n');
wlog(' The group/individual vectors come in PAIRS because the partitions are\n');
wlog(' tiered separately. Use the one matching the features you are analysing;\n');
wlog(' an analysis mixing both partitions needs the stricter of the two.\n');
wlog('\n');
wlog(' ICC VARIANTS (all Spearman-Brown corrected ICC(3,1), Fisher-z averaged)\n');
wlog(' Between-ROI and self-connections are reported separately, never pooled.\n');
wlog(' ICC_s_offdiag / _diag — all connections in that partition\n');
wlog(' ICC_s_offdiag_masked — best-determined between-ROI connections\n');
wlog(' ICC_s_diag_masked    — identical to ICC_s_diag; the diagonal is never masked\n');
wlog(' null_*_mean          — mismatched-pair null for that partition (the floor)\n');
wlog(' null_*_pctile        — where the real value sits in that null — TIER CRITERION\n');
wlog(' cc_*                 — (ICC - null)/(1 - null); 0 = chance, 1 = perfect.\n');
wlog('                        The only figure comparable across partitions and\n');
wlog('                        across ROI sets.\n');
wlog(' Pearson_r_masked — Pearson r of off-diagonal split halves, best-determined\n');
wlog(' Bias_index — ICC_offdiag_masked minus Pearson_r_masked\n');
wlog('     Negative values indicate a systematic half-session\n');
wlog('     scaling difference independent of ordinal agreement.\n');
wlog('\n');
wlog(' BEST-DETERMINED CONNECTION MASK\n');
wlog(' Criterion: the mean-shift component of KL(posterior||prior), which within\n');
wlog(' a partition ranks identically to |posterior mean - prior mean|.\n');
wlog(' A connection scores high when the data moved its estimate far from where\n');
wlog(' the prior put it.\n');
if strcmpi(kmeth, 'top_k')
    wlog(' Method: top-k connections, from the full run.\n');
else
    wlog(' Method: top quantile (p=%.2f), i.e. the top %.0f%%, full run.\n', k_p, 100*(1-k_p));
end
% Leave-one-out for BOTH methods (bcx_rdcm_qc_group builds every mask from
% the other subjects), so this paragraph is outside the method branch.
wlog('\n');
wlog(' BUILT FROM THE OTHER SUBJECTS, NEVER THE SUBJECT BEING SCORED.\n');
wlog(' The ranking statistic is averaged over every OTHER subject, leaving\n');
wlog(' out the one whose halves the mask is about to score. A mask built\n');
wlog(' from a subject''s own full-session estimate would select connections\n');
wlog(' partly BECAUSE that subject''s two halves agreed there, and then ask\n');
wlog(' whether they agree — inflating the answer, by a margin large enough\n');
wlog(' to matter.\n');
wlog(' There is no third piece of a subject''s data to select on — the halves\n');
wlog(' exhaust the session — so a subject-adaptive mask CANNOT be scored\n');
wlog(' against split halves without circularity. That is a property of the\n');
wlog(' design, not a defect. A group mask also gives every subject the same\n');
wlog(' yardstick, and matches how ICC_c has always been masked.\n');
wlog(' The DIAGONAL IS NEVER MASKED — masking it destroys self-connection\n');
wlog(' reliability rather than improving it (restriction of range on a\n');
wlog(' partition of only N items). Size below applies to the off-diagonal.\n');
wlog(' Spearman-Brown: ICC_SB = 2*ICC_raw / (1 + ICC_raw).\n');
wlog('\n');
wlog(' SIZE IS A CONVENTION, not an estimate. This mask selects the\n');
wlog(' MOST-MOVED connections, not the significantly-moved ones — in a\n');
wlog(' prior-dominated fit no connection clears an absolute significance\n');
wlog(' bar, so "best-determined" is a ranking, never a test.\n');
wlog('\n');
wlog(' Earlier versions ranked by the FULL KL(posterior||prior). In a heavily\n');
wlog(' underdetermined fit the KL is dominated by posterior variance\n');
wlog(' shrinkage rather than by how far the mean moved, and variance\n');
wlog(' shrinkage reflects source-region signal and collinearity rather than\n');
wlog(' connection strength or stability. Using the mean-shift term alone\n');
wlog(' isolates the part that answers "did the data move this connection".\n');
wlog('\n');
wlog(' NOTE ON SPLIT-HALF vs TEST-RETEST ICC\n');
wlog(' These are within-session estimates and run higher than test-retest\n');
wlog(' ICC (0.24–0.45 in Frässle & Stephan 2022). Part of that gap is the\n');
wlog(' null documented above: two halves of one session share acquisition,\n');
wlog(' physiology and head position, and the shrinkage geometry on top. The\n');
wlog(' chance-corrected figure removes the shared-geometry part but not the\n');
wlog(' shared-session part, so it is still not a test-retest number. The two\n');
wlog(' quantities are NOT directly comparable in either direction.\n');
wlog('\n');
wlog(' PER-CONNECTION ICC (ICC_c) — diagnostic only\n');
wlog(' Computed per off-diagonal connection across include_group_offdiag subjects.\n');
wlog(' Spearman-Brown corrected, Fisher-z averaged for summary stats.\n');
wlog(' Ranked/masked by the group-mean KL mean-shift term.\n');
wlog(' CAVEAT: selecting connections with large between-subject |EC| and then\n');
wlog(' reporting their ICC is partly circular — between-subject variance is\n');
wlog(' the ICC numerator. Read the UNMASKED mean ICC_c as the unbiased\n');
wlog(' estimate; the masked value is a selected comparison, not a better one.\n');
wlog('\n');
wlog(' WHY ICC_c KEEPS ABSOLUTE THRESHOLDS WHERE SUBJECT TIERS DO NOT.\n');
wlog(' The two ICCs have different items. ICC_s compares CONNECTIONS within\n');
wlog(' one subject, and every connection shares the parcellation geometry and\n');
wlog(' the prior — which is what gives it a floor well above zero. ICC_c\n');
wlog(' compares SUBJECTS at one connection; the group mean of a connection is\n');
wlog(' a constant across subjects and contributes nothing to between-subject\n');
wlog(' variance, so no such floor arises.\n');
wlog(' That is confirmed by permutation, not assumed: shuffling the subject\n');
wlog(' labels on the second half gives a null centred near ZERO, against a\n');
wlog(' floor well above zero for ICC_s. Both are printed per ROI set above.\n');
wlog('\n');
wlog(' What the permutation ALSO shows is that the null is WIDE, and its\n');
wlog(' width depends on the number of subjects: a single ICC_c is a\n');
wlog(' correlation over N subjects, so its sampling SD falls as N rises.\n');
wlog(' The 0.40 and 0.60 cuts are therefore NOT a fixed significance level.\n');
wlog(' They land at different p-values in different cohorts, and the\n');
wlog(' per-ROI-set blocks above print where they land in THIS one, together\n');
wlog(' with the number of connections expected above each cut by chance.\n');
wlog(' Read the tier counts against those figures, and do not carry a\n');
wlog(' percentage from one dataset to another — at small N the cuts are\n');
wlog(' permissive and at large N they are strict, for the same data quality.\n');
wlog(' The bands are kept because they are interpretable and stable across\n');
wlog(' runs, NOT because of any test-retest benchmark and NOT because they\n');
wlog(' correspond to a fixed p. ICC_c gates nothing in this pipeline;\n');
wlog(' anything that SELECTS on it should use the null percentile printed\n');
wlog(' above rather than the raw cut.\n');
wlog(' Tier thresholds:\n');
wlog('   Fail:     ICC_c < %.2f\n', icc_c_fail);
wlog('   Marginal: %.2f <= ICC_c < %.2f\n', icc_c_fail, icc_c_pass);
wlog('   Pass:     ICC_c >= %.2f\n', icc_c_pass);
wlog(' ICC_c does not affect subject inclusion.\n');
wlog('%s\n\n', sep_major);

wlog('%s\n', sep_major);
wlog('END OF REPORT\n');
wlog('%s\n', sep_major);

fclose(fid);
bcx_log(params, 1, 'QC report written to: %s\n', report_path);

end % main function

%% ====================================================================
%  local_print_acq_context
%% ====================================================================

function local_print_acq_context(wlog, params, N_ROIs, N_subs, sep_minor, fc_cells)

TR  = params.rdcm.dt;
N_t = NaN;
N_t_max = NaN; N_t_med = NaN;
if isfield(params, 'data_meta') && isfield(params.data_meta, 'N_timepoints')
    N_t = params.data_meta.N_timepoints;
end
% Runs of unequal length: the shortest run sets the length and the ratio
% below (bcx_setup stores min / median / max; older params have only the
% first subject's length).
if isfield(params, 'data_meta') && isfield(params.data_meta, 'N_timepoints_min')
    N_t     = params.data_meta.N_timepoints_min;
    N_t_med = params.data_meta.N_timepoints_median;
    N_t_max = params.data_meta.N_timepoints_max;
end

wlog('\n Acquisition context:\n');
wlog('   TR               : %.2f s\n', TR);
if ~isnan(N_t) && ~isnan(N_t_max) && N_t_max > N_t
    wlog('   N_timepoints     : min %d  (%.1f min), median %g, max %d\n', ...
        N_t, N_t * TR / 60, N_t_med, N_t_max);
elseif ~isnan(N_t)
    wlog('   N_timepoints     : %d  (%.1f min)\n', N_t, N_t * TR / 60);
else
    wlog('   N_timepoints     : unknown\n');
end
wlog('   N_ROIs           : %d\n', N_ROIs);
wlog('   N_subjects       : %d\n', N_subs);

N_offdiag = N_ROIs * (N_ROIs - 1);
wlog('   Off-diag connections : %d\n', N_offdiag);
wlog('   Self-connections     : %d\n', N_ROIs);

% HOW DETERMINED IS THE FIT? This used to print (N_t/2)/N_offdiag, which
% treats the whole A matrix as ONE regression of N_ROIs^2 parameters. It is
% not. tapas_rdcm_ridge fits N_ROIs INDEPENDENT regressions of ~N_ROIs
% parameters each, so the meaningful ratio is per region — about 100x larger
% than the figure that used to appear here.
%
% But "overdetermined" is not "well-determined". The per-region ratio clears
% the counting argument and the fit can still be badly conditioned, which is
% what actually drives prior dominance. Effective rank is the honest measure:
% how many independent dimensions the ROI timeseries actually contain,
% measured from the FC matrix as exp(entropy of its normalised eigenvalues).
ratio_pr = NaN;
if ~isnan(N_t) && N_ROIs > 0
    ratio_pr = (N_t / 2) / N_ROIs;
    if ~isnan(N_t_max) && N_t_max > N_t
        wlog('   Obs-to-param, per-region regression (per split-half, shortest run) : %.2f\n', ratio_pr);
    else
        wlog('   Obs-to-param, per-region regression (per split-half) : %.2f\n', ratio_pr);
    end
end

% EVERY VERDICT BELOW BRANCHES ON MEASURED QUANTITIES. Nothing here is
% specific to any one dataset: a well-conditioned ROI set reaches the
% data-determined branch and is told so.
eff_rank = local_effective_rank(fc_cells);
if isfinite(eff_rank)
    % Each region's regression has N_ROIs predictors, but they span only
    % eff_rank dimensions. The remaining N_ROIs - eff_rank directions lie in
    % the design's null space and are fixed by the prior, not the data.
    prior_frac = max(0, 1 - eff_rank / N_ROIs);
    wlog('   Effective rank of the ROI correlation matrix : %.1f of %d\n', ...
        eff_rank, N_ROIs);
    wlog('   Predictor directions fixed by the prior, per region : %.0f%%\n', ...
        100 * prior_frac);
    wlog('   NOTE: %d parcels span ~%.0f independent dimensions, so each\n', ...
        N_ROIs, eff_rank);
    wlog('         region''s regression of %d predictors is rank-deficient by\n', N_ROIs);
    wlog('         about %.0f directions.\n', N_ROIs - eff_rank);

    % Bands are conventions on a measured quantity, stated as such.
    if prior_frac >= 0.60
        wlog('         PRIOR-DOMINATED (>= 60%% prior-fixed). Expect R near 1,\n');
        wlog('         low cosine similarity and low posterior SNR — properties\n');
        wlog('         of this regime, not failures. Absolute EC magnitudes are\n');
        wlog('         not interpretable; between-subject comparison on\n');
        wlog('         reliable connections is.\n');
    elseif prior_frac >= 0.25
        wlog('         MIXED (25-60%% prior-fixed). Some connections are\n');
        wlog('         data-determined and some are not; read R and posterior\n');
        wlog('         SNR per partition below before trusting magnitudes.\n');
    else
        wlog('         DATA-DETERMINED (< 25%% prior-fixed). The design is well\n');
        wlog('         conditioned; R well below 1 and higher cosine similarity\n');
        wlog('         are expected, and EC magnitudes carry information.\n');
    end

    if isfinite(ratio_pr) && ratio_pr < 1
        wlog('         Note also that the per-region ratio is below 1: the fit is\n');
        wlog('         underdetermined by parameter count alone, before any\n');
        wlog('         conditioning argument.\n');
    end
    wlog('         BOLD autocorrelation makes the effective sample count lower\n');
    wlog('         than N_timepoints, so the ratio above is an upper bound.\n');
elseif isfinite(ratio_pr)
    % No FC available: fall back to the counting argument alone, and say so.
    wlog('   NOTE: effective rank unavailable (no FC for this ROI set), so only\n');
    wlog('         the parameter-count argument can be made. Counting alone does\n');
    wlog('         not establish that a fit is well conditioned.\n');
end
wlog(' %s\n', sep_minor);
end

%% ====================================================================
%  local_glance_sub_ids
%% ====================================================================

function ids = local_glance_sub_ids(qc_any, N)
% Subject IDs for a cross-ROI-set table. Falls back to positional labels so
% the section still renders when the qc struct carries no names.
if isfield(qc_any, 'subject_ids') && numel(qc_any.subject_ids) == N
    ids = qc_any.subject_ids;
else
    ids = arrayfun(@(k) sprintf('sub_%03d', k), 1:N, 'UniformOutput', false);
end
end

%% ====================================================================
%  local_support_word
%% ====================================================================

function w = local_support_word(frac)
% Plain-language verdict from the fraction of subjects usable. The bands are
% conventions, but they are applied to a measured fraction, so any dataset
% gets the verdict its own numbers earn.
if ~isfinite(frac),   w = 'unknown';
elseif frac >= 0.80,  w = 'well supported';
elseif frac >= 0.60,  w = 'supported';
elseif frac >= 0.40,  w = 'limited, interpret with caution';
elseif frac > 0,      w = 'too few subjects; not recommended';
else,                 w = 'not possible';
end
end

%% ====================================================================
%  local_cohort_cc_verdict
%% ====================================================================

function w = local_cohort_cc_verdict(cc)
% Dataset-level verdict on whether individual-level (single-subject) analysis is
% viable, from the cohort's mean chance-corrected reliability. cc is kappa-like:
% 0 = chance, 1 = perfect, and unlike the null percentile it does not saturate,
% so it still separates a strong cohort from a weak one after every subject is
% significantly above chance.
%
% The bands are a CONVENTION, stated as such — the 0.40 boundary is the kappa
% "moderate agreement" mark (Landis & Koch), applied here to a cohort mean.
% They are NOT tuned to any dataset: a different cohort gets whatever verdict
% its own mean cc earns. The bands were fixed on the kappa convention, not
% chosen to separate any particular cohorts. Individual-level inference
% needs a subject's own estimate to reproduce, so the bar is deliberately at
% moderate-or-better.
if ~isfinite(cc),   w = 'unknown';
elseif cc >= 0.60,  w = 'well supported';
elseif cc >= 0.40,  w = 'supported';
elseif cc >= 0.20,  w = 'not recommended (weak reliability)';
else,               w = 'not recommended';
end
end

%% ====================================================================
%  local_effective_rank
%% ====================================================================

function er = local_effective_rank(fc_cells)
%{
Mean effective rank of the ROI correlation matrix across subjects.

  effective rank = exp( -sum p_i log p_i ),  p = eigenvalues / sum(eigenvalues)

The number of dimensions the data actually spans, as opposed to the number of
parcels. A set of N parcels carrying one shared signal has effective rank ~1;
N independent signals give ~N. Computed from FC because FC IS the ROI
correlation matrix — no extra estimation.

Returns NaN when FC is unavailable (results.fc absent, e.g. a run predating
Section 6b), in which case the caller prints nothing.
%}
er = NaN;
if isempty(fc_cells), return; end
vals = [];
for k = 1:numel(fc_cells)
    f = fc_cells{k};
    if isempty(f) || ~isstruct(f) || ~isfield(f, 'FC'), continue; end
    F = f.FC;
    if ~all(isfinite(F(:))), continue; end
    lam = eig((F + F')/2);
    lam = lam(lam > 0);
    if isempty(lam), continue; end
    pk = lam / sum(lam);
    vals(end+1) = exp(-sum(pk .* log(pk))); %#ok<AGROW>
end
if ~isempty(vals), er = mean(vals); end
end

%% ====================================================================
%  local_export_feature_sets
%% ====================================================================

function local_export_feature_sets(results, roi_subsets, i_rs, ...
    rs_label, rs_field, export_dir, ids_bundle, wlog_fn)
%{
Writes feature-set CSVs per partition (include_group_* / include_individual_*).
  features_<set>_offdiag_<group|individual>.csv — all off-diagonal EC
  features_<set>_self_<group|individual>.csv    — diagonal (self-connections)
subject_id is the bundle's (ids_bundle, from bcx_subject_id, ses_in_id
included), so a feature row joins onto ec_ / fc_ / qc_metrics_ by subject_id.
The caller resolves ids_bundle before it writes anything, so two rows with one
id are refused there (bcx_subject_id:duplicateId), as the exporters refuse them.
%}

qc_i     = results.qc{i_rs};
rs       = roi_subsets(i_rs);
roi_names = rs.roi_names;
N_ROIs   = numel(roi_names);


% Each partition is exported over ITS OWN inclusion vector. The off-diagonal
% and self features are now separate analyses with separate tiers, so a
% subject unreliable between-ROI still belongs in the self-connection file and
% vice versa. Exporting both over one vector would silently apply one
% partition's verdict to the other's features.
export_jobs = { ...
    'offdiag', 'group',      'include_group_offdiag'; ...
    'offdiag', 'individual', 'include_individual_offdiag'; ...
    'self',    'group',      'include_group_diag'; ...
    'self',    'individual', 'include_individual_diag'};

for s = 1:size(export_jobs, 1)
    partition = export_jobs{s,1};
    set_name  = export_jobs{s,2};
    inc_vec   = qc_i.(export_jobs{s,3});
    idx       = find(inc_vec);
    N_exp     = numel(idx);

    if N_exp == 0
        wlog_fn('   [export] No %s %s subjects for %s — skipping.\n', ...
            partition, set_name, rs_label);
        continue;
    end

    % Subject IDs for exported rows: the bundle's subject_id of each row
    exp_sub_ids = ids_bundle(idx);

    if strcmp(partition, 'offdiag')
        off_labels = {};
        off_idx    = [];
        for src = 1:N_ROIs
            for tgt = 1:N_ROIs
                if src == tgt, continue; end
                off_labels{end+1} = sprintf('%s->%s', roi_names{src}, roi_names{tgt}); %#ok
                off_idx(end+1)    = (src-1)*N_ROIs + tgt; %#ok
            end
        end
        feat_mat = nan(N_exp, numel(off_labels));
        for k = 1:N_exp
            A = local_get_A(results.grid{i_rs, idx(k)});
            if ~isempty(A) && size(A,1) == N_ROIs
                A_vec = A(:);
                feat_mat(k,:) = A_vec(off_idx)';
            end
        end
        feat_labels = off_labels(:);
        desc = 'Off-diagonal';
    else
        feat_mat = nan(N_exp, N_ROIs);
        for k = 1:N_exp
            A = local_get_A(results.grid{i_rs, idx(k)});
            if ~isempty(A) && size(A,1) == N_ROIs
                feat_mat(k,:) = diag(A)';
            end
        end
        feat_labels = roi_names(:);
        desc = 'Self-connections';
    end

    csv_path = fullfile(export_dir, ...
        sprintf('features_%s_%s_%s.csv', rs_field, partition, set_name));
    local_write_csv(csv_path, exp_sub_ids, feat_labels, feat_mat);
    wlog_fn('   [export] %s (%s, %s): N=%d → %s\n', ...
        desc, rs_label, set_name, N_exp, csv_path);
end
end

%% ====================================================================
%  Helpers
%% ====================================================================

function local_write_csv(csv_path, sub_ids, labels, mat)
fid = fopen(csv_path, 'w');
if fid == -1, error('bcx_report_qc: cannot write %s', csv_path); end
fprintf(fid, 'subject_id');
for c = 1:numel(labels)
    fprintf(fid, ',%s', labels{c});
end
fprintf(fid, '\n');
for k = 1:size(mat, 1)
    fprintf(fid, '%s', sub_ids{k});
    fprintf(fid, ',%.6f', mat(k,:));
    fprintf(fid, '\n');
end
fclose(fid);
end

function A = local_get_A(ec_out)
A = [];
if isempty(ec_out) || ~isstruct(ec_out), return; end
if isfield(ec_out, 'A') && ~isempty(ec_out.A)
    A = ec_out.A;
elseif isfield(ec_out, 'Ep') && isstruct(ec_out.Ep) && isfield(ec_out.Ep, 'A')
    A = ec_out.Ep.A;
end
end

function v = local_mask_param(qc_any, params, field, default)
% A mask setting as the QC ran it: qc.params_used.<field>, else
% params.qc.<field>, else bcx_rdcm_qc_group's own default.
if isfield(qc_any, 'params_used') && isfield(qc_any.params_used, field) ...
        && ~isempty(qc_any.params_used.(field))
    v = qc_any.params_used.(field);
else
    v = get_param_safe(params, 'qc', field, default);
end
end

function n = local_n_no_icc(qc_i)
% [between self] counts of subjects with tier 0 in that partition but not
% hard-gated: no ICC there (R30), labelled NO ICC, never FAIL.
hg = qc_i.hard_gate_flag(:);
n  = [sum(qc_i.tier_offdiag(:) == 0 & ~hg), sum(qc_i.tier_diag(:) == 0 & ~hg)];
end

function s = local_res_str(na)
% One pairing of the mismatched-pair null, 1/(2(na-1)), as a percent.
if na >= 3
    s = sprintf('~%.1f%%, %d scorable subjects', 100/(2*(na-1)), na);
else
    s = 'no null: fewer than 3 scorable subjects';
end
end

function v = get_param_safe(params, section, field, default)
if isfield(params, section) && isfield(params.(section), field) ...
        && ~isempty(params.(section).(field))
    v = params.(section).(field);
else
    v = default;
end
end

function s = local_pct_str(v)
% Percentage as a string, or 'n/a' when the underlying count was zero.
if isnan(v), s = 'n/a'; else, s = sprintf('%.1f%%', v); end
end

function p = pct(vec)
n = numel(vec);
if n == 0, p = 0; else, p = 100 * sum(vec) / n; end
end

function s = yn_str(x)
if x, s = 'YES'; else, s = 'NO'; end
end

function s = plain_reason(reason_in)
if contains(reason_in, 'marginal tier_icc')
    s = 'split-half reliability < threshold for "best"';
elseif contains(reason_in, 'logF low')
    s = 'model fit low outlier';
elseif contains(reason_in, 'EC outlier')
    s = 'EC matrix outlier';
else
    s = reason_in;
end
end