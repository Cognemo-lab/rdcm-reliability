function bcx_plot_qc_distributions(results, params, roi_subsets)
%% Preamble
%{
Generates one multi-panel QC distribution figure per ROI set and saves
each as a PNG to params.dirs.output/export/qc_figures/, named
qc_dist_<rs_label>_<run_id>.png with <rs_label> = matlab.lang.makeValidName
of the ROI-set label, as the bundle names its files.

Figure layout (6 panels, 2x3):
1 Histogram: null percentile [tier criterion — chance + p<0.05 lines]
2 Histogram: ICC_offdiag_masked, with the mismatched-pair null overlaid
3 Scatter: ICC_diag_masked vs ICC_offdiag_masked, coloured by tier [self-connection reliability vs between-ROI reliability, unity line] + tier legend
4 Histogram: logF [Advisory A — 2 SD line]
5 Histogram: bias_index [Advisory C — threshold line]
6 Bar chart: advisory flag counts (A-E), non-hard-gated subjects

Panel 1 draws the tier cuts themselves (chance = 50th percentile, p<0.05 =
95th). Panel 2 draws no threshold: it overlays the mean mismatched-pair null
of the non-hard-gated subjects with a between-ROI estimate, the floor the ICC
has to clear. Panel 4 draws
the Advisory A line, mean - 2 SD of logF over the subjects Advisory A uses:
qc.ref_set with a between-ROI cc (ref_valid in bcx_rdcm_qc_group); panel 5
draws the absolute bias_threshold. qc.ref_set is read off the qc struct, not
rebuilt: the subjects that are not hard-gated and not below chance (Tier 1)
in either partition, the reference set bcx_rdcm_qc_group defines.

Tier colours: Pass=green, Marginal=orange, Unreliable=red, Fail=grey.

Cosine-based and unmasked-ICC panels were dropped: cosine_sim is expected
to be uniformly near-floor for these heavily underdetermined models (see
group report acquisition-context note), and unmasked ICC histograms are
superseded by the best-determined variants that actually drive tier assignment.

Outlier subjects (per qc.outlier_flag) are labelled by subject ID.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
results     := struct from bcx_pipeline
  .qc       {N_roisets x 1} cell of qc structs from bcx_rdcm_qc_group
  .grid     {N_roisets x N_subs} cell — used only for subject ID fallback
params      := pipeline params struct
roi_subsets := struct array from bcx_define_roisets

Callable on its own after a run with skip_plots = true:
  S = load('<run folder>/results_<run_id>.mat');
  r = load('<run folder>/roi_subsets.mat');
  bcx_plot_qc_distributions(S.results, S.results.params, r.roi_subsets);
%}

bcx_path_guard(params);   % FieldTrip compat folders break legend (flip)

out_dir = fullfile(params.dirs.output, 'export', 'qc_figures');
if ~isfolder(out_dir), mkdir(out_dir); end

if isfield(params, 'log') && isfield(params.log, 'run_id')
    run_id = params.log.run_id;
else
    run_id = 'unknown';
end

% Read decision thresholds (must match bcx_rdcm_qc_group defaults)
bias_thr   = qp(params, 'bias_threshold', -0.10);

% Tier palette  [Pass=green, Marginal=amber, Unreliable=red, Fail=dark grey]
T_COL = [0.18 0.63 0.18;   % Tier 3 — Pass
         0.93 0.55 0.00;   % Tier 2 — Marginal
         0.80 0.12 0.12;   % Tier 1 — Unreliable
         0.35 0.35 0.35];  % Tier 0 — Fail (hard-gated)

N_roisets = numel(roi_subsets);

for i_rs = 1:N_roisets

    rs_label = roi_subsets(i_rs).label;
    N_ROIs   = numel(roi_subsets(i_rs).roi_names);
    qc_i     = results.qc{i_rs};
    N_subs   = qc_i.N_subs;

    % Subject IDs
    % Subject IDs — fall back to EC storage .subj if qc struct lacks IDs
    if isfield(qc_i, 'subject_ids') && numel(qc_i.subject_ids) == N_subs
        sub_ids = qc_i.subject_ids(:)';
    elseif isfield(results, 'grid') && size(results.grid, 1) >= i_rs
        ec_row = results.grid(i_rs, :);
        sub_ids = cell(1, N_subs);
        for k = 1:N_subs
            if ~isempty(ec_row{k}) && isstruct(ec_row{k}) && isfield(ec_row{k},'subj') && ~isempty(ec_row{k}.subj)
                sub_ids{k} = ec_row{k}.subj;
            else
                sub_ids{k} = sprintf('sub_%03d', k);
            end
        end
        else
            sub_ids = arrayfun(@(k) sprintf('sub_%03d',k), 1:N_subs, ...
                'UniformOutput', false);
    end

    % Core vectors — all [1 x N_subs]
    % The tier statistic is the null PERCENTILE, not a raw ICC: split-half ICC
    % has a floor of ~0.4-0.7 that varies by partition and ROI set, so an
    % absolute axis is not comparable between panels or between runs.
    pct_off_v  = qc_i.null_offdiag_pctile(:)';
    cc_off_v   = qc_i.cc_offdiag(:)';
    null_off_v = qc_i.null_offdiag_mean(:)';

    icc_off_m  = qc_i.icc_s_offdiag_masked(:)';
    icc_dg_m   = qc_i.icc_s_diag_masked(:)';
    logF_v     = qc_i.logF(:)';
    bias_v     = qc_i.bias_index(:)';
    tiers      = qc_i.tier_offdiag(:)';   % between-ROI partition
    hg         = qc_i.hard_gate_flag(:)';
    outlier    = qc_i.outlier_flag(:)';

    % Per-subject tier colour matrix [N_subs x 3]
    tc = zeros(N_subs, 3);
    tc(tiers == 3, :) = repmat(T_COL(1,:), sum(tiers==3), 1);
    tc(tiers == 2, :) = repmat(T_COL(2,:), sum(tiers==2), 1);
    tc(tiers == 1, :) = repmat(T_COL(3,:), sum(tiers==1), 1);
    tc(tiers == 0, :) = repmat(T_COL(4,:), sum(tiers==0), 1);

    % Validity mask — outlier and hard-gate flags come directly from qc struct
    valid = ~hg & ~isnan(cc_off_v);
    outlier = outlier & valid;

    % Group reference set — read the authoritative vector off the qc struct
    % rather than reconstructing it. Any local re-derivation can drift out of
    % sync with bcx_rdcm_qc_group, and the threshold lines drawn below would then
    % not be the thresholds that actually fired.
    ref = qc_i.ref_set(:)';

    % No Advisory B band is drawn. Panel 1 now plots the tier criterion
    % itself (the null percentile), so the chance and p<0.05 lines ARE the
    % decision boundaries; a robust-z cut on a different axis would only
    % invite reading it as a third threshold. Adv B is in the text report.

    %% --- Build figure -----------------------------------------------
    fig = figure('Visible','off','Position',[0 0 1500 750]);
    sgtitle(sprintf('QC Distributions — %s  (%d ROIs, N=%d, run %s)', ...
        strrep(rs_label,'_',' '), N_ROIs, N_subs, run_id), ...
        'FontSize', 13, 'FontWeight', 'bold');

    %% Panel 1 — null percentile [TIER CRITERION, between-ROI]
    ax_1 = subplot(2,3,1);
    hist_panel(ax_1, 100*pct_off_v, ...
        'Split-half agreement, percentile of own mismatched-pair null', 'Count');
    hold(ax_1,'on');
    xline(ax_1, 50, 'm-',  'LineWidth', 1.8);
    xline(ax_1, 95, 'g--', 'LineWidth', 1.5);
    yl = ylim(ax_1);
    text(ax_1, 50, yl(2)*0.96, 'chance', ...
        'FontSize',7,'Color',[0.75 0 0.75],'HorizontalAlignment','center');
    text(ax_1, 95, yl(2)*0.96, 'p<0.05', ...
        'FontSize',7,'Color',[0 0.55 0],'HorizontalAlignment','center');
    xlim(ax_1, [0 100]);
    n_gated = sum(hg);
    n_unrel = sum(tiers == 1);
    title(ax_1, sprintf('Between-ROI tier (FAIL = %d, UNRELIABLE = %d)', ...
        n_gated, n_unrel));
    hold(ax_1,'off');
    
    %% Panel 2 — ICC_offdiag_masked, with its null overlaid
    ax_2 = subplot(2,3,2);
    hist_panel(ax_2, icc_off_m, 'ICC_offdiag_masked [best-determined between-ROI]', 'Count');
    % The raw ICC cannot be read without its floor. Mean mismatched-pair null
    % is drawn so the gap between the two IS the subject-specific signal.
    hold(ax_2,'on');
    mn_null = mean(null_off_v(valid), 'omitnan');
    if isfinite(mn_null)
        xline(ax_2, mn_null, 'r-', 'LineWidth', 1.8);
        yl2 = ylim(ax_2);
        text(ax_2, mn_null, yl2(2)*0.96, sprintf('null=%.2f', mn_null), ...
            'FontSize',7,'Color',[0.8 0 0],'HorizontalAlignment','center');
    end
    hold(ax_2,'off');
    title(ax_2, 'Between-ROI reliability (best-determined)');
    
    %% Panel 3 — ICC_diag_masked vs ICC_offdiag_masked scatter
    ax_3 = subplot(2,3,3);
    scatter_panel(ax_3, icc_off_m, icc_dg_m, tc, outlier, sub_ids, ...
        'ICC_offdiag_masked', 'ICC_diag_masked', ...
        'Self-connection vs between-ROI reliability');
    hold(ax_3,'on');
    xl_3 = xlim(ax_3); yl_3 = ylim(ax_3);
    lo_3 = min(xl_3(1),yl_3(1)); hi_3 = max(xl_3(2),yl_3(2));
    plot(ax_3, [lo_3 hi_3], [lo_3 hi_3], 'k:', 'LineWidth', 0.8);
    hold(ax_3,'off');
    
    %% Panel 4 — logF histogram [Advisory A]
    ax_4 = subplot(2,3,4);
    hist_panel(ax_4, logF_v, 'logF [Advisory A threshold]', 'Count');
    hold(ax_4,'on');
    % Advisory A's own subjects: the reference set with a between-ROI cc
    % (bcx_rdcm_qc_group's ref_valid), so the line is the threshold that fired.
    ref_a = ref & ~isnan(cc_off_v);
    if any(ref_a)
        logF_mu = mean(logF_v(ref_a),'omitnan');
        logF_sd = std( logF_v(ref_a), 0, 'omitnan');
        adv_a_thr = logF_mu - 2 * logF_sd;
        xline(ax_4, adv_a_thr, 'r--', 'LineWidth', 1.5);
        yl = ylim(ax_4);
        text(ax_4, adv_a_thr, yl(2)*0.88, ...
        sprintf('mu-2SD=%.1f',adv_a_thr), ...
            'FontSize',7,'Color',[0.8 0 0],'HorizontalAlignment','center');
    end
    hold(ax_4,'off');
    
    %% Panel 5 — bias_index histogram [Advisory C]
    ax_5 = subplot(2,3,5);
    hist_panel(ax_5, bias_v, 'Bias index [ICC_off_masked - Pearson_r_masked]', 'Count');
    hold(ax_5,'on');
    xline(ax_5, bias_thr, 'r--', 'LineWidth', 1.5);
    xline(ax_5, 0, 'k:', 'LineWidth', 1.0);
    yl = ylim(ax_5);
    text(ax_5, bias_thr, yl(2)*0.88, ...
    sprintf('AdvC=%.2f',bias_thr), ...
        'FontSize',7,'Color',[0.8 0 0],'HorizontalAlignment','center');
    hold(ax_5,'off');
    
    %% Panel 6 — Advisory flag bar chart (A-E, non-hard-gated subjects)
    ax_6 = subplot(2,3,6);
    adv_fields = {'adv_logF','adv_reliability','adv_bias','adv_ec_outlier','adv_crossnet'};
    adv_names  = {'A logF','B outlier','C bias','D EC out','E cross-set'};
    n_adv      = numel(adv_fields);
    adv_counts = zeros(1, n_adv);
    for a = 1:n_adv
        if isfield(qc_i, adv_fields{a})
            v = qc_i.(adv_fields{a})(:)';
            adv_counts(a) = sum(v & ~hg);
        end
    end
    n_nongated = sum(~hg);

    hold(ax_6,'on');
    bar(ax_6, 1:n_adv, adv_counts, 0.65, ...
        'FaceColor', [0.35 0.60 0.85], 'EdgeColor', 'white');
    % Count label above each bar
    for a = 1:n_adv
        if adv_counts(a) > 0
            text(ax_6, a, adv_counts(a), sprintf('%d', adv_counts(a)), ...
                'HorizontalAlignment','center','VerticalAlignment','bottom', ...
                'FontSize',7);
        end
    end
    if isfield(qc_i, 'review_recommended')
        n_rev = sum(qc_i.review_recommended(:)' & ~hg);
        title(ax_6, sprintf('Advisory flags (N non-gated = %d; review = %d)', ...
            n_nongated, n_rev), 'FontSize', 9);
    else
        title(ax_6, sprintf('Advisory flags (N non-gated = %d)', n_nongated), ...
            'FontSize', 9);
    end
    hold(ax_6,'off');
    set(ax_6, 'XTick', 1:n_adv, 'XTickLabel', adv_names, 'FontSize', 7);
    ax_6.XAxis.TickLabelRotation = 30;
    ylabel(ax_6, 'Subjects flagged');
    if max(adv_counts) > 0
        ylim(ax_6, [0, max(adv_counts) * 1.25]);
    else
        ylim(ax_6, [0, 1]);
    end
    grid(ax_6,'on'); box(ax_6,'off');

    %% Shared tier legend — drawn on Panel 3 (the only tier-coloured panel)
    hold(ax_3,'on');
    lg_h(1) = scatter(ax_3, NaN, NaN, 36, T_COL(1,:), 'filled');
    lg_h(2) = scatter(ax_3, NaN, NaN, 36, T_COL(2,:), 'filled');
    lg_h(3) = scatter(ax_3, NaN, NaN, 36, T_COL(3,:), 'filled');
    lg_h(4) = scatter(ax_3, NaN, NaN, 36, T_COL(4,:), 'filled');
    hold(ax_3,'off');
    legend(ax_3, lg_h, ...
        {'Pass (T3)','Marginal (T2)','Unreliable (T1)','Fail (T0)'}, ...
        'Location','southeast','FontSize',6,'Box','off');

    %% Save
    safe_label = matlab.lang.makeValidName(rs_label);   % the bundle's file label
    fname = fullfile(out_dir, sprintf('qc_dist_%s_%s.png', safe_label, run_id));
    exportgraphics(fig, fname, 'Resolution', 150);
    close(fig);
    bcx_log(params, 2, 'bcx_plot_qc_distributions: saved %s\n', fname);

end % i_rs
end % main function

%% ====================================================================
%  Local helpers
%% ====================================================================

function hist_panel(ax, vals, xlab, ylab)
% Clean histogram with consistent styling.
v = vals(isfinite(vals));
if isempty(v)
    title(ax, xlab, 'Interpreter','none');
    xlabel(ax, xlab, 'Interpreter','none');
    return
end
histogram(ax, v, 'NumBins', min(30, max(8, floor(numel(v)/3))), ...
    'FaceColor', [0.35 0.60 0.85], 'EdgeColor', 'white', 'FaceAlpha', 0.85);
xlabel(ax, xlab, 'Interpreter','none');
ylabel(ax, ylab);
% Subtitle with mean ± SD
hold(ax,'on');
mu = mean(v,'omitnan'); sd = std(v,0,'omitnan');
xline(ax, mu, 'k-', 'LineWidth', 1.2);
yl = ylim(ax);
text(ax, mu, yl(2)*0.70, sprintf('\\mu=%.3f\n\\sigma=%.3f', mu, sd), ...
    'FontSize', 7, 'HorizontalAlignment','center', 'Color','k');
hold(ax,'off');
grid(ax,'on'); box(ax,'off');
end

function scatter_panel(ax, xv, yv, tc, outlier, sub_ids, xlab, ylab, ttl)
% Scatter: normal points small/transparent, outliers larger/outlined.
hold(ax,'on');
non_out = ~outlier & isfinite(xv) & isfinite(yv);
out_ok  =  outlier & isfinite(xv) & isfinite(yv);
scatter(ax, xv(non_out), yv(non_out), 32, tc(non_out,:), ...
    'filled', 'MarkerFaceAlpha', 0.65);
scatter(ax, xv(out_ok), yv(out_ok), 52, tc(out_ok,:), ...
    'filled', 'MarkerEdgeColor','k','LineWidth',1.2);
% Label outliers
if any(out_ok)
    xl = xlim(ax);
    x_off = diff(xl) * 0.012;
    idx_out = find(out_ok);
    for k = 1:numel(idx_out)
        ii = idx_out(k);
        text(ax, xv(ii)+x_off, yv(ii), sub_ids{ii}, ...
            'FontSize',6,'Interpreter','none','Clipping','on');
    end
end
hold(ax,'off');
xlabel(ax, xlab, 'Interpreter','none');
ylabel(ax, ylab, 'Interpreter','none');
title(ax, ttl,   'Interpreter','none');
grid(ax,'on'); box(ax,'off');
end

function v = qp(params, field, default)
% Safe read of params.qc.<field> with fallback.
if isfield(params,'qc') && isfield(params.qc, field) ...
        && ~isempty(params.qc.(field))
    v = params.qc.(field);
else
    v = default;
end
end
