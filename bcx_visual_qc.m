function bcx_visual_qc(results, params, roi_subsets)
%% BCX_VISUAL_QC  Per-subject visual QC PDFs for the rDCM pipeline.
%
%  One PDF per subject; one MAIN page per ROI set, plus an optional REVIEW
%  page for subjects that need a closer look. The main page is ordered from
%  broadest scope (the verdict) to the evidence behind it:
%
%  HEADER — four full-width, left-justified lines:
%    1. run id
%    2. ROI set identity + the cohort's PASS/MARGINAL/UNRELIABLE/FAIL counts
%    3. subject id
%    4. this subject's QC status, PARTITIONED (between-ROI and self tiers, with
%       the reason for UNRELIABLE / FAIL), coloured by the stricter tier. FAIL
%       is the hard gate only; a partition with no ICC in a subject that is
%       not hard-gated (tier 0 there, R30) reads NO ICC, in its own colour
%
%  RELIABILITY ROW — this subject against the cohort, per partition:
%    One panel per partition (between-ROI, self-connections). Each shows the
%    whole cohort's distribution of cc (floor-corrected reliability) as a
%    violin + rug on a light-grey field, with THIS subject marked (coloured by
%    that partition's tier) and its cc, null percentile, and within-cohort rank
%    noted — "how does this subject compare to the group?" on a metric with the
%    floor already removed. The floor (cc = 0, marked) is what pairing two
%    DIFFERENT subjects' halves scores; only BELOW it is shaded (worse than
%    chance). cc does not saturate the way the null percentile does, so the
%    panels stay informative on a high-signal cohort. Two panels because the
%    partitions are tiered independently. The pass/marginal/fail tier is a
%    null-percentile cut that does not map cleanly onto cc (spec H.4c), so the
%    marker is coloured by tier and the null percentile is printed beside cc.
%
%  FIT-METRIC LINE — cosine sim, corr(sym EC, FC), logF. Flagged only when the
%    matching advisory fires (logF -> Adv A, > 2 SD below the reference mean);
%    cosine and corr have no advisory, so they print plain. Horizontal rules
%    divide reliability | fit | matrices.
%
%  MATRIX ROW — the connectivity evidence, EC beside FC:
%    Full-session EC (RdBu diverging colormap, 99th-pct colour clip) and
%    functional connectivity, same ordering, colormap, and network block
%    dividers, symmetric limits. The upstream-vs-inversion check: if EC looks
%    degenerate and FC looks fine, the timeseries were usable and the model is
%    what failed. FC's diagonal is NaN-masked — self-correlation is 1 by
%    construction and would otherwise set the colour scale.
%
%  REVIEW PAGE (conditional) — appended only for subjects that are Tier 1 or
%    NO ICC in either partition or carry review_recommended. Carries the split-half EC
%    and FC thumbnail pairs and the EC-vs-FC scatter, for diagnosing WHY a
%    flagged subject was flagged. Most subjects get the main page only.
%
%  Layout lives in the POS_* / HDR_* block below, not inline.
%
%  PDF PAGES
%    params.report.pdf_content = 'image' (default) writes each page as an
%    image at params.report.pdf_dpi (default 150): about a second a page.
%    'vector' keeps vector graphics, but the review page's semi-transparent
%    EC-vs-FC scatter (one point per connection) then slows with the ROI
%    count: about 12 s a page at 100 ROIs. Both default here, so a results
%    file from an older run (whose params lack them) still draws.
%
%  FILE NAME
%    qc_<sub_id>_<run_id>.pdf, <sub_id> the subject's bundle subject_id
%    (bcx_subject_id, from the first ROI set that holds the subject), with any
%    character outside [A-Za-z0-9_-] replaced by '_'. The header prints the
%    same id.
%
%  DRAWING LATER
%    Callable on its own after a run with skip_plots = true:
%      S = load('<run folder>/results_<run_id>.mat');
%      r = load('<run folder>/roi_subsets.mat');
%      bcx_visual_qc(S.results, S.results.params, r.roi_subsets);
%
%  COMPATIBILITY
%    exportgraphics (R2020a+) used for multi-page PDF append.
%    Falls back to per-page PDF files on older MATLAB.

%% Setup
bcx_path_guard(params);   % FieldTrip compat folders break colorbar (flip)
pdf_opt = local_pdf_options(params);
run_id  = local_get_run_id(params);
qc_dir  = fullfile(params.dirs.output, 'export', 'qc_figures');
if ~isfolder(qc_dir), mkdir(qc_dir); end

N_roisets = numel(roi_subsets);
N_subs    = size(results.grid, 2);

%% Load network labels and full ROI name list
net_labels_all   = local_load_network_labels(params); % net_labels_all is either an {N_ROI_total x 1} cell or {} (empty)
all_roi_names_full = local_load_roi_names(params, roi_subsets);
% The labels are read by position against the full ROI list (the roi_list
% file, or the converter's names before diagnosis), as bcx_define_roisets
% reads them: a length mismatch means they are not aligned, so draw the
% pages without network blocks, as when the file is missing.
if ~isempty(net_labels_all) && numel(net_labels_all) ~= numel(all_roi_names_full)
    warning('bcx_visual_qc:networkLabelsLength', ...
        ['bcx_visual_qc: network_labels length (%d) does not match the full ROI ' ...
         'list (%d) — skipping block labels.'], ...
        numel(net_labels_all), numel(all_roi_names_full));
    net_labels_all = {};
end

% Subject ids: the bundle's subject_id per ROI set (bcx_subject_id; refuses a
% run whose ids are not unique before a page is drawn).
ids_rs = cell(N_roisets, 1);
for i_rs_id = 1:N_roisets
    ids_rs{i_rs_id} = bcx_subject_id(results, i_rs_id, params, roi_subsets(i_rs_id).label);
end

bcx_log(params, 1, 'Visual QC: generating %d subject PDF(s) -> %s\n', N_subs, qc_dir);

% Draw hidden; put the session's default back on return AND on error, so
% figures the user opens after a run are visible again.
old_fig_visible = get(groot, 'DefaultFigureVisible');
set(groot, 'DefaultFigureVisible', 'off');
restore_fig_visible = onCleanup(@() set(groot, 'DefaultFigureVisible', old_fig_visible));
% Create one hidden figure object for the entire run — never call figure(N)
hfig = figure('Visible', 'off', 'Color', [1 1 1], ...
    'Units', 'inches', 'Position', [1 1 13 9], ...
    'PaperUnits', 'inches', 'PaperSize', [13 9], ...
    'PaperPosition', [0 0 13 9], ...
    'NumberTitle', 'off', 'Name', 'rDCM Visual QC');

%% ---- Page geometry ----------------------------------------------------
%  All positions in normalized figure units; the page is 13 x 9 inches.
%  Edit here, not inline, so the rows stay in register.
%
%  Header       four full-width lines, broadest scope first:
%               run -> ROI set + tier counts -> subject -> QC status (both tiers)
%  Reliab. row  two panels: between-ROI | self, cohort cc distribution + subject
%  (divider)    Y_DIV1
%  Fit line     cosine sim, corr(sym EC, FC), logF, each with a cohort median
%  (divider)    Y_DIV2
%  Matrix row   two panels: EC | FC (same order, colormap, network dividers)
%
%  WHY THE RELIABILITY PANELS SHOW THE COHORT. Users read them to see where a
%  subject sits relative to the group, so each panel is the cohort distribution
%  of cc (floor-corrected reliability) with the subject marked — intuitive, and
%  it does not saturate the way a per-subject null percentile does. The tier
%  itself is a null-percentile cut that does not map onto cc, so the marker is
%  coloured by tier and the null percentile is printed beside cc. (An earlier
%  version drew each subject's own mismatched-pair null here; it showed the tier
%  directly but was opaque to read and every marker pinned right once the cohort
%  saturated.)
%
%  WHY FC IS HERE. It answers the one question EC alone cannot: if this
%  subject's EC looks bad, were the timeseries bad too (upstream problem) or
%  fine (inversion problem)? Same colormap and symmetric limits as EC so the
%  two are comparable at a glance.
%
%  WHAT WAS REMOVED, AND WHY. The Fit-and-Reliability table duplicated the ICC/
%  percentile now on the reliability markers; its fit numbers became the fit
%  line. A later status strip that restated the tiers/cc/rank was itself removed
%  once those live on the QC STATUS header and the reliability panels. The
%  full-width self-connection deviation bar plotted values within ~1e-3 of the
%  prior (a near-design-constant) and dominated the page; removed. The split-
%  half EC thumbnails moved to the conditional review page, where the split-half
%  comparison is a diagnostic rather than the decision (the panels quantify it).
%
%  Alignment invariants (keep these true if you move anything):
%    POS_NBT/POS_NSF share their y and height          (null row aligns)
%    POS_EC/POS_FC share their y and height            (matrix row aligns)
%    POS_NBT(1) == POS_EC(1) and POS_NSF(1) == POS_FC(1)  (columns align)
HDR_X = 0.045;                              % left margin for all header lines
HDR_W = 0.915;                              % header lines span the full width
HDR_Y = [0.960, 0.933, 0.906, 0.878];       % line 1..4, top to bottom
HDR_H = 0.028;

% Vertical order below the header: reliability panels, a divider, the fit-metric
% line, a divider, then the matrices.
POS_NBT = [0.055,  0.650, 0.410,  0.165];   % reliability row — between-ROI cc
POS_NSF = [0.545,  0.650, 0.410,  0.165];   % reliability row — self-connection cc

Y_DIV1  = 0.605;                             % divider: reliability | fit metrics
Y_FIT   = 0.560;                             % fit-metric text line (via local_hdr)
Y_DIV2  = 0.530;                             % divider: fit metrics | matrices

POS_EC  = [0.055,  0.075, 0.400,  0.400];   % matrix row — full-session EC
POS_FC  = [0.545,  0.075, 0.400,  0.400];   % matrix row — functional connectivity

for i_sub = 1:N_subs

    sub_id = local_get_subid(ids_rs, i_sub);
    pdf_path   = fullfile(qc_dir, sprintf('qc_%s_%s.pdf', ...
        regexprep(sub_id, '[^A-Za-z0-9_\-]', '_'), run_id));
    first_page = true;

    for i_rs = 1:N_roisets

        rs       = roi_subsets(i_rs);
        rs_label = rs.label;
        N_ROIs   = numel(rs.roi_names);

        %% Subset network labels to this ROI set, then sort
        if ~isempty(net_labels_all)
            [found, roi_idx] = ismember(rs.roi_names, all_roi_names_full);
            if ~all(found)
                warning('bcx_visual_qc: %d ROI(s) in subset "%s" not found in network labels — skipping block labels.', ...
                    sum(~found), rs_label);
                net_labels_rs = {};
            else
                net_labels_rs = net_labels_all(roi_idx);
            end
        else
            net_labels_rs = {};
        end
        [perm_idx, blk_lbl, blk_s, blk_e] = bcx_network_sort(rs.roi_names, net_labels_rs);

        %% Best config
        
        qc_i = results.qc{i_rs};

        tier     = local_safe_idx(qc_i.tier_offdiag, i_sub, 0);
        gated_i  = logical(local_safe_idx(qc_i.hard_gate_flag, i_sub, true));
        tier_col = local_tier_color(tier, gated_i);   % offdiag tier — used by the review page

        ec_out = local_safe_cell(results.grid, i_rs, i_sub);

        %% Figure setup — reuse the single hidden figure, never raise it
        clf(hfig);
        set(hfig, 'Visible', 'off');   % clf can reset Visible on some MATLAB versions

        %% MATRIX ROW, left: full-session EC matrix
        ha_ec = axes('Position', POS_EC, 'Parent', hfig);
        A_win = local_get_A(ec_out);
        if ~isempty(A_win)

            A_win_d = A_win(perm_idx, perm_idx);
            A_plot = A_win_d;
            A_plot(1:N_ROIs+1:end) = NaN;       % mask diagonal
            
            offdiag_vals = A_plot(~isnan(A_plot));
            clim_val = prctile(abs(offdiag_vals), 99);
            if isempty(clim_val) || clim_val == 0 || isnan(clim_val)
                clim_val = 1;
            end
            
            imagesc(ha_ec, A_plot, [-clim_val, clim_val]);
            colormap(ha_ec, local_rdbu_cmap(256));
            
            % Draw diagonal as black squares on top
            hold(ha_ec, 'on');
            for d = 1:N_ROIs
                rectangle(ha_ec, 'Position', [d-0.5, d-0.5, 1, 1], ...
                    'FaceColor', [0 0 0], 'EdgeColor', 'none');
            end
            hold(ha_ec, 'off');

            cb = colorbar(ha_ec, 'Location', 'eastoutside');
            % cb.Position(3) = 0.018;   % narrow bar
            cb.Label.String = 'EC weight (a.u.)';
            cb.FontSize      = 8;
            % colorbar first, THEN square: colorbar shrinks the axes, and
            % squaring afterwards re-fits the image inside what is left.
            axis(ha_ec, 'square');
            xlabel(ha_ec, 'Source ROI', 'FontSize', 9);
            ylabel(ha_ec, 'Target ROI', 'FontSize', 9);
            % Network block labels replace per-ROI ticks
            if ~isempty(blk_lbl)
                local_add_block_labels(ha_ec, blk_lbl, blk_s, blk_e, N_ROIs);
                ha_ec.XLabel.Units = 'normalized';
                ha_ec.XLabel.Position = [0.5, -0.1, 0];
                ha_ec.YLabel.Units = 'normalized';
                ha_ec.YLabel.Position = [-0.1, 0.5, 0];
            else
                % No network labels — suppress ticks but keep axis titles in default position
                ha_ec.XTick = [];
                ha_ec.YTick = [];
            end
        else
            axis(ha_ec, 'off');
            text(ha_ec, 0.5, 0.5, 'EC data unavailable', 'Units', 'normalized', ...
                'HorizontalAlignment', 'center', 'FontSize', 11, ...
                'Color', [0.5 0.5 0.5]);
        end
        title(ha_ec, 'Full-session EC', 'FontSize', 10, 'FontWeight', 'bold');

        %% SECTION 3, column 2: functional connectivity
        %  Same ordering and colormap as EC, symmetric limits, so the two read
        %  as one comparison. This is the upstream-vs-inversion check: if EC
        %  looks degenerate and FC looks fine, the timeseries were usable and
        %  the model is what failed.
        ha_fc = axes('Position', POS_FC, 'Parent', hfig);
        fc_i  = [];
        if isfield(results, 'fc'), fc_i = local_safe_cell(results.fc, i_rs, i_sub); end
        if ~isempty(fc_i) && isstruct(fc_i) && isfield(fc_i, 'FC') && ...
                ~isempty(fc_i.FC) && size(fc_i.FC,1) == N_ROIs
            F_plot = fc_i.FC(perm_idx, perm_idx);
            F_plot(1:size(F_plot,1)+1:end) = NaN;   % self-correlation is 1 by
                                                    % construction and would
                                                    % set the colour scale
            fl = max(abs(F_plot(:)), [], 'omitnan');
            if ~isfinite(fl) || fl == 0, fl = 1; end
            imagesc(ha_fc, F_plot, [-fl, fl]);
            colormap(ha_fc, local_rdbu_cmap(256));
            cb_fc = colorbar(ha_fc, 'Location', 'eastoutside');
            cb_fc.Label.String = 'Pearson r';
            cb_fc.FontSize     = 8;
            % colorbar first, THEN square, matching the EC panel: the colorbar
            % shrinks the axes and squaring afterwards re-fits the image.
            axis(ha_fc, 'square');
            xlabel(ha_fc, 'Source ROI', 'FontSize', 9);
            ylabel(ha_fc, 'Target ROI', 'FontSize', 9);
            % Same network block dividers and labels as the EC matrix, so the
            % two panels read on one grid. FC lacked these; the |r| scale that
            % used to sit in the xlabel moves to the title.
            if ~isempty(blk_lbl)
                local_add_block_labels(ha_fc, blk_lbl, blk_s, blk_e, N_ROIs);
                ha_fc.XLabel.Units = 'normalized';
                ha_fc.XLabel.Position = [0.5, -0.1, 0];
                ha_fc.YLabel.Units = 'normalized';
                ha_fc.YLabel.Position = [-0.1, 0.5, 0];
            else
                ha_fc.XTick = []; ha_fc.YTick = [];
            end
        else
            axis(ha_fc, 'off');
            text(ha_fc, 0.5, 0.5, 'FC unavailable', 'Units', 'normalized', ...
                'HorizontalAlignment', 'center', 'FontSize', 10, ...
                'Color', [0.5 0.5 0.5]);
            fl = NaN;
        end
        if isfinite(fl)
            title(ha_fc, sprintf('Functional connectivity  (|r| <= %.2f)', fl), ...
                'FontSize', 10, 'FontWeight', 'bold');
        else
            title(ha_fc, 'Functional connectivity', 'FontSize', 10, 'FontWeight', 'bold');
        end

        %% Per-subject metric values (shared by Section 2 columns)
        fit_i = local_safe_cell(results.fit, i_rs, i_sub);

        cos_val      = local_get_scalar(fit_i, 'cosine_sim_mean');
        cc_off_val   = local_safe_idx(qc_i.cc_offdiag, i_sub, NaN);

        %% NULL ROW: floor-corrected reliability vs the cohort, per partition
        %  Each panel shows the whole cohort's distribution of cc (floor-
        %  corrected reliability) for one partition, with THIS subject marked —
        %  answering "how does this subject compare to the group?" on the metric
        %  that already has the floor removed. cc is comparable across subjects
        %  and, unlike the null percentile, does not saturate on a high-signal
        %  cohort. The floor (cc = 0) is what pairing two DIFFERENT subjects'
        %  halves scores; above it is real subject-specific reliability, up to
        %  1 = perfect. Two panels because the partitions are tiered
        %  independently. The pass/marginal/fail tier is a null-percentile cut
        %  that does not map cleanly onto cc (see spec H.4c), so it is stated as
        %  a label in the status strip above, not shaded here.
        cc_specs = { ...
            POS_NBT, 'cc_offdiag', 'cc_offdiag_rank', 'n_cc_scorable_offdiag', ...
                     'Between-ROI connections', 'tier_offdiag', 'null_offdiag_pctile'; ...
            POS_NSF, 'cc_diag',    'cc_diag_rank',    'n_cc_scorable_diag', ...
                     'Self-connections', 'tier_diag', 'null_diag_pctile'};

        for i_np = 1:2
            ha_n = axes('Position', cc_specs{i_np,1}, 'Parent', hfig);
            cc_all = [];
            if isfield(qc_i, cc_specs{i_np,2}), cc_all = qc_i.(cc_specs{i_np,2}); end
            cc_fin = cc_all(isfinite(cc_all));
            mv     = local_safe_idx(cc_all, i_sub, NaN);
            rank_v = local_safe_idx(qc_i.(cc_specs{i_np,3}), i_sub, NaN);
            if isfield(qc_i, cc_specs{i_np,4}), nsc = qc_i.(cc_specs{i_np,4}); else, nsc = 0; end
            % Colour the marker by THIS partition's tier — the between-ROI and
            % self panels are tiered independently, so a subject can be amber
            % (marginal) on one and green (pass) on the other.
            pcol  = local_tier_color(local_safe_idx(qc_i.(cc_specs{i_np,6}), i_sub, 0), gated_i);
            % The null percentile is what actually sets the tier, so it goes on
            % the marker: it explains why the colour is what it is.
            pct_v = local_safe_idx(qc_i.(cc_specs{i_np,7}), i_sub, NaN);

            if isempty(cc_fin) || ~isfinite(mv)
                axis(ha_n, 'off');
                text(ha_n, 0.5, 0.5, 'reliability unavailable', 'Units', 'normalized', ...
                    'HorizontalAlignment', 'center', 'FontSize', 9, 'Color', [0.5 0.5 0.5]);
                title(ha_n, cc_specs{i_np,5}, 'FontSize', 9, 'FontWeight', 'bold');
                continue
            end

            nx_lo = min([cc_fin(:); mv; 0]);  nx_hi = max([cc_fin(:); mv]);
            if nx_hi <= nx_lo, nx_lo = mv - 0.1; nx_hi = mv + 0.1; end
            npad  = max(0.02, 0.08*(nx_hi - nx_lo));
            nx_lo = nx_lo - npad;  nx_hi = nx_hi + npad;
            ny_lo = -1.05; ny_hi = 1.45;

            hold(ha_n, 'on');
            ha_n.Color = [0.94 0.94 0.94];   % light-grey panel background
            % Shade only BELOW the floor: cc < 0 is worse than a stranger-
            % pairing, unambiguously bad. Above the floor is NOT shaded — being
            % above chance is not the same as passing (the tier is a separate,
            % null-percentile cut), so a green "good zone" there would mislead.
            local_zone(ha_n, nx_lo, 0, [0.97 0.90 0.90], ny_lo, ny_hi);

            % Cohort distribution of cc: violin (KDE) over the mirrored y, plus
            % a rug of the individual subjects.
            if numel(cc_fin) >= 5
                [ng, ndens] = local_kde(cc_fin, min(cc_fin), max(cc_fin));
                if ~isempty(ndens) && max(ndens) > 0
                    nw = 0.72 * ndens / max(ndens);
                    fill(ha_n, [ng, fliplr(ng)], [nw, -fliplr(nw)], ...
                        [0.45 0.60 0.80], 'FaceAlpha', 0.45, ...
                        'EdgeColor', [0.28 0.42 0.62], 'LineWidth', 0.6);
                end
            end
            n_d = numel(cc_fin);
            rug_x = [cc_fin(:)'; cc_fin(:)'; nan(1, n_d)];
            rug_y = repmat([ny_lo; ny_lo + 0.26; NaN], 1, n_d);
            plot(ha_n, rug_x(:), rug_y(:), '-', 'Color', [0.42 0.42 0.42], 'LineWidth', 0.5);

            % The floor line, labelled along itself.
            plot(ha_n, [0 0], [ny_lo 1.0], '--', 'Color', [0.35 0.35 0.35], 'LineWidth', 1.1);
            text(ha_n, 0, ny_lo + 0.42, ' floor (chance)', 'Rotation', 90, ...
                'FontSize', 6, 'Color', [0.35 0.35 0.35], 'VerticalAlignment', 'middle');

            % This subject, coloured by this partition's tier.
            plot(ha_n, [mv mv], [ny_lo 1.0], '-', 'Color', pcol, 'LineWidth', 1.6);
            plot(ha_n, mv, 0, 'o', 'MarkerSize', 8, ...
                'MarkerFaceColor', pcol, 'MarkerEdgeColor', 'k', 'LineWidth', 0.9);

            if isfinite(pct_v)
                lbl = {sprintf('cc %.2f   (%s pct)', mv, local_ordinal(100*pct_v))};
            else
                lbl = {sprintf('cc %.2f', mv)};
            end
            if isfinite(rank_v) && nsc > 0
                lbl{end+1} = sprintf('rank %d/%d in cohort', round(rank_v), nsc); %#ok
            end
            lx = mv; lha = 'center'; nspan = nx_hi - nx_lo;
            if (mv - nx_lo) < 0.22*nspan
                lha = 'left';  lx = nx_lo + 0.01*nspan;
            elseif (nx_hi - mv) < 0.22*nspan
                lha = 'right'; lx = nx_hi - 0.01*nspan;
            end
            text(ha_n, lx, 1.06, lbl, 'FontSize', 7, 'FontWeight', 'bold', ...
                'Color', pcol, 'HorizontalAlignment', lha, 'VerticalAlignment', 'bottom', ...
                'Interpreter', 'none');

            xlim(ha_n, [nx_lo nx_hi]);  ylim(ha_n, [ny_lo ny_hi]);
            ha_n.YTick = [];  box(ha_n, 'on');
            xlabel(ha_n, ['floor-corrected reliability (cc):  0 = chance floor,' ...
                '  1 = perfect'], 'FontSize', 7);
            title(ha_n, cc_specs{i_np,5}, 'FontSize', 9, 'FontWeight', 'bold');
            hold(ha_n, 'off');
        end

        %% Fit-metric line + section dividers
        %  The reliability line that used to sit here was removed: the tiers, cc
        %  and rank are already on the QC STATUS header and the reliability
        %  panels. What is left unique is the fit metrics, called out with a
        %  title. Each carries an outlier flag tied EXACTLY to the advisory
        %  system, and only where an advisory exists: logF has Adv A (> 2 SD
        %  below the reference-set mean), so it is flagged; cosine has none
        %  (cosine < 0 is a hard gate, shown in QC STATUS) and corr(sym EC, FC)
        %  has none, so they print plain. Two rules separate reliab. | fit | mat.
        tier_off_i = local_safe_idx(qc_i.tier_offdiag, i_sub, 0);
        tier_dia_i = local_safe_idx(qc_i.tier_diag,    i_sub, 0);
        cc_dia_val = local_safe_idx(qc_i.cc_diag,      i_sub, NaN);
        logF_i     = local_safe_idx(qc_i.logF,         i_sub, NaN);
        ec_fc_val  = NaN;
        if isfield(qc_i, 'ec_vs_fc') && isfield(qc_i.ec_vs_fc, 'ec_fc_corr_sym')
            ec_fc_val = local_safe_idx(qc_i.ec_vs_fc.ec_fc_corr_sym, i_sub, NaN);
        end
        logF_flag = '';
        if isfield(qc_i, 'adv_logF') && logical(local_safe_idx(qc_i.adv_logF, i_sub, false))
            logF_flag = '   [LOW: Adv A]';
        end
        fit_str = sprintf(['Fit metrics:    cosine sim = %s       ' ...
                           'corr(sym EC, FC) = %s       logF = %s%s'], ...
            local_fmt_num(cos_val), local_fmt_num(ec_fc_val), ...
            local_fmt_num(logF_i), logF_flag);
        local_hdr(hfig, HDR_X, Y_FIT, HDR_W, HDR_H, fit_str, 9, 'normal', [0 0 0]);

        % Divider rules (figure-normalized). reliability | fit | matrices.
        annotation(hfig, 'line', [HDR_X, HDR_X + HDR_W], [Y_DIV1 Y_DIV1], ...
            'Color', [0.70 0.70 0.70], 'LineWidth', 0.75);
        annotation(hfig, 'line', [HDR_X, HDR_X + HDR_W], [Y_DIV2 Y_DIV2], ...
            'Color', [0.70 0.70 0.70], 'LineWidth', 0.75);


        %% SECTION 1: four full-width header lines, broadest scope first
        %  Each line owns the whole page width and is left-justified, so a long
        %  QC-status reason can never collide with a panel title to its right —
        %  which is exactly what the old three-box header did once tier labels
        %  grew from 'EXCLUDE' to 'UNRELIABLE (below ICC floor)'.

        % Line 1 — whole run
        local_hdr(hfig, HDR_X, HDR_Y(1), HDR_W, HDR_H, ...
            sprintf('Run: %s', run_id), 9, 'normal', [0.40 0.40 0.40]);

        % Line 2 — this ROI set: identity, then the cohort's tier breakdown
        local_hdr(hfig, HDR_X, HDR_Y(2), HDR_W, HDR_H, ...
            sprintf(['ROI set: %s  (%d ROIs)   cohort between-ROI:  PASS %d  ' ...
                     'MARG %d  UNREL %d   |   self:  PASS %d  MARG %d  UNREL %d   (N = %d)'], ...
                rs_label, N_ROIs, ...
                qc_i.N_pass_partition(1), qc_i.N_marginal_partition(1), ...
                qc_i.N_unreliable_partition(1), ...
                qc_i.N_pass_partition(2), qc_i.N_marginal_partition(2), ...
                qc_i.N_unreliable_partition(2), qc_i.N_subs), ...
            10, 'normal', [0 0 0]);

        % Line 3 — this subject
        local_hdr(hfig, HDR_X, HDR_Y(3), HDR_W, HDR_H, ...
            sprintf('Subject: %s', sub_id), 13, 'bold', [0 0 0]);

        % Line 4 — verdict, PARTITIONED. The two partitions are tiered
        % independently, so the status names both. A hard gate is a
        % whole-subject failure (no usable estimate in either partition), so it
        % is shown once as FAIL with its exclusion_reason; otherwise both tiers
        % are named (tier 0 there = NO ICC, not FAIL), coloured by the stricter
        % of the two, and any Tier-1 fail_reason (which names its partition) is
        % appended.
        if qc_i.hard_gate_flag(i_sub)
            status_str = sprintf('QC STATUS: FAIL — %s', qc_i.exclusion_reason{i_sub});
            stat_col   = local_tier_color(0, true);
        else
            status_str = sprintf('QC STATUS:  between-ROI %s   |   self %s', ...
                local_tier_str(tier_off_i, false), local_tier_str(tier_dia_i, false));
            stat_col   = local_tier_color(min(tier_off_i, tier_dia_i), false);
            fr = qc_i.fail_reason{i_sub};
            if ~isempty(fr)
                status_str = sprintf('%s  —  %s', status_str, fr);
            end
        end
        local_hdr(hfig, HDR_X, HDR_Y(4), HDR_W, HDR_H, ...
            status_str, 11, 'bold', stat_col);

        local_export_page(hfig, pdf_path, first_page, pdf_opt);
        first_page = false;

        %% Conditional REVIEW page — only for flagged subjects, so the common
        %  case stays one page. Flag = Tier 1 in either partition (at/below
        %  chance), NO ICC in either partition (tier 0 without a hard gate), or
        %  an advisory review recommendation.
        noicc_i = ~gated_i && (tier_off_i == 0 || tier_dia_i == 0);
        need_review = (tier_off_i == 1) || (tier_dia_i == 1) || noicc_i || ...
                      logical(local_safe_idx(qc_i.review_recommended, i_sub, false));
        if need_review
            rv = struct('sub_id', sub_id, 'run_id', run_id, 'rs_label', rs_label, ...
                'tier_off', tier_off_i, 'tier_dia', tier_dia_i, ...
                'cc_off', cc_off_val, 'cc_dia', cc_dia_val, 'cos', cos_val, ...
                'ec_fc', ec_fc_val, 'logF', logF_i, 'tier_col', tier_col);
            local_draw_review_page(hfig, results, qc_i, i_rs, i_sub, ...
                perm_idx, N_ROIs, rv);
            local_export_page(hfig, pdf_path, false, pdf_opt);   % always appends
        end

    end  % i_rs

    bcx_log(params, 1, '  Written: %s\n', pdf_path);

end  % i_sub

if ishandle(hfig), close(hfig); end
bcx_log(params, 1, 'Visual QC complete.\n');

end  % bcx_visual_qc



%% ====================================================================
%  BLOCK LABEL HELPER
%
%  The network order comes from bcx_network_sort (atlas-agnostic): it
%  permutes the ROIs so that each label of params.filenames.network_labels
%  forms one contiguous block, in first-appearance order. This helper draws
%  the block dividers and labels on both axes. No atlas parsing here: with
%  no network_labels file the matrices keep the ROI-list order, unlabelled.
%% ====================================================================


function local_add_block_labels(ha, blk_lbl, blk_s, blk_e, N_ROIs, varargin)
%% Draw network block dividers and centred labels on both axes.
%  blk_lbl / blk_s / blk_e come from bcx_network_sort.
%  Optional varargin{1} = font_size override.

N_blocks = numel(blk_lbl);
blk_ctrs = (blk_s + blk_e) / 2;

ha.XTick = [];
ha.YTick = [];
ha.XLim  = [0.5, N_ROIs + 0.5];
ha.YLim  = [0.5, N_ROIs + 0.5];

if ~isempty(varargin) && isnumeric(varargin{1})
    fs = varargin{1};
elseif N_blocks <= 10, fs = 7;
elseif N_blocks <= 16, fs = 6;
else,                  fs = 5;
end

% Rotate x-axis labels when there are many blocks
x_rot = 0;
if N_blocks > 9, x_rot = 90; end

% Divider lines
hold(ha, 'on');
for b = 1:N_blocks - 1
    bdy = blk_e(b) + 0.5;
    line(ha, [bdy bdy],         [0.5 N_ROIs+0.5], ...
         'Color', [0.55 0.55 0.55], 'LineWidth', 0.5, 'HitTest', 'off');
    line(ha, [0.5 N_ROIs+0.5], [bdy bdy], ...
         'Color', [0.55 0.55 0.55], 'LineWidth', 0.5, 'HitTest', 'off');
end
hold(ha, 'off');

% Labels
for b = 1:N_blocks
    % X-axis (source ROIs)
    text(ha, blk_ctrs(b), N_ROIs + 2, blk_lbl{b}, ...
         'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
         'FontSize', fs, 'Interpreter', 'none', ...
         'Rotation', x_rot, 'Clipping', 'off');
    % Y-axis (target ROIs)
    text(ha, -1, blk_ctrs(b), blk_lbl{b}, ...
         'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle', ...
         'FontSize', fs, 'Interpreter', 'none', 'Clipping', 'off');
end

end  % local_add_block_labels

%% ====================================================================
%%  REVIEW PAGE
%% ====================================================================

function local_draw_review_page(hfig, results, qc_i, i_rs, i_sub, ...
    perm_idx, N_ROIs, rv)
%% Conditional second page for a flagged subject. The main page delivers the
%  decision; this page explains a bad one. It carries the split-half EC and FC
%  thumbnail pairs (moved off the main page, where the null panels already
%  quantify split-half agreement) and the EC-vs-FC scatter, plus a short guide
%  to reading them. Drawn only when the caller found the subject flagged.
clf(hfig);
set(hfig, 'Visible', 'off');
cmap = local_rdbu_cmap(256);

% ---- Header: identity and why it was flagged ------------------------
reasons = {};
if rv.tier_off == 1, reasons{end+1} = 'between-ROI at/below chance'; end
if rv.tier_dia == 1, reasons{end+1} = 'self-connections at/below chance'; end
if rv.tier_off == 0, reasons{end+1} = 'NO ICC (between-ROI)'; end
if rv.tier_dia == 0, reasons{end+1} = 'NO ICC (self)'; end
if logical(local_safe_idx(qc_i.review_recommended, i_sub, false))
    reasons{end+1} = 'advisory review recommended';
end
if isempty(reasons), reasons = {'flagged'}; end
local_hdr(hfig, 0.045, 0.945, 0.915, 0.030, ...
    sprintf('REVIEW — %s   (%s,  %s)', rv.sub_id, rv.rs_label, rv.run_id), ...
    11, 'bold', [0 0 0]);
local_hdr(hfig, 0.045, 0.910, 0.915, 0.030, ...
    sprintf('Flagged because: %s', strjoin(reasons, '; ')), ...
    10, 'normal', rv.tier_col);

% ---- Row A: split-half thumbnails, EC pair then FC pair -------------
sh_out = local_safe_cell(results.sh, i_rs, i_sub);
A1 = []; A2 = [];
if isstruct(sh_out)
    if isfield(sh_out,'A1'), A1 = sh_out.A1; end
    if isfield(sh_out,'A2'), A2 = sh_out.A2; end
end
fc_i = [];
if isfield(results, 'fc'), fc_i = local_safe_cell(results.fc, i_rs, i_sub); end
FC1 = []; FC2 = [];
if isstruct(fc_i)
    if isfield(fc_i,'FC1'), FC1 = fc_i.FC1; end
    if isfield(fc_i,'FC2'), FC2 = fc_i.FC2; end
end

thumb_pos = {[0.055 0.540 0.200 0.320], [0.270 0.540 0.200 0.320], ...
             [0.535 0.540 0.200 0.320], [0.750 0.540 0.200 0.320]};
thumb_dat = {A1, A2, FC1, FC2};
thumb_ttl = {'EC half 1', 'EC half 2', 'FC half 1', 'FC half 2'};
% EC halves share one colour scale, FC halves another, so each pair is
% comparable within itself.
ec_clim = local_absclim({A1, A2},   perm_idx, N_ROIs);
fc_clim = local_absclim({FC1, FC2}, perm_idx, N_ROIs);
thumb_clim = [ec_clim, ec_clim, fc_clim, fc_clim];
for t = 1:4
    ha = axes('Position', thumb_pos{t}, 'Parent', hfig);
    M = thumb_dat{t};
    if ~isempty(M) && size(M,1) == N_ROIs
        Md = M(perm_idx, perm_idx);
        Md(1:N_ROIs+1:end) = NaN;           % mask diagonal
        imagesc(ha, Md, [-thumb_clim(t), thumb_clim(t)]);
        colormap(ha, cmap);
        axis(ha, 'square');
        ha.XTick = []; ha.YTick = [];
    else
        axis(ha, 'off');
        text(ha, 0.5, 0.5, 'N/A', 'Units', 'normalized', ...
            'HorizontalAlignment', 'center', 'FontSize', 9, 'Color', [0.55 0.55 0.55]);
    end
    title(ha, thumb_ttl{t}, 'FontSize', 9, 'FontWeight', 'bold');
end

% ---- Row B left: EC-vs-FC scatter, off-diagonal ---------------------
ha_sc = axes('Position', [0.075 0.090 0.360 0.360], 'Parent', hfig);
ec_out = local_safe_cell(results.grid, i_rs, i_sub);
A = local_get_A(ec_out);
FCf = [];
if isstruct(fc_i) && isfield(fc_i, 'FC'), FCf = fc_i.FC; end
if ~isempty(A) && ~isempty(FCf) && size(A,1) == N_ROIs && size(FCf,1) == N_ROIs
    symEC = (A + A') / 2;
    off = ~eye(N_ROIs);
    xv = FCf(off); yv = symEC(off);
    good = isfinite(xv) & isfinite(yv);
    scatter(ha_sc, xv(good), yv(good), 4, [0.30 0.45 0.70], 'filled', ...
        'MarkerFaceAlpha', 0.25);
    xlabel(ha_sc, 'FC (Pearson r)', 'FontSize', 9);
    ylabel(ha_sc, 'symmetric EC  (A + A^T)/2', 'FontSize', 9);
    if isfinite(rv.ec_fc)
        title(ha_sc, sprintf('EC vs FC (off-diagonal)   corr(sym EC, FC) = %+.3f', rv.ec_fc), ...
            'FontSize', 9, 'FontWeight', 'bold');
    else
        title(ha_sc, 'EC vs FC (off-diagonal)', 'FontSize', 9, 'FontWeight', 'bold');
    end
    box(ha_sc, 'on');
else
    axis(ha_sc, 'off');
    text(ha_sc, 0.5, 0.5, 'EC/FC scatter unavailable', 'Units', 'normalized', ...
        'HorizontalAlignment', 'center', 'FontSize', 9, 'Color', [0.55 0.55 0.55]);
end

% ---- Row B right: the metrics and how to read the page --------------
ha_tx = axes('Position', [0.50 0.070 0.455 0.380], 'Parent', hfig);
axis(ha_tx, 'off');
lines = { ...
    sprintf('Tier     between-ROI %-11s  self %s', ...
        local_tier_str(rv.tier_off, false), local_tier_str(rv.tier_dia, false)); ...
    sprintf('cc       between-ROI %-11s  self %s', ...
        local_fmt_num(rv.cc_off), local_fmt_num(rv.cc_dia)); ...
    sprintf('cosine   %-13s  logF %s', ...
        local_fmt_num(rv.cos), local_fmt_num(rv.logF)); ...
    ''; ...
    'How to read this page:'; ...
    '- EC halves alike  -> the estimate is stable; low reliability is'; ...
    '  real between-subject sameness, not within-subject noise.'; ...
    '- FC halves alike but EC halves not -> the timeseries were usable'; ...
    '  and the rDCM inversion is the unstable step.'; ...
    '- neither FC nor EC halves alike -> suspect the data upstream'; ...
    '  (motion, coverage, preprocessing).'; ...
    '- scatter: how much of EC a correlation already gives you. The'; ...
    '  spread off the trend is where EC adds something FC does not.'};
text(ha_tx, 0, 1.0, lines, 'Units', 'normalized', 'FontName', 'Courier', ...
    'FontSize', 9, 'Interpreter', 'none', 'VerticalAlignment', 'top');
end

% --------------------------------------------------------------------------
function c = local_absclim(mats, perm_idx, N_ROIs)
%% 99th-percentile of |off-diagonal| across the given matrices, for a shared
%  colour scale over a pair of half-session thumbnails.
vals = [];
for k = 1:numel(mats)
    M = mats{k};
    if isempty(M) || size(M,1) ~= N_ROIs, continue; end
    Md = M(perm_idx, perm_idx);
    Md(1:N_ROIs+1:end) = NaN;
    vals = [vals; Md(~isnan(Md))]; %#ok<AGROW>
end
if isempty(vals), c = 1; return; end
c = prctile(abs(vals), 99);
if ~isfinite(c) || c == 0, c = 1; end
end

%% ====================================================================
%%  PAGE EXPORT
%% ====================================================================

function opt = local_pdf_options(params)
%% params.report.pdf_content / pdf_dpi, defaulted here (not only in the
%  templates) so params saved by an older run still draw.
opt = struct('content', 'image', 'dpi', 150);
if isfield(params, 'report') && isfield(params.report, 'pdf_content') ...
        && ~isempty(params.report.pdf_content)
    opt.content = lower(char(params.report.pdf_content));
end
if isfield(params, 'report') && isfield(params.report, 'pdf_dpi') ...
        && ~isempty(params.report.pdf_dpi)
    opt.dpi = params.report.pdf_dpi;
end
if ~any(strcmp(opt.content, {'image', 'vector'}))
    error('bcx_visual_qc:badPdfContent', ...
        'bcx_visual_qc: params.report.pdf_content must be ''image'' or ''vector'' (got ''%s'').', ...
        opt.content);
end
if ~(isnumeric(opt.dpi) && isscalar(opt.dpi) && isfinite(opt.dpi) && opt.dpi > 0)
    error('bcx_visual_qc:badPdfDpi', ...
        'bcx_visual_qc: params.report.pdf_dpi must be a positive number.');
end
end

function local_export_page(hfig, pdf_path, is_first, opt)
use_eg = ~verLessThan('matlab', '9.8');   % R2020a = 9.8
if strcmp(opt.content, 'vector')
    eg_args = {'ContentType', 'vector'};
else
    eg_args = {'ContentType', 'image', 'Resolution', opt.dpi};
end
if is_first
    if use_eg
        exportgraphics(hfig, pdf_path, eg_args{:});
    else
        saveas(hfig, pdf_path);
    end
else
    if use_eg
        exportgraphics(hfig, pdf_path, eg_args{:}, 'Append', true);
    else
        [fd, fn, ~] = fileparts(pdf_path);
        n = numel(dir(fullfile(fd, [fn '_page*.pdf']))) + 2;
        saveas(hfig, fullfile(fd, sprintf('%s_page%02d.pdf', fn, n)));
    end
end
end


%% ====================================================================
%%  LOCAL HELPERS (field access, colourmap, tier labels)
%% ====================================================================

function run_id = local_get_run_id(params)
if isfield(params,'log') && isfield(params.log,'run_id') && ~isempty(params.log.run_id)
    run_id = params.log.run_id;
elseif isfield(params,'run_id') && ~isempty(params.run_id)
    run_id = params.run_id;
else
    run_id = 'unknown';
end
end

function sub_id = local_get_subid(ids_rs, i_sub)
% The subject's bundle subject_id (bcx_subject_id) in the first ROI set that
% holds the subject; bcx_subject_id's placeholder MISSING_sub<row> when none.
sub_id = sprintf('MISSING_sub%02d', i_sub);
for r = 1:numel(ids_rs)
    if i_sub <= numel(ids_rs{r}) && ~strcmp(ids_rs{r}{i_sub}, sub_id)
        sub_id = ids_rs{r}{i_sub}; return
    end
end
end


function s = local_fmt_num(x)
% Table cell for a scalar; '-' when unavailable so a blank never reads as 0.
if isempty(x) || ~isfinite(x), s = '-'; else, s = sprintf('%.3f', x); end
end

function s = local_ordinal(n)
% Ordinal string for a number: 1 -> '1st', 62 -> '62nd', 100 -> '100th'. Used
% for the null-percentile annotation on the reliability markers.
if ~isfinite(n), s = ''; return; end
n = round(n);
if mod(n,100) >= 11 && mod(n,100) <= 13
    suf = 'th';
else
    switch mod(n,10)
        case 1,    suf = 'st';
        case 2,    suf = 'nd';
        case 3,    suf = 'rd';
        otherwise, suf = 'th';
    end
end
s = sprintf('%d%s', n, suf);
end

function val = local_safe_cell(C, r, i)
if r<=size(C,1) && i<=size(C,2)
    val = C{r,i};
else
    val = [];
end
end

function v = local_safe_idx(arr, i, default)
if i >= 1 && i <= numel(arr)
    v = arr(i);
else
    v = default;
end
end

function A = local_get_A(ec_out)
A = [];
if isempty(ec_out) || ~isstruct(ec_out), return; end
if isfield(ec_out,'A') && ~isempty(ec_out.A)
    A = ec_out.A;
elseif isfield(ec_out,'Ep') && isstruct(ec_out.Ep) && isfield(ec_out.Ep,'A')
    A = ec_out.Ep.A;
end
end

function val = local_get_scalar(s, field)
val = NaN;
if isempty(s) || ~isstruct(s) || ~isfield(s, field), return; end
v = s.(field);
if ~isempty(v), val = v(1); end
end

function cmap = local_rdbu_cmap(n)
half = ceil(n/2);
blue = [linspace(0.017,1,half)', linspace(0.443,1,half)', linspace(0.690,1,half)'];
red  = [linspace(1,0.698,n-half)', linspace(1,0.094,n-half)', linspace(1,0.168,n-half)'];
cmap = [blue; red];
end

function s = local_tier_str(tier, gated)
% Bare tier word only. The header's line 4 appends the specific reason for
% Tier 0 / Tier 1, so carrying a parenthetical here would duplicate it.
%
% Tier 0 and Tier 1 are BOTH unusable for analysis but differ in kind:
% Tier 0 has no valid estimate in that partition, Tier 1 has a valid
% estimate that is simply too unstable to trust. Tier 0 is FAIL only when
% the subject is hard-gated (dropped from include_all too); otherwise the
% partition has no ICC and the other has one: NO ICC.
switch tier
    case 3,    s = 'PASS';
    case 2,    s = 'MARGINAL';
    case 1,    s = 'UNRELIABLE';
    case 0
        if gated, s = 'FAIL'; else, s = 'NO ICC'; end
    otherwise, s = [char(string(tier)) ' UNKNOWN'];
end
end

function local_hdr(hfig, x, y, w, h, str, fs, weight, col)
%% One full-width, left-justified header line.
annotation(hfig, 'textbox', [x, y, w, h], ...
    'String', str, 'LineStyle', 'none', ...
    'FontSize', fs, 'FontWeight', weight, 'Color', col, ...
    'Interpreter', 'none', ...
    'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle', ...
    'FitBoxToText', 'off', 'Margin', 0);
end

function local_zone(ha, x1, x2, col, y_lo, y_hi)
%% Shaded decision zone spanning [x1 x2]. Explicit RGB, so this patch never
%  picks up a colormap from a neighbouring imagesc axes.
if ~isfinite(x1) || ~isfinite(x2) || x2 <= x1, return; end
patch(ha, [x1 x2 x2 x1], [y_lo y_lo y_hi y_hi], col, ...
    'EdgeColor', 'none', 'HitTest', 'off');
end

function [xg, dens] = local_kde(v, x_lo, x_hi)
%% Gaussian kernel density estimate, Silverman rule-of-thumb bandwidth.
%  Used for the reliability-meter violin. Returns empty for n < 3.
xg = []; dens = [];
v = v(isfinite(v));
n = numel(v);
if n < 3, return; end

sd    = std(v);
iqr_v = prctile(v, 75) - prctile(v, 25);
if iqr_v > 0
    spread = min(sd, iqr_v / 1.349);
else
    spread = sd;
end
if ~(spread > 0)
    % Degenerate: every subject has (near-)identical reliability. Fall back to
    % a hairline bandwidth so the violin renders as a spike rather than NaN.
    spread = max(abs(mean(v)), 1) * 1e-3;
end
h = 0.9 * spread * n^(-1/5);

xg   = linspace(x_lo, x_hi, 200);
dens = zeros(1, numel(xg));
for k = 1:n
    dens = dens + exp(-0.5 * ((xg - v(k)) / h).^2);
end
dens = dens / (n * h * sqrt(2*pi));
end

function c = local_tier_color(tier, gated)
switch tier
    case 3,    c = [0.12 0.52 0.12];   % green
    case 2,    c = [0.75 0.44 0.00];   % amber
    case 1,    c = [0.80 0.10 0.10];   % red   — unreliable
    case 0
        if gated
            c = [0.35 0.35 0.35];      % dark grey — FAIL (hard-gated)
        else
            c = [0.48 0.22 0.62];      % purple — NO ICC in this partition
        end
    otherwise, c = [0.40 0.40 0.40];
end
end

function net_labels = local_load_network_labels(params)
%% Load network_labels CSV if specified and present; return {} otherwise.
net_labels = {};
if ~isfield(params, 'filenames') || ~isfield(params.filenames, 'network_labels')
    return
end
fname = params.filenames.network_labels;
if isempty(fname), return; end
fpath = bcx_convert_common('path', params, fname);   % absolute, or under dirs.root
if ~isfile(fpath)
    warning('bcx_visual_qc: network_labels file not found, skipping block labels:\n  %s', fpath);
    return
end
% Read as setup reads it (bcx_read_roi_list, 'network_labels'): text,
% trimmed, so numeric labels stay labels and ' DMN' is 'DMN'.
net_labels = reshape(bcx_read_roi_list(fpath, {}, params, 'bcx_visual_qc', ...
    'network_labels'), [], 1);
end

function roi_names = local_load_roi_names(params, roi_subsets)
%% Load the full ROI name list from params.filenames.roi_list; with no list
% file, the converter's names that bcx_setup froze into params.data_meta.
% The list is read as bcx_define_roisets read it at setup (bcx_read_roi_list:
% an absolute path as given, the names as text, a header line skipped), so
% its positions line up with the network_labels file.
roi_names = {};
if ~isfield(params.filenames, 'roi_list') || isempty(params.filenames.roi_list)
    if isfield(params, 'data_meta') && isfield(params.data_meta, 'roi_names_all')
        roi_names = params.data_meta.roi_names_all(:);
    end
    return
end
fpath = bcx_convert_common('path', params, params.filenames.roi_list);
if ~isfile(fpath), return; end
known = {};
for k = 1:numel(roi_subsets)
    known = union(known, reshape(cellstr(roi_subsets(k).roi_names), 1, []));
end
try
    roi_names = reshape(bcx_read_roi_list(fpath, known, params, 'bcx_visual_qc'), [], 1);
catch ME
    warning('bcx_visual_qc:roiList', ['bcx_visual_qc: params.filenames.roi_list could not ' ...
        'be read (%s); the figures go without network blocks.'], ME.message);
end
end