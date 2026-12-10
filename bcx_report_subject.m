function bcx_report_subject(results, params, roi_subsets, varargin)
%% Preamble
%{
Generates one plain-text subject-level QC report per ROI set, plus an
optional single-subject deep-dive report when a specific subject is
requested.

Two modes:

  MODE A — Group roster (default):
    One file per ROI set:
      subject_roster_<rs_label>_<run_id>.txt
    Columns: subject_id | bt | sf (tier per partition) | ICC_bt | pct |
             ICC_sf | pct (masked ICC + null percentile per partition) |
             Pearson_r (masked) | bias (bias_index) | logF | Advisories |
             Reason
    Tier labels: FAIL (hard-gated, both partitions) / UNR (1) / MRG (2) /
    PAS (3); NOI = NO ICC: no estimate in that partition (tier 0, not
    hard-gated).
    Sorted: hard-gated first, then by between-ROI null percentile ascending
    each tier (most problematic subjects surface at the top).

  MODE B — Single-subject deep-dive:
    Called as bcx_report_subject(results, params, roi_subsets, sub_id)
    One file per ROI set for the nominated subject:
      subject_report_<sub_id>_<rs_label>_<run_id>.txt
    Sections:
      1. Identification and tier assignment
      2. Decision trace (which gates and thresholds applied, and why)
      3. All QC metrics with group percentiles
      4. Advisory flag detail (which fired, which did not, thresholds)
      5. EC matrix summary (mean |A|, self-connection mean, off-diag range)
      6. Split-half half-by-half comparison (H1 vs H2 logF, cosine)
      7. Cross-ROI-set consistency (tier and ICC across all ROI sets)

  FILE NAMES follow the bundle's rule: <rs_label> is
  matlab.lang.makeValidName of the ROI-set label (as the ec_ / qc_metrics_
  files), <sub_id> the subject's bundle subject_id (bcx_subject_id), with
  any character outside [A-Za-z0-9_-] replaced by '_'. sub_id as passed in
  is matched against qc.subject_ids, as before.

---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
results     := struct from bcx_pipeline
  .qc       {N_roisets x 1} cell of qc structs
  .grid     {N_roisets x N_subs} cell of EC_out structs
  .fit      {N_roisets x N_subs} cell of fit_out structs
params      := pipeline params struct
roi_subsets := struct array from bcx_define_roisets
varargin{1} := (optional) char — subject_id for single-subject deep-dive
%}

%% --- Setup -----------------------------------------------------------
report_dir = fullfile(params.dirs.output, 'export');
if ~isfolder(report_dir), mkdir(report_dir); end

if isfield(params,'log') && isfield(params.log,'run_id')
    run_id = params.log.run_id;
elseif isfield(params,'run_id')
    run_id = params.run_id;
else
    run_id = 'unknown';
end

% Thresholds (must match bcx_rdcm_qc_group defaults)
bias_thr   = qp(params,'bias_threshold', -0.10);
outlier_z  = qp(params,'outlier_z', 3.5);

N_roisets   = numel(roi_subsets);

% Single-subject mode?
single_mode = nargin >= 4 && ~isempty(varargin{1});
if single_mode
    target_id = varargin{1};
else
    target_id = '';
end

%% --- Mode A: group roster per ROI set --------------------------------
if ~single_mode

    for i_rs = 1:N_roisets
        qc_i    = results.qc{i_rs};
        rs      = roi_subsets(i_rs);
        rs_lbl  = rs.label;
        rs_safe = matlab.lang.makeValidName(rs_lbl);   % the bundle's file label
        N_subs  = qc_i.N_subs;

        sub_ids = resolve_sub_ids(qc_i, N_subs, results.grid(i_rs, :));

        fname = fullfile(report_dir, ...
            sprintf('subject_roster_%s_%s.txt', rs_safe, run_id));
        fid   = fopen(fname, 'w');
        if fid == -1
            error('bcx_report_subject: cannot write %s', fname);
        end

        % Header
        sep = repmat('=', 1, 120);
        fprintf(fid, '%s\n', sep);
        fprintf(fid, 'rDCM SUBJECT ROSTER — %s\n', rs_lbl);
        fprintf(fid, 'Run ID : %s\n', run_id);
        fprintf(fid, 'Date   : %s\n', datestr(now,'yyyy-mm-dd HH:MM:SS')); %#ok<TNOW1,DATST>
        fprintf(fid, 'ROI set: %s  (%d ROIs, N=%d subjects)\n', ...
            rs_lbl, numel(rs.roi_names), N_subs);
        fprintf(fid, '%s\n\n', sep);

        fprintf(fid, 'Sort order: hard-gated → Tier 1 → Tier 2 → Tier 3; ');
        fprintf(fid, 'worst-first: hard-gated, then null percentile ascending.\n\n');

        % Column header
        col_fmt = '%-28s %5s %5s %8s %6s %8s %6s %8s %7s %8s %-16s %s\n';
        fprintf(fid, col_fmt, 'subject_id','bt','sf', ...
        'ICC_bt','pct','ICC_sf','pct','Pearson_r','bias', ...
        'logF','Advisories','Reason');
        fprintf(fid, ['(bt = between-ROI, sf = self-connections. The two are tiered\n' ...
                      ' INDEPENDENTLY against their own mismatched-pair nulls, so a subject\n' ...
                      ' unreliable in one is not thereby unreliable in the other. pct = where\n' ...
                      ' the subject''s split-half agreement falls in its own null.)\n\n']);

        fprintf(fid, ['Tier key: FAIL  = no usable estimate in either partition (hard-gated).\n' ...
                      '          UNREL = halves agree no better than a mismatched pairing\n' ...
                      '                  (pct <= 50); excluded from that partition only.\n' ...
                      '          MARG  = above chance but not significantly; group-level only.\n' ...
                      '          PASS  = above chance at p < 0.05 (pct >= 95).\n' ...
                      '          NOI   = NO ICC: no reliability estimate in that partition,\n' ...
                      '                  but not hard-gated; not usable there.\n\n']);

        % Sort: hard-gated first, then by between-ROI null percentile ascending
        % — worst-first, so the subjects needing attention are at the top.
        hg  = qc_i.hard_gate_flag(:);
        pct = qc_i.null_offdiag_pctile(:);
        sort_key = pct;
        sort_key(hg) = -1;
        [~, ord] = sortrows([double(~hg), sort_key], [1, 2]);

        tier_lbl = {'UNR','MRG','PAS'};   % index = tier (1..3)
        for k = 1:N_subs
            i = ord(k);
            tb = qc_i.tier_offdiag(i);  ts = qc_i.tier_diag(i);
            if qc_i.hard_gate_flag(i)
                lb = 'FAIL'; ls = 'FAIL';
            else
                if tb >= 1, lb = tier_lbl{tb}; else, lb = 'NOI'; end
                if ts >= 1, ls = tier_lbl{ts}; else, ls = 'NOI'; end
            end

            adv_str = build_adv_str(qc_i, i);
            % Hard-gated subjects carry exclusion_reason; Tier 1 in either
            % partition carries fail_reason (which names the partition).
            ex_str = '';
            if qc_i.hard_gate_flag(i)
                ex_str = qc_i.exclusion_reason{i};
            elseif tb == 1 || ts == 1
                ex_str = qc_i.fail_reason{i};
            end

            fprintf(fid, col_fmt, sub_ids{i}, lb, ls, ...
                fmt_f(qc_i.icc_s_offdiag_masked(i)), ...
                fmt_pct(qc_i.null_offdiag_pctile(i)), ...
                fmt_f(qc_i.icc_s_diag_masked(i)), ...
                fmt_pct(qc_i.null_diag_pctile(i)), ...
                fmt_f(qc_i.pearson_r_masked(i)), ...
                fmt_f(qc_i.bias_index(i)), ...
                fmt_f2(qc_i.logF(i)), ...
                adv_str, ex_str);
        end

        fprintf(fid, '%s\n\n', repmat('-',1,120));

        % Summary counts
        fprintf(fid, 'Summary:\n');
        fprintf(fid, '  %-32s %8s %8s\n', '', 'between', 'self');
        hg_s = qc_i.hard_gate_flag(:);
        fprintf(fid, '  %-32s %8d %8d\n', 'Tier 0 — No ICC (not gated)', ...
            sum(qc_i.tier_offdiag(:) == 0 & ~hg_s), sum(qc_i.tier_diag(:) == 0 & ~hg_s));
        fprintf(fid, '  %-32s %8d %8d\n', 'Tier 1 — Unreliable (pct <= 50)', ...
            qc_i.N_unreliable_partition(1), qc_i.N_unreliable_partition(2));
        fprintf(fid, '  %-32s %8d %8d\n', 'Tier 2 — Marginal', ...
            qc_i.N_marginal_partition(1), qc_i.N_marginal_partition(2));
        fprintf(fid, '  %-32s %8d %8d\n', 'Tier 3 — Pass (pct >= 95)', ...
            qc_i.N_pass_partition(1), qc_i.N_pass_partition(2));
        fprintf(fid, '  %-32s %8d %8d\n', 'include_group', ...
            sum(qc_i.include_group_offdiag), sum(qc_i.include_group_diag));
        fprintf(fid, '  %-32s %8d %8d\n', 'include_individual', ...
            sum(qc_i.include_individual_offdiag), sum(qc_i.include_individual_diag));
        fprintf(fid, '  Tier 0 — Fail (hard-gated) : %d\n', sum(qc_i.hard_gate_flag));
        fprintf(fid, '  include_all                : %d\n', sum(qc_i.include_all));

        fclose(fid);
        bcx_log(params, 1, 'Subject roster written: %s\n', fname);
    end

%% --- Mode B: single-subject deep-dive --------------------------------
else

    for i_rs = 1:N_roisets
        qc_i   = results.qc{i_rs};
        rs     = roi_subsets(i_rs);
        rs_lbl = rs.label;
        rs_safe = matlab.lang.makeValidName(rs_lbl);   % the bundle's file label
        N_subs = qc_i.N_subs;

        sub_ids = resolve_sub_ids(qc_i, N_subs, results.grid(i_rs, :));

        % Find subject index
        i_sub = find(strcmp(sub_ids, target_id), 1);
        if isempty(i_sub)
            bcx_log(params, 1, ...
                '[bcx_report_subject] Subject "%s" not found in ROI set %s — skipping.\n', ...
                target_id, rs_lbl);
            continue
        end

        % File name: the bundle's subject_id of this row, made file-safe.
        ids_bundle = bcx_subject_id(results, i_rs, params, rs_lbl);
        safe_id = regexprep(ids_bundle{i_sub},'[^A-Za-z0-9_\-]','_');
        fname   = fullfile(report_dir, ...
            sprintf('subject_report_%s_%s_%s.txt', safe_id, rs_safe, run_id));
        fid     = fopen(fname,'w');
        if fid == -1
            error('bcx_report_subject: cannot write %s', fname);
        end

        sep_maj = repmat('=',1,72);
        sep_min = repmat('-',1,72);
        tb = qc_i.tier_offdiag(i_sub);
        ts = qc_i.tier_diag(i_sub);
        tier_lbl_map = { ...
            'FAIL — no usable estimate', ...
            'UNRELIABLE — no better than chance in this partition', ...
            'MARGINAL — above chance, not significantly; group only', ...
            'PASS — above chance at p < 0.05'};
        % Tier 0 is FAIL only when hard-gated; otherwise that partition has no
        % ICC (R30) and the other has one.
        lbl_noicc = 'NO ICC — no reliability estimate in this partition (not hard-gated)';
        if tb == 0 && ~qc_i.hard_gate_flag(i_sub), lb_t = lbl_noicc; else, lb_t = tier_lbl_map{tb+1}; end
        if ts == 0 && ~qc_i.hard_gate_flag(i_sub), ls_t = lbl_noicc; else, ls_t = tier_lbl_map{ts+1}; end
        t_str = sprintf('between-ROI: %s | self: %s', lb_t, ls_t);

        fprintf(fid,'%s\n',sep_maj);
        fprintf(fid,'rDCM SUBJECT DEEP-DIVE REPORT\n');
        fprintf(fid,'Subject : %s\n', target_id);
        fprintf(fid,'ROI set : %s  (%d ROIs)\n', rs_lbl, numel(rs.roi_names));
        fprintf(fid,'Run ID  : %s\n', run_id);
        fprintf(fid,'Date    : %s\n', datestr(now,'yyyy-mm-dd HH:MM:SS')); %#ok<TNOW1,DATST>
        fprintf(fid,'%s\n\n', sep_maj);

        %% Section 1 — Tier assignment
        fprintf(fid,'SECTION 1: TIER ASSIGNMENT\n');
        fprintf(fid,'%s\n', sep_min);
        fprintf(fid,'  Final tier : %s\n\n', t_str);

        %% Section 2 — Decision trace
        fprintf(fid,'SECTION 2: DECISION TRACE\n');
        fprintf(fid,'%s\n', sep_min);
        fprintf(fid,' This section shows exactly why this subject passed, was flagged, or was excluded.\n\n');

        cos_i  = qc_i.cosine_sim(i_sub);
        icc_b  = qc_i.icc_s_offdiag_masked(i_sub);
        icc_s_ = qc_i.icc_s_diag_masked(i_sub);
        pct_b  = qc_i.null_offdiag_pctile(i_sub);
        pct_s  = qc_i.null_diag_pctile(i_sub);

        fprintf(fid,' STAGE 1 — Hard gates: is there a usable estimate at all?\n\n');

        fprintf(fid,'  Gate 1a: cosine_sim_mean < 0 (model inversion failed)\n');
        fprintf(fid,'    Value  : %.4f\n', cos_i);
        fprintf(fid,'    Result : %s\n\n', yn_fire(cos_i < 0));

        fprintf(fid,'  Gate 1b: NEITHER partition has a reliability estimate\n');
        fprintf(fid,'    between-ROI ICC : %s\n', fmt_f(icc_b));
        fprintf(fid,'    self ICC        : %s\n', fmt_f(icc_s_));
        fprintf(fid,'    Result : %s\n\n', yn_fire(isnan(icc_b) && isnan(icc_s_)));

        if qc_i.hard_gate_flag(i_sub)
            ex_str = '';
            if isfield(qc_i,'exclusion_reason') && numel(qc_i.exclusion_reason) >= i_sub
                ex_str = qc_i.exclusion_reason{i_sub};
            end
            fprintf(fid,'  --> TIER 0 (FAIL). No usable estimate; dropped from every\n');
            fprintf(fid,'      inclusion vector, include_all among them.\n');
            fprintf(fid,'      Reason: %s\n\n', ex_str);
        else
            fprintf(fid,'  Hard gates: NONE fired — a valid estimate exists.\n\n');

            fprintf(fid,' STAGE 2 — Tier, assigned separately per partition\n\n');
            fprintf(fid,'  Each partition is scored against ITS OWN mismatched-pair null:\n');
            fprintf(fid,'  this subject''s first half paired with every other subject''s\n');
            fprintf(fid,'  second half, and vice versa. That null is NOT zero, so the raw\n');
            fprintf(fid,'  ICC alone says little.\n\n');

            part_name = {'BETWEEN-ROI connections', 'SELF-connections'};
            part_icc  = [icc_b, icc_s_];
            part_pct  = [pct_b, pct_s];
            part_null = [qc_i.null_offdiag_mean(i_sub), qc_i.null_diag_mean(i_sub)];
            part_cc   = [qc_i.cc_offdiag(i_sub),        qc_i.cc_diag(i_sub)];
            part_tier = [tb, ts];
            for pp = 1:2
                fprintf(fid,'  %s\n', part_name{pp});
                fprintf(fid,'    split-half ICC        : %s\n', fmt_f(part_icc(pp)));
                fprintf(fid,'    mismatched-pair null  : %s\n', fmt_f(part_null(pp)));
                fprintf(fid,'    above chance          : %s\n', fmt_f(part_cc(pp)));
                fprintf(fid,'    percentile of null    : %s\n', fmt_pct(part_pct(pp)));
                switch part_tier(pp)
                    case 1
                        fprintf(fid,'    --> TIER 1 (UNRELIABLE): at or below the null median.\n');
                        fprintf(fid,'        Excluded from THIS partition''s analyses only.\n\n');
                    case 2
                        fprintf(fid,'    --> TIER 2 (MARGINAL): above chance, p >= 0.05.\n\n');
                    case 3
                        fprintf(fid,'    --> TIER 3 (PASS): above chance at p < 0.05.\n\n');
                    otherwise
                        fprintf(fid,'    --> NO ICC: no estimate in this partition (not hard-gated).\n');
                        fprintf(fid,'        Not usable in THIS partition; still in include_all.\n\n');
                end
            end

            fprintf(fid,'  Advisory B: robust z of chance-corrected between-ROI\n');
            fprintf(fid,'  reliability < -%.1f (low tail). Advisory only.\n', outlier_z);
            fprintf(fid,'    z-score : %s\n', fmt_f(qc_i.outlier_z_score(i_sub)));
            fprintf(fid,'    Result  : %s\n\n', yn_fire(qc_i.outlier_flag(i_sub)));
        end

        %% Section 3 — QC metrics with group percentiles
        fprintf(fid,'SECTION 3: QC METRICS WITH GROUP PERCENTILES\n');
        fprintf(fid,'%s\n', sep_min);
        fprintf(fid,' Shows how this subject compares to the rest of the sample on each metric.\n');
        fprintf(fid,' (Percentiles computed over non-excluded subjects in this ROI set.)\n\n');
        
        valid   = ~qc_i.hard_gate_flag;
        metrics = { ...
            'above chance, between-ROI', qc_i.cc_offdiag, qc_i.cc_offdiag(i_sub); ...
            'above chance, self', qc_i.cc_diag, qc_i.cc_diag(i_sub); ...
            'ICC_offdiag_masked', qc_i.icc_s_offdiag_masked, qc_i.icc_s_offdiag_masked(i_sub); ...
            'ICC_diag_masked', qc_i.icc_s_diag_masked, qc_i.icc_s_diag_masked(i_sub); ...
            'ICC_offdiag_unmasked', qc_i.icc_s_offdiag, qc_i.icc_s_offdiag(i_sub); ...
            'ICC_diag_unmasked', qc_i.icc_s_diag, qc_i.icc_s_diag(i_sub); ...
            'Pearson_r_masked', qc_i.pearson_r_masked, qc_i.pearson_r_masked(i_sub); ...
            'bias_index', qc_i.bias_index, qc_i.bias_index(i_sub); ...
            'cosine_sim', qc_i.cosine_sim, qc_i.cosine_sim(i_sub); ...
            'logF', qc_i.logF, qc_i.logF(i_sub); ...
        };
        fprintf(fid,'  %-20s %10s %8s %8s %8s %8s\n', ...
            'Metric','Value','Pctl','Grp-Mean','Grp-Med','Grp-SD');
        fprintf(fid,'  %s\n', repmat('-',1,68));
        for m = 1:size(metrics,1)
            mn   = metrics{m,1};
            vec  = metrics{m,2}(valid);
            val  = metrics{m,3};
            pct  = 100 * mean(vec(isfinite(vec)) < val, 'omitnan');
            gmu  = mean(vec,'omitnan');
            gmed = median(vec,'omitnan');
            gsd  = std(vec,0,'omitnan');
            if isnan(val), pct_s = 'n/a'; else, pct_s = sprintf('%.1f%%', pct); end
            fprintf(fid,'  %-20s %10.4f %8s %8.4f %8.4f %8.4f\n', ...
                mn, val, pct_s, gmu, gmed, gsd);
        end
        fprintf(fid,'\n');

        %% Section 4 — Advisory flag detail
        fprintf(fid,'SECTION 4: ADVISORY FLAGS\n');
        fprintf(fid,'%s\n', sep_min);
        fprintf(fid,' Advisory flags never exclude a subject on their own — they mark cases worth a second look.\n\n');

        valid_v = ~qc_i.hard_gate_flag;
        adv_defs = {
            'A', 'adv_logF',        'logF anomalously low (> 2 SD below group mean)';
            'B', 'adv_reliability', sprintf('Reliability outlier: robust z of chance-corrected between-ROI reliability (cc) < -%.1f, low tail; advisory only, assigns no tier', outlier_z);
            'C', 'adv_bias',        sprintf('bias_index < %.2f', bias_thr);
            'D', 'adv_ec_outlier',  'EC matrix Mahalanobis outlier (PCA-reduced)';
            'E', 'adv_crossnet',    'Cross-network tier discordance';
        };
        for m = 1:size(adv_defs,1)
            lbl   = adv_defs{m,1};
            fld   = adv_defs{m,2};
            desc  = adv_defs{m,3};
            fired = isfield(qc_i,fld) && qc_i.(fld)(i_sub);
            n_grp = 0;
            if isfield(qc_i,fld), n_grp = sum(qc_i.(fld)(valid_v)); end
            fprintf(fid,'  Adv %s: %s\n', lbl, desc);
            if fired
                fprintf(fid,'    Status : FIRED\n');
            else
                fprintf(fid,'    Status : not fired\n');
            end
            fprintf(fid,'    Group  : %d / %d non-gated subjects also flagged\n\n', ...
                n_grp, sum(valid_v));
        end
        rr = isfield(qc_i,'review_recommended') && qc_i.review_recommended(i_sub);
        fprintf(fid,'  review_recommended : %s\n\n', yn_str(rr));

        %% Section 5 — EC matrix summary
        fprintf(fid,'SECTION 5: EC MATRIX SUMMARY\n');
        fprintf(fid,'%s\n', sep_min);
        ec = results.grid{i_rs, i_sub};
        A  = get_A(ec);
        if ~isempty(A) && size(A,1) == numel(rs.roi_names)
            N_r = size(A,1);
            offmask = ~eye(N_r,'logical');
            A_off = A(offmask);
            A_dg  = diag(A);
            fprintf(fid,'  Off-diagonal |A|: mean=%.4f  SD=%.4f  min=%.4f  max=%.4f\n', ...
                mean(abs(A_off)), std(abs(A_off)), min(abs(A_off)), max(abs(A_off)));
            fprintf(fid,' Self-connections: mean=%.4f SD=%.4f min=%.4f max=%.4f\n', ...
                mean(A_dg), std(A_dg), min(A_dg), max(A_dg));
            grp_valid = ~qc_i.hard_gate_flag;
            fprintf(fid,' Group mean self-connection reliability (ICC_diag_masked): %.3f (context; not subject-specific)\n', ...
                mean(qc_i.icc_s_diag_masked(grp_valid),'omitnan'));
            % Top 5 strongest off-diagonal
            [~, si] = sort(abs(A_off), 'descend');
            off_idx = find(offmask);
            fprintf(fid,'  Top 5 strongest off-diagonal connections:\n');
            for kk = 1:min(5,numel(si))
                lin = off_idx(si(kk));
                [r,c] = ind2sub([N_r N_r], lin);
                fprintf(fid,'    %s -> %s  |A|=%.4f  A=%.4f\n', ...
                    rs.roi_names{c}, rs.roi_names{r}, abs(A(r,c)), A(r,c));
            end
        else
            fprintf(fid,'  EC matrix not available for this subject.\n');
        end
        fprintf(fid,'\n');

        %% Section 6 — Split-half half-by-half comparison
        fprintf(fid,'SECTION 6: SPLIT-HALF HALF-BY-HALF\n');
        fprintf(fid,'%s\n', sep_min);
        fit_i = results.fit{i_rs, i_sub};
        if isstruct(fit_i) && isfield(fit_i,'sh_h1')
            h1 = fit_i.sh_h1;  h2 = fit_i.sh_h2;
            fprintf(fid,'  %-20s %12s %12s %12s\n','Metric','H1','H2','H1-H2 diff');
            pf = {'logF','cosine_sim_mean','R2_mean'};
            for kk = 1:numel(pf)
                v1 = gf(h1,pf{kk});  v2 = gf(h2,pf{kk});
                fprintf(fid,'  %-20s %12.4f %12.4f %12.4f\n', pf{kk}, v1, v2, v1-v2);
            end
        else
            fprintf(fid,'  Half-session fit metrics not stored in results.fit.\n');
            fprintf(fid,'  (Set params.splithalf.store_half_fits = true to enable.)\n');
        end
        fprintf(fid,'\n');

        %% Section 7 — Cross-ROI-set consistency
        fprintf(fid,'SECTION 7: CROSS-ROI-SET CONSISTENCY\n');
        fprintf(fid,'%s\n', sep_min);
        fprintf(fid,' Shows whether this subject''s usability verdict changes depending on which ROI set is used.\n\n');

        fprintf(fid,' bt / sf = between-ROI / self-connection tier; ICC_bt / ICC_sf = the masked\n');
        fprintf(fid,' split-half ICC each tier is scored from (ICC_offdiag_masked / ICC_diag_masked).\n');
        fprintf(fid,' FAIL = hard-gated; NOI = NO ICC in that partition, not hard-gated.\n\n');
        fprintf(fid,' %-30s %5s %5s %8s %8s %8s\n', ...
            'ROI set','bt','sf','ICC_bt','ICC_sf','cosine');
        fprintf(fid,'  %s\n', repmat('-',1,69));
        for j_rs = 1:N_roisets
            qc_j = results.qc{j_rs};
            ids_j = resolve_sub_ids(qc_j, qc_j.N_subs, results.grid(j_rs, :));
            i_j  = find(strcmp(ids_j, target_id), 1);
            if isempty(i_j)
                fprintf(fid,'  %-30s (not present)\n', roi_subsets(j_rs).label);
                continue
            end
            tier_lbl_map2 = {'FAIL','UNREL','MARG','PASS'};   % index = tier + 1 (0..3)
            if ~qc_j.hard_gate_flag(i_j), tier_lbl_map2{1} = 'NOI'; end   % tier 0, not gated
            fprintf(fid,' %-30s %5s %5s %8.3f %8.3f %8.3f\n', ...
                roi_subsets(j_rs).label, ...
                tier_lbl_map2{qc_j.tier_offdiag(i_j) + 1}, ...
                tier_lbl_map2{qc_j.tier_diag(i_j) + 1}, ...
                qc_j.icc_s_offdiag_masked(i_j), ...
                qc_j.icc_s_diag_masked(i_j), ...
                qc_j.cosine_sim(i_j));
        end
        fprintf(fid,'\n');

        fprintf(fid,'%s\n',sep_maj);
        fprintf(fid,'END OF SUBJECT REPORT\n');
        fprintf(fid,'%s\n',sep_maj);

        fclose(fid);
        bcx_log(params, 1, 'Subject report written: %s\n', fname);

    end % i_rs (single mode)
end % mode branch

end % main function

%% ====================================================================
%  Local helpers
%% ====================================================================

function ids = resolve_sub_ids(qc_i, N_subs, ec_row)
if isfield(qc_i,'subject_ids') && numel(qc_i.subject_ids) == N_subs
    ids = qc_i.subject_ids(:)';
elseif nargin >= 3 && ~isempty(ec_row)
    ids = cell(1, N_subs);
    for k = 1:N_subs
        if ~isempty(ec_row{k}) && isstruct(ec_row{k}) && isfield(ec_row{k},'subj') && ~isempty(ec_row{k}.subj)
            ids{k} = ec_row{k}.subj;
        else
            ids{k} = sprintf('sub_%03d', k);
        end
    end
else
    ids = arrayfun(@(k) sprintf('sub_%03d',k), 1:N_subs, 'UniformOutput', false);
end
end

function s = build_adv_str(qc_i, i)
parts = {};
flds  = {'adv_logF','adv_reliability','adv_bias','adv_ec_outlier','adv_crossnet'};
lbls  = {'A','B','C','D','E'};
for k = 1:5
    if isfield(qc_i, flds{k}) && qc_i.(flds{k})(i)
        parts{end+1} = lbls{k}; %#ok
    end
end
if isempty(parts)
    s = '';
else
    s = ['Adv ' strjoin(parts,'+')];
    if isfield(qc_i,'review_recommended') && qc_i.review_recommended(i)
        s = [s ' *REVIEW*'];
    end
end
end

function A = get_A(ec_out)
A = [];
if isempty(ec_out) || ~isstruct(ec_out), return; end
if isfield(ec_out,'A') && ~isempty(ec_out.A)
    A = ec_out.A;
elseif isfield(ec_out,'Ep') && isstruct(ec_out.Ep) && isfield(ec_out.Ep,'A')
    A = ec_out.Ep.A;
end
end

function v = gf(s, fld)
v = NaN;
if isstruct(s) && isfield(s, fld) && ~isempty(s.(fld)), v = s.(fld); end
end

function s = fmt_pct(x)
% Null percentile as a whole-number percent; '-' when unavailable.
if isempty(x) || ~isfinite(x), s = '-'; else, s = sprintf('%.0f%%', 100*x); end
end

function s = fmt_f(x)
if isnan(x), s = '     NaN';
else,         s = sprintf('%8.3f', x); end
end

function s = fmt_f2(x)
if isnan(x), s = '     NaN';
else,         s = sprintf('%8.2f', x); end
end

function s = yn_str(x)
if x, s = 'YES'; else, s = 'NO'; end
end

function s = yn_fire(x)
if x, s = 'FIRED'; else, s = 'not fired'; end
end

function v = qp(params, field, default)
if isfield(params,'qc') && isfield(params.qc, field) ...
        && ~isempty(params.qc.(field))
    v = params.qc.(field);
else
    v = default;
end
end


