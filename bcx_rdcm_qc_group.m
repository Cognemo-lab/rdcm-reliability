function qc = bcx_rdcm_qc_group(ec_storage, fit_storage, sh_storage, params, fc_storage)
%% Preamble
%{
Computes group-level QC for a single ROI set and assigns three subject-
inclusion logical vectors for downstream analyses.

All reliability metrics are computed here from the raw split-half EC
matrices in sh_storage and the full-session EC matrices in ec_storage.
No QC logic is performed inside the rDCM run loop.

TIERING — null-referenced, and computed SEPARATELY per partition.

Split-half ICC does not have a floor of zero. Pairing subject X's FIRST half
with subject Y's SECOND half shares the parcellation geometry, the prior, and
the broad per-connection shrinkage pattern — everything except the subject's
own signal — and still scores well above zero, higher on the diagonal than
off it. Most of a raw split-half ICC can be reproduced by pairing two
different people. Every reliability figure here is therefore reported against
its own mismatched-pair null, and tiering is defined relative to it:

    Tier 1 UNRELIABLE  matched <= 50th percentile of its own null
    Tier 2 MARGINAL    above the null median, below the 95th percentile
    Tier 3 PASS        matched >= 95th percentile of its own null
    (Tier 0            hard-gated, or this partition cannot be scored)

The 95th percentile reads as p < 0.05 only with a null pool of 11 or more
subjects. A pool of N gives 2(N-1) null pairings, so the percentile moves in
steps of 1/(2(N-1)); under 11, pctile >= 0.95 means "beat every stranger"
(about p = 0.20 at N = 3, 0.09 at N = 6). The run logs a warning then.

The previous rule used absolute cuts (icc_floor 0.40 / icc_s_pass 0.60)
borrowed from Cicchetti's TEST-RETEST benchmarks. Those assume a floor of
zero. Measured against the null, a fixed cut like 0.60 lands at very
different null percentiles in different ROI sets — "PASS" meant different
things in different ROI sets. Both parameters are gone.

PARTITIONS ARE TIERED SEPARATELY. The criterion was previously
min(icc_s_diag_masked, icc_s_offdiag_masked), which compares two raw ICCs
whose floors differ: a raw ICC can be BELOW chance on the diagonal and well
above it off-diagonal, so the smaller number does not identify the worse
partition. The two partitions also correlate only weakly across subjects, and
many subjects tier differently in the two, so pooling them discarded a nearly
independent measurement. Pipeline 2 analyses them separately, the feature
exports are already split, and this file already refuses to pool them into
one ICC — tiering was the last place issuing a pooled verdict.
qc.subject_tier is retained as min(tier_offdiag, tier_diag) for the combined
case. No inclusion vector or advisory uses it, but the pooled summary counts
(N_pass, N_marginal, N_unreliable, N_fail, prop_usable) are still computed
from it and printed as a summary (manifest, QC report); the per-partition
counts (N_*_partition) are the ones to read.

Decision flow (applied per subject, in order):
  Stage 1 — Hard gates (no usable estimate in EITHER partition → Tier 0,
            dropped from every inclusion vector including include_all):
    Gate 1a: cosine_sim_mean < 0   → model inversion failed
    Gate 1b: both partitions NaN   → no reliability estimate at all
             One partition alone being unavailable does NOT hard-gate: the
             other is tiered normally, since they are independent.
  Stage 2 — Tier per partition, from the null percentile (see above).
            A partition with no estimate (NaN ICC or percentile, or a null
            pool under 3) also gets tier 0 there, although the subject is
            not hard-gated: it stays in include_all, is not below_chance
            (that tests tier 1 only), so it can enter ref_set, and it is
            counted in N_fail_partition. Known limitation of 0.1.0.
  Stage 3 — Advisory flags (never change the tier):
    Adv A: logF anomalously low (> 2 SD below reference mean)
    Adv B: robust-z outlier on cc_offdiag (chance-corrected), low tail.
           No longer caps a subject at Tier 2 — the percentile assigns the
           tier directly — so this is purely advisory. Chance-corrected
           rather than raw, because raw ICC carries the null as an offset
           that varies by ROI set and partition.
    Adv C: bias index (icc_s_offdiag_masked - pearson_r_masked) < threshold
    Adv D: EC matrix Mahalanobis outlier (PCA-reduced, p=adv_d_alpha)
    Adv E: cross-network tier discordance — populated externally by
           the pipeline orchestrator after all ROI sets are processed;
           stored in qc.adv_crossnet for each subject.
  Stage 4 — Posterior informativeness (dataset-level context only):
    R = sigma^2/sigma0^2, and Z = |mu-mu0|/sigma

NOTE — Tier 1 is not a hard gate. Scoring at or below the null median makes a
subject Tier 1 for THAT PARTITION, not Tier 0: the estimate exists and is
merely indistinguishable from chance there, so the subject is retained in
include_all and excluded from that partition's group and individual vectors.
include_all is the "full-session fit AND split halves both succeeded"
denominator: a subject whose full fit succeeded but whose halves failed
(e.g. too short to split) is hard-gated by Gate 1b and is not in it. It remains fully usable in the
other partition. Only a failed inversion, or a wholly absent reliability
estimate in both partitions, hard-gates.

NOTE — Group reference set. All group-relative statistics (Advisory A logF
mean/SD, Advisory B robust-z centre and scale, Advisory D PCA basis) are
computed from qc.ref_set = non-hard-gated AND not below chance in either
partition. Tier 1 subjects are scored against that reference but do not
define it.

MASK CRITERION — the mean-shift component of KL(posterior||prior).

Some ICC variants are computed on a subset of connections ("masked"), the
best-determined ones. The criterion is fixed in code; only the mask SIZE is a
user setting (mask_method with mask_k / mask_p).

The full KL splits exactly into two non-negative terms (see bcx_rdcm_run_single):

    KL = 1/2[ log(s0^2/s^2) + s^2/s0^2 - 1 ]  +  1/2 (mu - mu0)^2 / s0^2
         \_______ KL_var ________________/       \_______ KL_mean ______/
          variance shrinkage                      distance from the prior

Ranking uses KL_mean_A alone. The full KL was tried and fails here: in a
typical whole-brain design the posterior variance stays close to the prior's
and the sum is dominated by KL_var, and KL_var tracks source-region signal
and collinearity rather than connection strength or stability. The resulting
mask came out ANTI-correlated with between-subject reliability (masked mean
ICC_c near zero, against a clearly positive value under KL_mean at the same
mask size).

Because s0^2 is constant within each partition, ranking by KL_mean is
identical to ranking by |mu - mu0|. Off-diagonal (mu0 = 0) that is the raw
strength mask of Frassle & Stephan (2022). On the diagonal (mu0 = -0.5) it
correctly measures data-driven movement, which |mu|-based statistics such as
sqrt(D) do not — sqrt(D) on the diagonal is ~|mu0|/sigma, a restatement of
where the prior sits.

MASK SCOPE — the off-diagonal only. The diagonal is NEVER masked.

Measured on real data, masking monotonically DESTROYS diagonal reliability
while it monotonically IMPROVES off-diagonal reliability, in every ROI set
tried: as the mask shrinks, diagonal ICC_s falls (in a small ROI set, to below
zero) while off-diagonal ICC_s rises.

Two effects drive this, and only the off-diagonal has a counterweight.
Selecting the top connections makes the item set more homogeneous in exactly
the quantity that supplies between-item variance — the ICC numerator — so
ICC attenuates by restriction of range; and fewer items means a noisier ICC.
The off-diagonal offsets both by shedding a large mass of noise-dominated
near-zero connections. The diagonal has no such mass and only N items to
begin with, so both effects bite immediately.

MASK SIZE is a convention, not an estimate. No absolute cut exists: even the
largest values of |mu - mu0|/sigma are far below 1 in a typical design, so
hardly a connection is distinguishable from its prior on any absolute
standard. Adaptive thresholding does not help either — log|mu - mu0| is
unimodal, so Otsu keeps most connections, far more than the mask sizes at
which ICC peaks. The mask selects the most-moved connections, never the
significantly-moved ones, and the report says so. The 15% default sits on the
plateau of the ICC-vs-size curve in the ROI sets tried; it was chosen once as
a convention and should not be re-tuned per dataset.

CAVEAT for masked ICC_c: selecting connections with large between-subject
|mu - mu0| and then reporting their ICC is partly circular, because
between-subject variance is the ICC numerator. Read UNMASKED ICC_c as the
unbiased estimate. It needs no mask to be valid — the prior is constant within
a partition and a constant contributes zero between-item variance, so unmasked
ICC_c is not inflated by prior dominance.

NO POOLED ICC. Diagonal and off-diagonal are never combined into a single ICC.
A pooled ICC is pinned near 1 for every subject because the bimodal prior
(-0.5 vs 0) supplies nearly all of its between-item variance: it measures "the
diagonal is still on the diagonal", has almost no between-subject range, and
is not reported. Off-diagonal is also the only partition FC has a counterpart
for, so keeping them separate is what makes the EC/FC comparison well posed.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
ec_storage := {1 x N_subs} cell of EC_out structs from bcx_rdcm_run_single.
  Each struct has:
    .A      [N x N]   full-session EC matrix
    .subj   char

fit_storage := {1 x N_subs} cell of fit_out structs from bcx_rdcm_run_single.
  Each struct has:
    .cosine_sim_mean  scalar
    .cosine_sim_roi   [N x 1]
    .logF             scalar
    .logF_roi         [N x 1]
    .R_A              [N x N]   posterior/prior variance ratio
    .D_A              [N x N]   mu^2/sigma^2 (distance from ZERO, not prior)
    .KL_mean_A        [N x N]   KL mean-shift term — MASK RANKING STATISTIC
    .KL_var_A         [N x N]   KL variance-shrinkage term
    .KL_A             [N x N]   KL_mean_A + KL_var_A
    .mu0_A            [N x N]   prior means      (required: Pass 1 and the
    .sigma20_A        [N x N]   prior variances   group mask recompute the
                                                  KL mean-shift term from them)

sh_storage := {1 x N_subs} cell of sh structs from bcx_rdcm_splithalf_single.
  Each struct has:
    .A1             [N x N]   EC matrix, first half
    .A2             [N x N]   EC matrix, second half
    .subj           char
    .N_TRs_half     scalar
    .N_ROIs         scalar
  All reliability metrics are computed here, not in bcx_rdcm_splithalf_single.

params := pipeline params struct. Relevant subfields:
  .qc.mask_method        'top_k' | 'top_quartile' (default: 'top_quartile')
  .qc.mask_k             integer (default: 1000, used when method='top_k')
  .qc.mask_p             scalar in [0,1] (default: 0.85 — keeps the top 15%)
  .qc.mask_min_connections       integer (default: 20)
  (icc_floor and icc_s_pass are OBSOLETE — tiering is null-referenced; see
   TIERING. Setting them logs a warning and has no effect.)
  .qc.outlier_z             scalar (default: 3.5)   — robust-z cut for Adv B
  .qc.icc_c_fail            scalar (default: 0.40)
  .qc.icc_c_pass            scalar (default: 0.60)
  .qc.bias_threshold        scalar (default: -0.10) — Advisory C threshold
  .qc.adv_d_pca_variance    scalar (default: 0.90)  — PCA variance for Adv D
  .qc.adv_d_alpha           scalar (default: 0.025) — Mahal. tail for Adv D

---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
qc := struct

  Subject-level inclusion vectors ([N_subs x 1] logical). include_all is
  GLOBAL — a failed inversion is a whole-matrix property — while group and
  individual inclusion are PER PARTITION (see TIERING):
    .include_all                  non-hard-gated
    .include_group_offdiag        between-ROI group analysis    (tier >= 2)
    .include_individual_offdiag   between-ROI individual        (tier == 3)
    .include_group_diag           self-connection group         (tier >= 2)
    .include_individual_diag      self-connection individual    (tier == 3)

  Subject-level tier and flags:
    .tier_offdiag     [N_subs x 1]  0=fail, 1=unreliable, 2=marginal, 3=pass
                                    (0 = hard-gated OR this partition unscorable)
    .tier_diag        [N_subs x 1]  same, for self-connections
    .subject_tier     [N_subs x 1]  min(tier_offdiag, tier_diag) — the criterion
                                    for an analysis that MIXES partitions, which
                                    pipeline 2 avoids. No inclusion vector uses
                                    it; the pooled summary counts below do.
    .N_pass_partition / .N_marginal_partition / .N_unreliable_partition /
    .N_fail_partition   [1 x 2]     counts as [offdiag diag]
    .hard_gate_flag   [N_subs x 1]  logical — any hard gate triggered
    .hard_gate_type   {N_subs x 1}  'cosine'|'no_reliability'|'none'
    .exclusion_reason {N_subs x 1}  Tier 0 reason, '' otherwise
    .fail_reason      {N_subs x 1}  Tier 1 reason (names the partition), '' otherwise
    .below_chance     [N_subs x 1]  logical — Tier 1 in either partition
    .ref_set          [N_subs x 1]  logical — subjects defining group stats

  Per-subject ICC (six variants, all Spearman-Brown corrected):
    .icc_s_offdiag / .icc_s_diag           [N_subs x 1] unmasked
    .icc_s_offdiag_masked                  [N_subs x 1] best-determined off-diagonal
    .icc_s_diag_masked                     [N_subs x 1] == .icc_s_diag; the
                                           diagonal is never masked (MASK SCOPE).
                                           Retained so downstream code can index
                                           masked/unmasked uniformly.
    .pearson_r      [N_subs x 1]   Pearson r, off-diagonal split-half (unmasked)
    .pearson_r_masked [N_subs x 1] Pearson r, off-diagonal, best-determined
    .bias_index     [N_subs x 1]   icc_s_offdiag_masked - pearson_r_masked (Adv C)
    .outlier_flag / .outlier_z_score  [N_subs x 1]  robust-z on cc_offdiag (low tail)

  Mismatched-pair null, per partition — no ICC above is interpretable without
  it. See TIERING:
    .null_offdiag_mean / .null_offdiag_sd   [N_subs x 1]
    .null_offdiag_pctile [N_subs x 1]  fraction of null pairings the matched
                                       value exceeds — THE TIER CRITERION
    .cc_offdiag     [N_subs x 1]   (ICC - null)/(1 - null); 0 = chance
    .null_diag_mean / .null_diag_sd / .null_diag_pctile / .cc_diag  — same,
                                       for self-connections
    .mask_offdiag_s / .mask_diag_s {N_subs x 1} [N x N] logical per-subject masks
                                   (.mask_diag_s is all-true on the diagonal)

  Per-connection ICC ([N x N] matrices). Computed over the off-diagonal GROUP
  set (include_group_offdiag, tier >= 2) only, so ICC_c describes the usable
  group, not the cohort: those subjects were chosen for low half-to-half
  disagreement, which lowers the error term. Intended; the ICC_c null is
  formed on the same subjects and does not undo that selection.
    .icc_c            [N x N]   ICC(3,1) SB-corrected (NaN on diagonal)
    .icc_c_tier       [N x N]   1/2/3 per connection
    .icc_c_mean_offdiag   scalar    mean across all off-diagonal (unmasked)
    .icc_c_mean_masked scalar   mean across strength-masked only
    .icc_c_null       struct    off-diagonal permutation null of ICC_c: n_perm,
                                offdiag_mean / _sd / _p95 / _p99, n_above_p95,
                                n_offdiag, n_offdiag_used, pct_of_null_at_fail
                                / _at_pass (n_perm = 0 when not formed). No
                                diagonal null.
    .icc_c_diag       [N x 1]   ICC_c per self-connection, over the DIAGONAL
                                group set (include_group_diag); computed when
                                that set has 3 or more subjects
    .icc_c_mean_diag  scalar    Fisher-z mean of .icc_c_diag
    .mask_c [N x N] group-level connection mask, ranked by the group-mean KL
                    mean-shift term (off-diagonal: by |mu|, since mu0 = 0)

  Fit metrics:
    .cosine_sim   [N_subs x 1]
    .logF         [N_subs x 1]

  Advisory flags ([N_subs x 1] logical unless noted):
    .adv_logF           Adv A — logF > 2 SD below reference-set mean
    .adv_reliability    Adv B — alias of .outlier_flag (robust-z on
                                cc_offdiag vs the reference set, low tail)
    .adv_bias           Adv C — bias_index < bias_threshold
    .adv_ec_outlier     Adv D — Mahalanobis outlier in PCA-reduced EC space
    .adv_crossnet       Adv E — cross-network discordance (set externally)
    .n_advisories       [N_subs x 1]  count of Adv A-D only. Adv E is NOT
                                      added: bcx_pipeline recomputes
                                      review_recommended with E but leaves
                                      this count as is
    .review_recommended [N_subs x 1]  true when 2 or more of A-E are set

  Posterior informativeness (group means; off-diagonal and masked over
  include_group_offdiag, self-connection over include_group_diag):
    .R_A_group        [N x N]   group-mean R per connection (off-diagonal set)
    .Z_A_group        [N x N]   group-mean |mu-mu0|/sigma per connection
                                (off-diagonal set)
    .R_mean_offdiag / .R_mean_masked / .R_mean_diag  scalar
    .snr_mean_offdiag / .snr_mean_masked / .snr_mean_diag  scalar
                      mean prior-referenced posterior SNR, |mu-mu0|/sigma

  EC vs FC informational gain (2-question checklist):
    Q1 — is directionality reliably non-trivial? (paired t-test per connection
         pair across subjects, Benjamini-Hochberg FDR corrected)
    .ec_vs_fc.direction_pvals_unmasked / _masked      [P x 1] p-values
    .ec_vs_fc.direction_pct_sig_unmasked / _masked    scalar  % significant
    .ec_vs_fc.directionality_nontrivial               logical — at least one
                    BH discovery among the mask_c pairs. mask_c selects pairs
                    by group-mean strength, which favours large forward-minus-
                    reverse differences, so this bar is optimistic.
    Q2 — is the EC matrix meaningfully asymmetric?
    .ec_vs_fc.uppertri_lowertri_corr / _masked  [N_subs x 1] per subject
    .ec_vs_fc.symmetry_mean_r / _masked         scalar
    .ec_vs_fc.asymmetry_informative             logical
    .ec_vs_fc.n_yes / .n_questions              scalar
    .ec_vs_fc.ec_preferred                      logical  true if both are yes

  Summary counts, POOLED over the two partitions through subject_tier (still
  computed and printed as a summary; read the per-partition counts above):
    .N_subs      total subjects
    .N_pass      subject_tier 3
    .N_marginal  subject_tier 2
    .N_unreliable subject_tier 1 — no better than chance in a partition
    .N_fail      subject_tier 0 — hard-gated OR a partition unscorable
    .prop_usable (N_pass + N_marginal) / N_subs

  Parameters used:
    .params_used    struct (for manifest / reporting)
%}

%% --- Parameter defaults ----------------------------------------------

if nargin < 5, fc_storage = {}; end

if ~isfield(params, 'qc'), params.qc = struct(); end

% These must match bcx_pipeline's defaults and the docstring above. They
% were 'top_k' / 0.75, left over from before the mask was re-specified.
% bcx_pipeline sets all four before calling, so the mismatch never
% affected a pipeline run — but a direct bcx_rdcm_qc_group call for a re-QC
% silently got a top-1000 mask instead of a top-15% quantile mask, with
% nothing in the output saying so.
mask_method = get_param(params.qc, 'mask_method', 'top_quartile');
mask_k = get_param(params.qc, 'mask_k', 1000);
mask_p = get_param(params.qc, 'mask_p', 0.85);
mask_min_conn = get_param(params.qc, 'mask_min_connections', 20);
% icc_floor / icc_s_pass are GONE. Tiering is referenced to each partition's
% mismatched-pair null (see TIERING), so an absolute cut on a measure whose
% floor is well above zero and varies by ROI set no longer means anything. Warn
% rather than ignore silently, so a stale config is visible.
if isfield(params.qc, 'icc_floor') || isfield(params.qc, 'icc_s_pass')
    bcx_log(params, 1, ['bcx_rdcm_qc_group: params.qc.icc_floor / icc_s_pass are ' ...
        'obsolete and ignored — tiering is now null-referenced. Remove them ' ...
        'from set_params.\n']);
end
outlier_z = get_param(params.qc, 'outlier_z', 3.5);

icc_c_fail          = get_param(params.qc, 'icc_c_fail',                  0.40);
icc_c_pass          = get_param(params.qc, 'icc_c_pass',                  0.60);
bias_thr            = get_param(params.qc, 'bias_threshold',              -0.10);
adv_d_pca_var       = get_param(params.qc, 'adv_d_pca_variance',          0.90);
adv_d_alpha         = get_param(params.qc, 'adv_d_alpha',                 0.025);

% NOTE: params.qc.mad_k and params.qc.n_perm_asymmetry are no longer read.
% Advisory B became an alias of the robust-z outlier test (which uses
% outlier_z, not a median-kMAD band), and the EC/FC asymmetry permutation
% test was replaced by a paired t-test with Benjamini-Hochberg FDR. Both
% are therefore omitted from params_used rather than reported as "used".

N_subs = numel(fit_storage);

%% --- Determine N_ROIs from first valid entry -------------------------

N = [];
for i = 1:N_subs
    if ~isempty(ec_storage{i}) && isfield(ec_storage{i}, 'A')
        N = size(ec_storage{i}.A, 1);
        break;
    end
end
if isempty(N)
    error('bcx_rdcm_qc_group: no valid EC matrices found in ec_storage.');
end

offdiag_mask = ~logical(eye(N));
diag_idx     = logical(eye(N));

%% --- Validate the cached per-cell fields ------------------------------
% cells/<token>.mat is written once and then reused on every re-run, because
% the checkpoint skips completed estimation jobs. That means a change to what
% bcx_rdcm_run_single stores does NOT propagate until the checkpoint is deleted and
% estimation actually re-runs.
%
% Fail loudly on a stale cache. The previous behaviour was to `continue` past a
% subject whose fit_out lacked a needed field, which turned a version mismatch
% into "all N subjects have NaN reliability and are hard-gated" with nothing in
% the report explaining why.
req_fit = {'mu0_A', 'sigma20_A', 'cosine_sim_mean', 'logF'};
for i = 1:N_subs
    if isempty(fit_storage{i}), continue; end
    missing = req_fit(~isfield(fit_storage{i}, req_fit));
    if ~isempty(missing)
        if isfield(params, 'log') && isfield(params.log, 'ck_file')
            ck_hint = params.log.ck_file;
        else
            ck_hint = fullfile(params.dirs.logs, 'checkpoint_<run_id>.log');
        end
        error('bcx_rdcm_qc_group:staleCells', ...
            ['Cached fit_out is missing required field(s): %s\n' ...
             'The cells/ cache predates the current bcx_rdcm_run_single. The ' ...
             'checkpoint skips re-estimation, so the new fields were never ' ...
             'written.\nDelete the checkpoint and re-run to re-estimate:\n  %s'], ...
            strjoin(missing, ', '), ck_hint);
    end
end

%% --- Collect fit metrics ---------------------------------------------

cosine_sim = nan(N_subs, 1);
logF       = nan(N_subs, 1);

for i = 1:N_subs
    if isempty(fit_storage{i}), continue; end
    cosine_sim(i) = fit_storage{i}.cosine_sim_mean;
    logF(i)       = fit_storage{i}.logF;
end

%% --- Stage 1: Hard gates ---------------------------------------------

% Gate 1a: spectral inversion failure
gate_cosine = cosine_sim < 0;

% Gate 1b: no ICC in either partition (both NaN); computed after the
%          per-subject ICC below and added to hard_gate_flag there

%% --- Per-subject ICC and Pearson r -----------------------------------

icc_s_offdiag = nan(N_subs, 1);
icc_s_diag = nan(N_subs, 1);
icc_s_offdiag_masked = nan(N_subs, 1);
icc_s_diag_masked = nan(N_subs, 1);
pearson_r = nan(N_subs, 1);
pearson_r_masked = nan(N_subs, 1);
mask_offdiag_s = cell(N_subs, 1);
mask_diag_s = cell(N_subs, 1);

% ---- Pass 1: ranking statistic per subject --------------------------------
% The mean-shift component of KL(posterior||prior): how far the data moved
% each connection away from its prior. Within a partition the prior variance
% is constant, so this ranks identically to |mu - mu0|. See MASK CRITERION.
%
% DERIVED here rather than read from fit_out.KL_mean_A. It needs only the
% posterior mean and the two PRIOR quantities, so it costs nothing to
% recompute, it does not go stale when bcx_rdcm_run_single changes what it caches,
% and — unlike anything built on sigma2_A — it is unaffected by the
% posterior-variance orientation.

rank_stat_s = cell(N_subs, 1);
has_pair    = false(N_subs, 1);

for i = 1:N_subs
    if isempty(sh_storage{i}) || ~isfield(sh_storage{i}, 'A1'), continue; end
    if isempty(ec_storage{i}) || ~isfield(ec_storage{i}, 'A'),  continue; end
    rank_stat_s{i} = kl_mean_term(ec_storage{i}.A, ...
                                  fit_storage{i}.mu0_A, fit_storage{i}.sigma20_A);
    has_pair(i)    = true;
end

% ---- Leave-one-out group ranking statistic --------------------------------
% MASK SOURCE. The mask that scores a subject's split halves is built from the
% OTHER subjects' ranking statistics, never that subject's own.
%
% A per-subject mask is derived from the FULL-SESSION EC, which was estimated
% from both halves. Connections then get selected partly BECAUSE A1 and A2
% agreed, and the halves are asked whether they agree there. Measured on real
% data, that circularity inflates the masked ICC by a substantial margin.
% Building the mask from A1 alone is worse, not better: it removes A2 from
% selection but expands A1's range in the selected subset, inflating the
% correlation from that side.
%
% There is no third piece of a subject's data to select on — the halves exhaust
% the session — so a SUBJECT-ADAPTIVE MASK CANNOT BE SCORED AGAINST SPLIT
% HALVES WITHOUT CIRCULARITY. That is a property of the design, not a defect in
% the implementation, and it is why the mask is a group quantity here.
%
% This also makes ICC_s consistent with ICC_c, which has always used the
% group-mean ranking statistic, and gives every subject the same yardstick
% rather than scoring each on its own connection set.

n_pair = sum(has_pair);
if n_pair >= 3
    rs_sum = zeros(N, N);
    for i = find(has_pair)'
        r = rank_stat_s{i};
        r(~isfinite(r)) = 0;
        rs_sum = rs_sum + r;
    end
end

% ---- Pass 2: per-subject ICC, Pearson r, and masks ------------------------

for i = 1:N_subs
    if ~has_pair(i), continue; end

    A1 = sh_storage{i}.A1;
    A2 = sh_storage{i}.A2;

    % Unmasked ICC — off-diagonal and diagonal, never pooled
    icc_s_offdiag(i) = icc_sb(A1(offdiag_mask), A2(offdiag_mask));
    icc_s_diag(i) = icc_sb(A1(diag_idx), A2(diag_idx));

    % Pearson r (off-diagonal, unmasked) — used for bias index
    r_mat = corrcoef(A1(offdiag_mask), A2(offdiag_mask));
    if ~any(isnan(r_mat(:))), pearson_r(i) = r_mat(1,2); end

    % Leave-one-out group ranking statistic for this subject
    if n_pair >= 3
        r_own = rank_stat_s{i}; r_own(~isfinite(r_own)) = 0;
        rank_loo = (rs_sum - r_own) / (n_pair - 1);
    else
        % Too few subjects to leave one out. Fall back to the subject's own
        % statistic and say so — the resulting ICC is circular and must not be
        % read as reliability.
        rank_loo = rank_stat_s{i};
    end

    % Off-diagonal is masked; the diagonal NEVER is (see MASK SCOPE in the
    % preamble). mask_diag_s is retained as an all-true diagonal so downstream
    % code can index uniformly without special-casing.
    mask_off = make_sel_mask(rank_loo, offdiag_mask, mask_method, mask_k, mask_p, mask_min_conn);
    mask_dia = diag_idx;

    mask_offdiag_s{i} = mask_off;
    mask_diag_s{i} = mask_dia;

    % Masked ICC — off-diagonal masked, diagonal complete
    icc_s_offdiag_masked(i) = icc_sb(A1(mask_off), A2(mask_off));
    icc_s_diag_masked(i) = icc_sb(A1(mask_dia), A2(mask_dia));

    % Masked Pearson r — used for bias index on masked connections
    r_mat_m = corrcoef(A1(mask_off), A2(mask_off));
    if ~any(isnan(r_mat_m(:))), pearson_r_masked(i) = r_mat_m(1,2); end
end

if n_pair < 3
    bcx_log(params, 1, ['bcx_rdcm_qc_group: only %d subject(s) with split halves — ' ...
        'the leave-one-out mask is unavailable and the per-subject mask was used. ' ...
        'Masked ICCs are circular for this run.\n'], n_pair);
end

% Bias index computed on the masked off-diagonal set (policy: best-determined only)
bias_index = icc_s_offdiag_masked - pearson_r_masked;

%% --- Mismatched-pair null, per partition -----------------------------
% WHY. Split-half ICC does not have a floor of zero. Pairing subject X's FIRST
% half with subject Y's SECOND half shares the parcellation geometry, the
% prior, and the broad per-connection shrinkage pattern — everything except the
% subject's own signal. That null sits well above zero, higher on the diagonal
% than off it, i.e. most of a raw split-half ICC can be reproduced by pairing
% two different people.
%
% A raw ICC of 0.60 therefore means completely different things in the two
% partitions and in different ROI sets, and cannot be compared against
% benchmarks built for a zero-floor measure. Every reliability figure is
% reported against its own null from here on, and tiering is defined relative
% to it (see TIERING).
%
% Both directions are used — A1_i vs A2_j AND A2_i vs A1_j — giving 2(N-1)
% pairings per subject for a pool of N. Under a pool of 11 the percentile
% step 1/(2(N-1)) is coarser than 0.05, so pctile >= 0.95 means "beat every
% stranger", not p < 0.05: logged once per partition below. Subject i's own mask is held fixed across its pairings,
% so the only thing that varies is whose second half it is scored against.

A1_cells = cell(1, N_subs); A2_cells = cell(1, N_subs);
for i = 1:N_subs
    if has_pair(i), A1_cells{i} = sh_storage{i}.A1; A2_cells{i} = sh_storage{i}.A2; end
end

[null_offdiag_mean, null_offdiag_sd, null_offdiag_pctile, cc_offdiag, pool_offdiag] = ...
    mismatch_null(A1_cells, A2_cells, mask_offdiag_s, icc_s_offdiag_masked, has_pair);
[null_diag_mean, null_diag_sd, null_diag_pctile, cc_diag, pool_diag] = ...
    mismatch_null(A1_cells, A2_cells, mask_diag_s, icc_s_diag_masked, has_pair);
warn_small_pool(params, 'between-ROI', pool_offdiag);
warn_small_pool(params, 'self-connection', pool_diag);

%% --- Gate 1b: no reliability estimate at all -------------------------
% A subject is hard-gated only when NEITHER partition can be scored. One
% partition being unavailable does not invalidate the other — they are tiered
% independently (see TIERING), so a subject with a usable diagonal and an
% unusable off-diagonal still has a usable estimate for self-connection work.
gate_no_icc = isnan(icc_s_offdiag_masked) & isnan(icc_s_diag_masked);
gate_no_icc(gate_cosine) = false;         % keep gate types mutually exclusive
hard_gate_flag = gate_cosine | gate_no_icc;

% Mask size is reported for the off-diagonal only — the diagonal is never masked.
n_mask_counts = cellfun(@(m) sum(m(:)), mask_offdiag_s, 'UniformOutput', true);
valid_for_mask = ~hard_gate_flag & ~isnan(icc_s_offdiag_masked);
if any(valid_for_mask)
    n_mask_median = median(n_mask_counts(valid_for_mask));
else
    n_mask_median = 0;
end
if n_mask_median < mask_min_conn
    bcx_log(params, 1, ...
    'bcx_rdcm_qc_group: connection mask median=%d connections (< min %d).\n', ...
    round(n_mask_median), mask_min_conn);
end

%% --- Stage 2: Tier assignment, independently per partition -----------
% TIERING. Thresholds state a meaning, not a number, and are referenced to
% each partition's own mismatched-pair null:
%
%   Tier 1 UNRELIABLE  halves agree no better than a stranger's (<= 50th pct)
%   Tier 2 MARGINAL    above the null median, below the 95th percentile
%   Tier 3 PASS        exceeds >= 95% of its own null pairings (p < 0.05 with
%                      a pool of 11 or more; under 11, every pairing)
%
% The previous rule used absolute cuts (0.40 / 0.60) borrowed from Cicchetti's
% test-retest benchmarks. Those assume a measure with a floor of zero; this one
% has a floor well above zero that differs by partition and ROI set. Measured
% against the null, a fixed 0.60 lands at very different null percentiles in
% different ROI sets, so "PASS" meant different things in different ROI sets.
%
% PARTITIONS ARE TIERED SEPARATELY. The old criterion was
% min(icc_diag, icc_offdiag_masked), which compares two raw ICCs whose floors
% differ — a raw ICC can be below chance on the diagonal and well above it
% off-diagonal, so the smaller number does not identify the worse partition.
% Measured, the two partitions correlate only weakly across subjects and many
% subjects tier differently in the two, so pooling them discarded a nearly
% independent measurement. Pipeline 2 analyses the two separately, the feature
% exports are already split, and the ICC section above already refuses to pool
% them into one ICC; tiering was the last place issuing a pooled verdict.
%
% Excluding a subject from a self-connection analysis because its OFF-DIAGONAL
% estimates are unreliable is a claim with nothing behind it, and vice versa.

tier_offdiag = tier_from_null(null_offdiag_pctile, icc_s_offdiag_masked, hard_gate_flag);
tier_diag    = tier_from_null(null_diag_pctile,    icc_s_diag_masked,    hard_gate_flag);

% Combined-analysis tier: the stricter of the two. Only meaningful for an
% analysis that mixes partitions, which pipeline 2 avoids — it is kept because
% that question can legitimately be asked, not because anything here uses it.
subject_tier = min(tier_offdiag, tier_diag);

% Subjects known-unreliable in EITHER partition do not define group statistics.
below_chance = (tier_offdiag == 1) | (tier_diag == 1);

% Inclusion vectors. include_all is GLOBAL — a failed inversion is a whole-
% matrix property — while group/individual inclusion is per partition.
include_all               = ~hard_gate_flag;
include_group_offdiag     = tier_offdiag >= 2;
include_individual_offdiag = tier_offdiag == 3;
include_group_diag        = tier_diag >= 2;
include_individual_diag   = tier_diag == 3;

%% --- Group reference set for all group-relative statistics -----------
% Every group statistic that a subject is later JUDGED against — the Advisory
% B robust-z centre and scale, the Advisory A logF mean/SD, the Advisory D PCA
% basis, and the FC-quality flag's centre and scale — is computed from this set
% only: subjects that are neither hard-gated nor below chance (tier 1) in
% either partition. (A partition with tier 0 because it is unscorable does not
% keep a subject out: see Stage 2 in the preamble.)
%
% Rationale: Tier 1 subjects have a valid but known-unreliable estimate.
% Letting them define the reference distribution inflates the MAD, drags the
% logF mean down and seeds the PCA with known-bad matrices — i.e. the worst
% subjects would make the tests less able to detect bad subjects. They are
% still SCORED against the reference; they just do not define it.

ref_set = ~hard_gate_flag & ~below_chance;

%% --- cc rank and null-percentile saturation, per partition -----------
% Two additions that keep the report honest on a high-signal cohort. The null
% percentile is a SIGNIFICANCE statistic: once every subject beats its whole
% null, it pins at the ceiling and stops ordering subjects (on a high-signal
% cohort, all subjects saturated at the 100th percentile in both partitions
% and every ROI set). Neither quantity below depends on the percentile:
%
%  * cc rank — subjects ordered within the cohort by chance-corrected
%    reliability, (ICC - null)/(1 - null). cc keeps varying after the
%    percentile saturates, so it can separate the top group the percentile has
%    tied together. Rank 1 = most reliable of the scorable subjects.
%
%  * saturation flag — the fraction of scorable subjects in the top resolvable
%    percentile bin (beating all but at most one of their null pairings). When
%    a majority sit there the percentile can no longer rank the cohort's upper
%    group, and the report must say so rather than print a column of identical
%    100% values. The 0.50 trigger is a stated CONVENTION, not tuned to any
%    dataset — a different cohort saturates or not on its own numbers.
%
% Note this does NOT substitute cc for the percentile in the tier rule: cc
% distributions of different cohorts can barely overlap, so no fixed cc cut
% discriminates within each of them. The tier stays a pure significance statement; cc answers the
% separate, cohort-level question of whether individual-level analysis is
% viable at all. See TIERING and the WHAT TO DO section of bcx_report_qc.

cc_offdiag_rank = local_rank_desc(cc_offdiag);
cc_diag_rank    = local_rank_desc(cc_diag);
n_cc_scorable_offdiag = sum(isfinite(cc_offdiag));
n_cc_scorable_diag    = sum(isfinite(cc_diag));

sat_frac_threshold = 0.50;   % CONVENTION: majority of the cohort at the ceiling
[null_offdiag_saturated, null_offdiag_ceiling_frac] = ...
    local_saturation(null_offdiag_pctile, sat_frac_threshold);
[null_diag_saturated, null_diag_ceiling_frac] = ...
    local_saturation(null_diag_pctile, sat_frac_threshold);

%% --- Advisory B: reliability outlier ---------------------------------
% Robust z of the CHANCE-CORRECTED off-diagonal reliability against the
% reference set. Chance-corrected, not raw, because raw ICC carries the null as
% an offset that varies by ROI set and partition.
%
% ONE-SIDED, low tail only. A subject whose reliability is anomalously HIGH is
% not a problem. This no longer caps a subject at Tier 2 — the null percentile
% assigns the tier directly — so it is purely advisory.

outlier_z_score = nan(N_subs, 1);
ref_outlier   = ref_set         & ~isnan(cc_offdiag);
score_outlier = ~hard_gate_flag & ~isnan(cc_offdiag);
if sum(ref_outlier) >= 4
    center = median(cc_offdiag(ref_outlier));
    scale = 1.4826 * mad(cc_offdiag(ref_outlier), 1);
    if scale > 0
        outlier_z_score(score_outlier) = ...
        (cc_offdiag(score_outlier) - center) / scale;
    end
end
outlier_flag = outlier_z_score < -outlier_z;
outlier_flag(isnan(outlier_flag)) = false;
outlier_flag(hard_gate_flag) = false;

%% --- Group-level ICC_s summary (Fisher-z averaged, include_group only) ---

% Summaries are over the OFF-DIAGONAL group set. That partition is the one the
% off-diagonal ICCs, Pearson r and bias index describe; the diagonal summary
% below uses its own set.
ig = include_group_offdiag;
igd = include_group_diag;
icc_s_summary = struct();
icc_s_fields  = {'icc_s_offdiag','icc_s_diag', ...
                 'icc_s_offdiag_masked','icc_s_diag_masked'};
icc_s_vectors = {icc_s_offdiag, icc_s_diag, ...
                 icc_s_offdiag_masked, icc_s_diag_masked};

% Each partition is summarised over its OWN group set — the two are tiered
% independently, so averaging one partition over the other's inclusion vector
% would mix populations.
icc_s_sets = {ig, igd, ig, igd};

for fi = 1:numel(icc_s_fields)
    v = icc_s_vectors{fi}(icc_s_sets{fi});
    icc_s_summary.(icc_s_fields{fi}).mean = icc_fisher_mean(v);
    icc_s_summary.(icc_s_fields{fi}).min  = min(v, [], 'omitnan');
    icc_s_summary.(icc_s_fields{fi}).max  = max(v, [], 'omitnan');
end

% Null and chance-corrected summaries — every ICC above is uninterpretable
% without the floor it sits on, so the two travel together.
null_fields  = {'null_offdiag','cc_offdiag','null_diag','cc_diag'};
null_vectors = {null_offdiag_mean, cc_offdiag, null_diag_mean, cc_diag};
null_sets    = {ig, ig, igd, igd};
for fi = 1:numel(null_fields)
    v = null_vectors{fi}(null_sets{fi});
    icc_s_summary.(null_fields{fi}).mean = mean(v, 'omitnan');
    icc_s_summary.(null_fields{fi}).min  = min(v, [], 'omitnan');
    icc_s_summary.(null_fields{fi}).max  = max(v, [], 'omitnan');
end

icc_s_summary.pearson_r_masked.mean = icc_fisher_mean(pearson_r_masked(ig));
icc_s_summary.pearson_r_masked.min  = min(pearson_r_masked(ig), [], 'omitnan');
icc_s_summary.pearson_r_masked.max  = max(pearson_r_masked(ig), [], 'omitnan');

% bias_index is a difference of two bounded quantities, not itself a
% correlation coefficient — arithmetic mean remains appropriate here
icc_s_summary.bias_index.mean = mean(bias_index(ig), 'omitnan');
icc_s_summary.bias_index.min  = min(bias_index(ig), [], 'omitnan');
icc_s_summary.bias_index.max  = max(bias_index(ig), [], 'omitnan');

%% --- Gate type strings, exclusion and failure reasons ----------------
% exclusion_reason — Tier 0 only. No usable estimate exists in EITHER
%                    partition; the subject is dropped from everything.
% fail_reason      — Tier 1 in at least one partition. An estimate exists but
%                    agrees no better than a mismatched pairing there; the
%                    subject stays in include_all and is excluded from that
%                    partition's group/individual vectors only.
%
% gate_cosine and gate_no_icc are mutually exclusive by construction (see
% the gate block above), so this if/elseif chain is exhaustive.

hard_gate_type   = repmat({'none'}, N_subs, 1);
exclusion_reason = repmat({''},     N_subs, 1);
fail_reason      = repmat({''},     N_subs, 1);

for i = 1:N_subs
    if gate_cosine(i)
        exclusion_reason{i} = sprintf( ...
            'Gate 1a: model inversion failed (cosine_sim_mean=%.3f < 0)', cosine_sim(i));
        hard_gate_type{i}   = 'cosine';
    elseif gate_no_icc(i)
        exclusion_reason{i} = ['Gate 1b: no reliability estimate in either ' ...
            'partition (split-half unavailable)'];
        hard_gate_type{i}   = 'no_reliability';
    else
        parts = {};
        if tier_offdiag(i) == 1
            parts{end+1} = sprintf(['between-ROI ICC %.3f at the %.0fth ' ...
                'percentile of its null (mean %.3f)'], ...
                icc_s_offdiag_masked(i), 100*null_offdiag_pctile(i), ...
                null_offdiag_mean(i)); %#ok<AGROW>
        end
        if tier_diag(i) == 1
            parts{end+1} = sprintf(['self-connection ICC %.3f at the %.0fth ' ...
                'percentile of its null (mean %.3f)'], ...
                icc_s_diag_masked(i), 100*null_diag_pctile(i), ...
                null_diag_mean(i)); %#ok<AGROW>
        end
        if ~isempty(parts)
            fail_reason{i} = ['no better than chance — ' strjoin(parts, '; ')];
        end
    end
end

%% --- Stage 3: Advisory flags -----------------------------------------
% Advisories are ASSIGNED to any non-hard-gated subject (Tier 1 included),
% but the group statistics they are measured against come from ref_set only
% (see the reference-set block above).

valid     = ~hard_gate_flag & ~isnan(cc_offdiag);  % eligible to be flagged
ref_valid = ref_set         & ~isnan(cc_offdiag);  % defines group statistics

% Advisory A: logF anomalously low (> 2 SD below group mean)
logF_mean_grp = mean(logF(ref_valid), 'omitnan');
logF_std_grp  = std(logF(ref_valid),  0, 'omitnan');
adv_logF      = logF < (logF_mean_grp - 2 * logF_std_grp);
adv_logF(hard_gate_flag) = false;

% Advisory B is the outlier_flag computed above (robust z of cc_offdiag
% against the reference set, low tail), so it is aliased directly.
adv_reliability = outlier_flag;

% Advisory C: bias index below threshold
adv_bias = bias_index < bias_thr;
adv_bias(hard_gate_flag | isnan(bias_index)) = false;

% Advisory D: EC matrix Mahalanobis outlier in PCA-reduced space
% Uses off-diagonal entries of A_full; PCA via SVD on centred data;
% Mahalanobis distance in top-K PC space vs chi2 threshold.
%
% The column means, PCA basis and score covariance are estimated from
% ref_valid subjects only; every `valid` subject is then projected onto that
% basis and scored.
%
% OUT-OF-MASK HANDLING: a connection outside a subject's own connection mask is not
% well determined FOR THAT SUBJECT and must not contribute to that subject's
% distance. It is therefore set to zero AFTER centring — "no deviation from
% the group mean", the neutral non-contributing value. Setting it to NaN
% BEFORE centring (the previous approach) propagated NaN through mean() into
% svd() and silently produced zero flags on every run.
adv_ec_outlier = false(N_subs, 1);
try
    has_data  = @(ii) ~isempty(ec_storage{ii}) && isfield(ec_storage{ii}, 'A') ...
                      && ~isempty(mask_offdiag_s{ii});
    idx_score = find(valid);
    idx_score = idx_score(arrayfun(has_data, idx_score));
    idx_ref   = intersect(idx_score, find(ref_valid));
    n_score   = numel(idx_score);
    n_ref     = numel(idx_ref);
    n_offdiag = N * (N - 1);

    if n_ref >= 5  % minimum for meaningful PCA
        A_mat   = nan(n_score,   n_offdiag);
        in_mask = false(n_score, n_offdiag);
        for ki = 1:n_score
            ii            = idx_score(ki);
            A_mat(ki,:)   = ec_storage{ii}.A(offdiag_mask)';
            in_mask(ki,:) = mask_offdiag_s{ii}(offdiag_mask)';
        end

        is_ref = ismember(idx_score, idx_ref);  % rows of A_mat inside the reference pool

        % Reference-pool column statistics, over in-mask entries only
        ref_vals = A_mat(is_ref,:);
        ref_vals(~in_mask(is_ref,:)) = NaN;
        col_n   = sum(~isnan(ref_vals), 1);
        col_mu  = mean(ref_vals, 1, 'omitnan');
        col_var = var(ref_vals,  0, 1, 'omitnan');

        % Keep only connections the reference pool can actually characterise
        keep_cols = col_n >= 3 & isfinite(col_var) & col_var > 0;

        if sum(keep_cols) >= 2
            A_cen = A_mat(:, keep_cols) - col_mu(keep_cols);
            A_cen(~in_mask(:, keep_cols)) = 0;   % out-of-mask -> no deviation

            % SVD-based PCA on the reference rows only
            [~, S, V] = svd(A_cen(is_ref,:), 'econ');
            eigvals = diag(S).^2 / (n_ref - 1);
            cum_var = cumsum(eigvals) / sum(eigvals);
            K = find(cum_var >= adv_d_pca_var, 1, 'first');
            if isempty(K), K = size(V, 2); end
            K = max(K, 2);                              % at least 2 PCs
            K = min(K, min(size(V, 2), n_ref - 1));     % keep cov(scores) full rank

            scores = A_cen * V(:, 1:K);
            mu_pc  = mean(scores(is_ref,:), 1);
            sig_pc = cov(scores(is_ref,:));

            % Mahalanobis distance per scored subject
            mah = nan(n_score, 1);
            if rcond(sig_pc) > eps
                for ki = 1:n_score
                    d_pc    = scores(ki,:) - mu_pc;
                    mah(ki) = d_pc / sig_pc * d_pc';
                end
            end

            % Chi-squared threshold: chi2inv(1-alpha, K)
            % Approximated without Statistics Toolbox:
            chi2_thr = chi2_approx(K, 1 - adv_d_alpha);
            outlier_flags = mah > chi2_thr;
            outlier_flags(isnan(outlier_flags)) = false;
            adv_ec_outlier(idx_score(outlier_flags)) = true;
        end
    end
catch ME
    bcx_log(params, 1, ...
        'bcx_rdcm_qc_group: Advisory D (EC outlier) failed: %s\n', ME.message);
end

% Advisory E: cross-network tier discordance — placeholder, set externally
adv_crossnet = false(N_subs, 1);

% Advisory count and review flag (A-D only; E added by orchestrator)
n_advisories = double(adv_logF) + double(adv_reliability) + ...
               double(adv_bias) + double(adv_ec_outlier);
review_recommended = n_advisories >= 2;

%% --- Per-connection ICC ----------------------------------------------

icc_c           = nan(N);
icc_c_diag      = nan(N,1);
icc_c_tier_mat  = nan(N);
icc_c_null      = struct('n_perm', 0);
mean_A_group    = nan(N);
mask_c = false(N);
icc_c_mean_offdiag  = NaN;
icc_c_mean_diag = NaN;
icc_c_mean_masked = NaN;


% Off-diagonal group set. The per-connection ICC over off-diagonal connections
% is a property of that partition, so it uses that partition's inclusion
% vector; the diagonal loop below uses its own.
idx_group = find(include_group_offdiag)';
n_grp = numel(idx_group);
idx_group_no_outlier = find(include_group_offdiag & ~outlier_flag)';
n_grp_no_outlier = numel(idx_group_no_outlier);

if n_grp >= 3
    A1_stack    = nan(N, N, n_grp);
    A2_stack    = nan(N, N, n_grp);
    A_full_stack = nan(N, N, n_grp);

    for ki = 1:n_grp
        ii = idx_group(ki);
        if ~isempty(sh_storage{ii}) && isfield(sh_storage{ii}, 'A1')
            A1_stack(:,:,ki)    = sh_storage{ii}.A1;
            A2_stack(:,:,ki)    = sh_storage{ii}.A2;
        end
        if ~isempty(ec_storage{ii}) && isfield(ec_storage{ii}, 'A')
            A_full_stack(:,:,ki) = ec_storage{ii}.A;
        end
    end

    for r = 1:N
        for c = 1:N
            if r == c, continue; end
            v1c = squeeze(A1_stack(r,c,:));
            v2c = squeeze(A2_stack(r,c,:));
            ok  = isfinite(v1c) & isfinite(v2c);
            if sum(ok) < 3, continue; end
            icc_c(r,c) = icc_sb(v1c(ok), v2c(ok));
        end
    end

    %% --- ICC_c null: permuted subject pairing -------------------------
    % ICC_s has a floor because its items are CONNECTIONS within one subject,
    % which all share the parcellation geometry and the prior. ICC_c's items
    % are SUBJECTS at one connection, so that argument does not carry over —
    % but the null is NOT centred near zero at small group sizes: raw ICCs
    % under no correspondence scatter around zero, and the Spearman-Brown
    % step-up stretches the negative ones (2r/(1+r), unbounded towards raw -1),
    % so the null mean falls below zero and its spread widens as the group
    % shrinks (on synthetic data with 10 group subjects, mean about -0.29 and
    % 95th percentile about 0.69, above the 0.60 pass cut). Every other ICC in
    % this report is measured against its own null, and so is this one.
    %
    % The permutation differs from the ICC_s null: there, one subject's first
    % half is paired with a DIFFERENT subject's second half. Here, the subject
    % LABELS on A2 are shuffled, breaking the subject correspondence while
    % leaving both marginal distributions untouched.
    %
    % One permutation of subject labels is applied to EVERY connection in a
    % draw, not an independent shuffle per connection. A per-connection
    % shuffle would also destroy the cross-connection structure, which is not
    % what is being tested — the question is what ICC_c looks like when the
    % subject correspondence is wrong, exactly as for ICC_s.
    %
    % Pooled across connections rather than per-connection: the tier bands are
    % one set of cuts applied to all connections, so the relevant null is the
    % distribution of a single ICC_c value under no correspondence.
    %
    % SEEDED. An unseeded null would make the reported thresholds drift
    % between identical re-runs for no reason.
    n_perm_iccc = 20;
    rs_null = RandStream('mt19937ar', 'Seed', 20240501);

    V1 = reshape(A1_stack, N*N, n_grp)';    % [n_grp x N^2]
    V2 = reshape(A2_stack, N*N, n_grp)';
    % Columns must be complete across subjects: the vectorised ICC has no
    % per-column finite filter, unlike icc_sb. The real ICC_c above tolerates
    % partial columns (>= 3 subjects), so on data with missing cells the null
    % would be estimated from a subset of the connections the tiers describe.
    % icc_c_null.n_offdiag_used records that subset's size beside n_offdiag
    % (all off-diagonal connections); nothing reads it yet, and the report
    % prints only n_offdiag.
    col_ok = all(isfinite(V1), 1) & all(isfinite(V2), 1);
    off_lin = find(offdiag_mask(:)' & col_ok);
    % Off-diagonal only. There is no ICC_c null for the diagonal: these stacks
    % hold the off-diagonal group set, while icc_c_diag is scored over the
    % diagonal group set (below), so a null built here would describe the
    % wrong population.

    if numel(off_lin) > 0 && n_grp >= 3
        null_off = nan(n_perm_iccc, numel(off_lin));
        for pi = 1:n_perm_iccc
            prm = randperm(rs_null, n_grp);
            null_off(pi,:) = icc_sb_cols(V1(:,off_lin), V2(prm,off_lin));
        end
        nv = null_off(isfinite(null_off));
        icc_c_null.n_perm      = n_perm_iccc;
        icc_c_null.offdiag_mean = mean(nv);
        icc_c_null.offdiag_sd   = std(nv);
        icc_c_null.offdiag_p95  = quantile(nv, 0.95);
        icc_c_null.offdiag_p99  = quantile(nv, 0.99);
        icc_c_null.n_above_p95  = sum(icc_c(offdiag_mask) > icc_c_null.offdiag_p95);
        icc_c_null.n_offdiag    = nnz(offdiag_mask);
        icc_c_null.n_offdiag_used = numel(off_lin);   % complete columns only
        % Where the inherited bands sit inside the null
        icc_c_null.pct_of_null_at_fail = mean(nv < icc_c_fail);
        icc_c_null.pct_of_null_at_pass = mean(nv < icc_c_pass);
    end

    icc_c_tier_mat(icc_c <  icc_c_fail & offdiag_mask) = 1;
    icc_c_tier_mat(icc_c >= icc_c_fail & icc_c < icc_c_pass & offdiag_mask) = 2;
    icc_c_tier_mat(icc_c >= icc_c_pass & offdiag_mask) = 3;

    % Group-level mask — same criterion and same size rule as the subject-level
    % mask, applied to the group-mean KL mean-shift term. Off-diagonal only:
    % the diagonal is never masked.
    mean_A_group = mean(A_full_stack, 3, 'omitnan');

    klm_stack = nan(N, N, n_grp);
    for ki = 1:n_grp
        ii = idx_group(ki);
        if ~isempty(ec_storage{ii}) && isfield(ec_storage{ii}, 'A')
            klm_stack(:,:,ki) = kl_mean_term(ec_storage{ii}.A, ...
                fit_storage{ii}.mu0_A, fit_storage{ii}.sigma20_A);
        end
    end
    mean_klm_group = mean(klm_stack, 3, 'omitnan');

    mask_c = make_sel_mask(mean_klm_group, offdiag_mask, ...
        mask_method, mask_k, mask_p, mask_min_conn);

    % Summary means
    icc_c_vals_offdiag = icc_c(offdiag_mask);
    icc_c_mean_offdiag = icc_fisher_mean(icc_c_vals_offdiag);
    icc_c_vals_masked = icc_c(mask_c);
    icc_c_mean_masked = icc_fisher_mean(icc_c_vals_masked);


end

%% --- Per-connection ICC on the diagonal ------------------------------
% Over the DIAGONAL group set (include_group_diag), and outside the
% off-diagonal block above: it runs whenever the diagonal group set has 3 or
% more subjects, whatever the off-diagonal group size. Read straight from
% sh_storage rather than reusing A1_stack: that stack is built over the
% off-diagonal group set, and the two partitions are tiered independently, so
% reusing it would score self-connections over the wrong population. Only N
% values per subject are needed, so no stack is worth it.
idx_group_d = find(include_group_diag)';
if numel(idx_group_d) >= 3
    d1 = nan(numel(idx_group_d), N);
    d2 = nan(numel(idx_group_d), N);
    for ki = 1:numel(idx_group_d)
        ii = idx_group_d(ki);
        if ~isempty(sh_storage{ii}) && isfield(sh_storage{ii}, 'A1')
            d1(ki,:) = diag(sh_storage{ii}.A1)';
            d2(ki,:) = diag(sh_storage{ii}.A2)';
        end
    end
    for r = 1:N
        ok = isfinite(d1(:,r)) & isfinite(d2(:,r));
        if sum(ok) < 3, continue; end
        icc_c_diag(r) = icc_sb(d1(ok,r), d2(ok,r));
    end
    icc_c_mean_diag = icc_fisher_mean(icc_c_diag);
end

%% --- Per-connection ICC, outliers excluded (for sensitivity check) ---

icc_c_mean_offdiag_no_outlier = NaN;
if n_grp_no_outlier >= 3
    A1_stack2 = nan(N, N, n_grp_no_outlier);
    A2_stack2 = nan(N, N, n_grp_no_outlier);
    for ki = 1:n_grp_no_outlier
        ii = idx_group_no_outlier(ki);
        if ~isempty(sh_storage{ii}) && isfield(sh_storage{ii}, 'A1')
            A1_stack2(:,:,ki) = sh_storage{ii}.A1;
            A2_stack2(:,:,ki) = sh_storage{ii}.A2;
        end
    end
    icc_c2 = nan(N);
    for r = 1:N
        for c = 1:N
            if r == c, continue; end
            v1c = squeeze(A1_stack2(r,c,:));
            v2c = squeeze(A2_stack2(r,c,:));
            ok = isfinite(v1c) & isfinite(v2c);
            if sum(ok) < 3, continue; end
            icc_c2(r,c) = icc_sb(v1c(ok), v2c(ok));
        end
    end
    vals2 = icc_c2(offdiag_mask);
    icc_c_mean_offdiag_no_outlier = icc_fisher_mean(vals2);
end

%% --- Posterior informativeness (R and prior-referenced SNR) ---------
% Two complementary quantities, both group means, each over its partition's
% group set (the file's per-partition rule): the off-diagonal and masked means
% over include_group_offdiag (tier_offdiag >= 2), the self-connection means
% over include_group_diag (tier_diag >= 2). R_A_group / Z_A_group, the
% per-connection matrices, are built over the off-diagonal group set.
%
%   R = sigma^2 / sigma0^2      how much the data shrank the posterior VARIANCE
%   Z = |mu - mu0| / sigma      how far the data moved the posterior MEAN,
%                               in units of the remaining uncertainty
%
% Z is PRIOR-REFERENCED, and that matters. fit_out.D_A is mu^2/sigma^2 —
% distance from ZERO — which equals Z^2 only where the prior mean is zero. That
% holds off-diagonal but not on the diagonal, where mu0 = -0.5: there sqrt(D_A)
% collapses to roughly |mu0|/sigma and reports ~16 for every dataset, which is a
% restatement of where the prior sits and says nothing about data influence.
% Reporting sqrt(D_A) invited exactly that misreading, so Z replaces it. The
% off-diagonal figures are unchanged (mu0 = 0 there, so Z == sqrt(D_A)); only
% the self-connection figure is corrected. D_A is still stored per subject in
% fit_out as a diagnostic.

R_stack = nan(N, N, max(n_grp,1));
Z_stack = nan(N, N, max(n_grp,1));

for ki = 1:n_grp
    ii = idx_group(ki);
    if isfield(fit_storage{ii}, 'R_A') && ~isempty(fit_storage{ii}.R_A)
        R_stack(:,:,ki) = fit_storage{ii}.R_A;
    end
    if ~isempty(ec_storage{ii}) && isfield(ec_storage{ii}, 'A') && ...
            isfield(fit_storage{ii}, 'sigma2_A') && ~isempty(fit_storage{ii}.sigma2_A)
        Z_stack(:,:,ki) = abs(ec_storage{ii}.A - fit_storage{ii}.mu0_A) ...
                          ./ sqrt(fit_storage{ii}.sigma2_A);
    end
end

R_A_group = mean(R_stack, 3, 'omitnan');
% Averaged on the Z scale, not on Z^2 — Z is the interpretable unit and a
% single subject with an extreme value cannot dominate it as readily.
Z_A_group = mean(Z_stack, 3, 'omitnan');

R_mean_offdiag = mean(R_A_group(offdiag_mask), 'omitnan');
R_mean_masked  = mean(R_A_group(mask_c),       'omitnan');
snr_mean_offdiag = mean(Z_A_group(offdiag_mask), 'omitnan');
snr_mean_masked  = mean(Z_A_group(mask_c),       'omitnan');

% Self-connection means over the DIAGONAL group set (idx_group_d, from the
% diagonal ICC_c block), averaged exactly as above: per connection across
% subjects, then across connections.
n_grp_d = numel(idx_group_d);
R_stack_d = nan(N, N, max(n_grp_d,1));
Z_stack_d = nan(N, N, max(n_grp_d,1));
for ki = 1:n_grp_d
    ii = idx_group_d(ki);
    if isfield(fit_storage{ii}, 'R_A') && ~isempty(fit_storage{ii}.R_A)
        R_stack_d(:,:,ki) = fit_storage{ii}.R_A;
    end
    if ~isempty(ec_storage{ii}) && isfield(ec_storage{ii}, 'A') && ...
            isfield(fit_storage{ii}, 'sigma2_A') && ~isempty(fit_storage{ii}.sigma2_A)
        Z_stack_d(:,:,ki) = abs(ec_storage{ii}.A - fit_storage{ii}.mu0_A) ...
                            ./ sqrt(fit_storage{ii}.sigma2_A);
    end
end
R_A_group_d = mean(R_stack_d, 3, 'omitnan');
Z_A_group_d = mean(Z_stack_d, 3, 'omitnan');
R_mean_diag   = mean(R_A_group_d(diag_idx), 'omitnan');
snr_mean_diag = mean(Z_A_group_d(diag_idx), 'omitnan');

%% --- EC vs FC informational gain -------------

ec_vs_fc = struct();

%% --- D: FC-derived diagnostics ---------------------------------------
% FC is a correlation over the same timeseries rDCM was fitted to, computed in
% bcx_pipeline Section 6b. It answers three questions nothing else here can:
%
%   D.1  corr(EC, FC). At this obs/param ratio the EC estimates are heavily
%        shrunk toward the ridge prior. If that correlation approaches 1, rDCM
%        has returned a linear transform of the covariance structure and the
%        "effective" in effective connectivity is doing no work. One number
%        that says whether the whole enterprise adds anything over FC.
%   D.2  FC quality vs EC reliability. The hard gates cannot tell an upstream
%        data problem from an inversion problem — both look like a bad fit. FC
%        is an orthogonal signal: degraded FC AND degraded EC points upstream
%        (motion, coverage, preprocessing); normal FC with degraded EC points
%        at the inversion.
%   D.3  Split-half FC reliability on the SAME halves as EC, so "this EC
%        reliability is low" has a reference point. NOTE that FC reliability has the same
%        mismatched-pair null problem as EC — pairing two subjects' FC halves
%        also shares the parcellation — so it is null-referenced too. A raw
%        EC-minus-FC difference would be a difference between two
%        floor-inflated numbers.

ec_vs_fc.ec_fc_corr        = nan(N_subs, 1);   % directed off-diagonal
ec_vs_fc.ec_fc_corr_sym    = nan(N_subs, 1);   % symmetrised EC vs FC
ec_vs_fc.fc_icc_s          = nan(N_subs, 1);
ec_vs_fc.fc_null_mean      = nan(N_subs, 1);
ec_vs_fc.fc_null_pctile    = nan(N_subs, 1);
ec_vs_fc.fc_cc             = nan(N_subs, 1);
ec_vs_fc.fc_icc_c          = nan(N, N);
ec_vs_fc.ec_fc_corr_mean   = NaN;
ec_vs_fc.ec_fc_corr_sym_mean = NaN;
ec_vs_fc.fc_cc_mean        = NaN;
ec_vs_fc.ec_reliability_cost = NaN;
ec_vs_fc.fc_available      = false;

fc_mean_abs     = nan(N_subs, 1);
fc_quality_flag = false(N_subs, 1);

has_fc = false(N_subs, 1);
if ~isempty(fc_storage)
    for i = 1:min(N_subs, numel(fc_storage))
        f = fc_storage{i};
        has_fc(i) = ~isempty(f) && isstruct(f) && isfield(f, 'FC') && ...
                    isequal(size(f.FC), [N N]);
    end
end

if any(has_fc)
    ec_vs_fc.fc_available = true;

    % --- D.1 + FC quality --------------------------------------------
    for i = find(has_fc)'
        F = fc_storage{i}.FC;
        fo = F(offdiag_mask);
        fc_mean_abs(i) = mean(abs(fo), 'omitnan');

        if ~isempty(ec_storage{i}) && isfield(ec_storage{i}, 'A')
            A = ec_storage{i}.A;
            ao = A(offdiag_mask);
            ok = isfinite(ao) & isfinite(fo);
            if sum(ok) >= 3
                cm = corrcoef(ao(ok), fo(ok));
                ec_vs_fc.ec_fc_corr(i) = cm(1,2);
            end
            % Symmetrised EC. FC is symmetric by construction, so the
            % ANTIsymmetric part of EC is orthogonal to it identically —
            % correlating it would return 0 by arithmetic, not by finding.
            % The symmetric part is where the two can actually agree, and its
            % correlation is the honest "how much of EC is FC" figure.
            As = (A + A')/2;
            aso = As(offdiag_mask);
            ok = isfinite(aso) & isfinite(fo);
            if sum(ok) >= 3
                cm = corrcoef(aso(ok), fo(ok));
                ec_vs_fc.ec_fc_corr_sym(i) = cm(1,2);
            end
        end
    end

    % --- D.3 split-half FC reliability, null-referenced ---------------
    has_fc_halves = false(N_subs, 1);
    F1 = cell(1, N_subs); F2 = cell(1, N_subs);
    for i = find(has_fc)'
        f = fc_storage{i};
        if isfield(f,'FC1') && isfield(f,'FC2') && ...
                isequal(size(f.FC1),[N N]) && isequal(size(f.FC2),[N N])
            F1{i} = f.FC1; F2{i} = f.FC2; has_fc_halves(i) = true;
        end
    end

    if any(has_fc_halves)
        % FC is masked to the off-diagonal only — it has no self-connection
        % counterpart, since FC's diagonal is 1 by construction.
        fc_mask = cell(N_subs, 1);
        for i = find(has_fc_halves)', fc_mask{i} = offdiag_mask; end

        for i = find(has_fc_halves)'
            ec_vs_fc.fc_icc_s(i) = icc_sb(F1{i}(offdiag_mask), F2{i}(offdiag_mask));
        end
        [fnm, ~, fnp, fcc] = mismatch_null(F1, F2, fc_mask, ...
                                           ec_vs_fc.fc_icc_s, has_fc_halves);
        ec_vs_fc.fc_null_mean   = fnm;
        ec_vs_fc.fc_null_pctile = fnp;
        ec_vs_fc.fc_cc          = fcc;

        % Per-connection FC reliability, over the same group set as ICC_c
        if n_grp >= 3
            g1 = nan(n_grp, N*N); g2 = nan(n_grp, N*N);
            for ki = 1:n_grp
                ii = idx_group(ki);
                if has_fc_halves(ii)
                    g1(ki,:) = F1{ii}(:)'; g2(ki,:) = F2{ii}(:)';
                end
            end
            for c = find(offdiag_mask(:))'
                ok = isfinite(g1(:,c)) & isfinite(g2(:,c));
                if sum(ok) < 3, continue; end
                ec_vs_fc.fc_icc_c(c) = icc_sb(g1(ok,c), g2(ok,c));
            end
        end
    end

    % --- Group means over the off-diagonal group set (tier >= 2) -------
    gset = include_group_offdiag & has_fc;
    ec_vs_fc.ec_fc_corr_mean     = icc_fisher_mean(ec_vs_fc.ec_fc_corr(gset));
    ec_vs_fc.ec_fc_corr_sym_mean = icc_fisher_mean(ec_vs_fc.ec_fc_corr_sym(gset));
    ec_vs_fc.fc_cc_mean          = mean(ec_vs_fc.fc_cc(gset), 'omitnan');

    % Reliability cost, CHANCE-CORRECTED on both sides. Differencing the raw
    % ICCs would subtract one floor-inflated number from another and the two
    % floors are not equal.
    ec_vs_fc.ec_reliability_cost = ec_vs_fc.fc_cc_mean - ...
                                   mean(cc_offdiag(gset), 'omitnan');

    % --- D.2 FC quality flag ------------------------------------------
    % Robust z on mean |FC|, low tail, against the same reference set the
    % other advisories use. Degraded FC means the timeseries themselves are
    % poor, whatever rDCM then did with them.
    refq = ref_set & has_fc & isfinite(fc_mean_abs);
    if sum(refq) >= 4
        cq = median(fc_mean_abs(refq));
        sq = 1.4826 * mad(fc_mean_abs(refq), 1);
        if sq > 0
            fc_quality_flag = (fc_mean_abs - cq) / sq < -outlier_z;
        end
    end
    fc_quality_flag(~has_fc) = false;
    fc_quality_flag(isnan(fc_quality_flag)) = false;
end

% --- Directionality: paired t-test per connection pair, FDR-BH -------

ec_vs_fc.direction_pvals_unmasked = [];
ec_vs_fc.direction_pvals_masked = [];
ec_vs_fc.direction_pct_sig_unmasked = NaN;
ec_vs_fc.direction_pct_sig_masked = NaN;
ec_vs_fc.directionality_nontrivial = false;

if n_grp >= 5
    mean_A_sub = nan(N, N, n_grp);
    for ki = 1:n_grp
        ii = idx_group(ki);
        if ~isempty(ec_storage{ii}) && isfield(ec_storage{ii}, 'A')
            mean_A_sub(:,:,ki) = ec_storage{ii}.A;
        end
    end

    [ri, ci] = find(triu(true(N), 1));
    n_pairs_total = numel(ri);
    pvals_unmasked = nan(n_pairs_total, 1);

    for pi = 1:n_pairs_total
        a_fwd = squeeze(mean_A_sub(ri(pi), ci(pi), :));
        a_rev = squeeze(mean_A_sub(ci(pi), ri(pi), :));
        d = a_fwd - a_rev;
        d = d(isfinite(d));
        if numel(d) >= 5 && std(d) > 0
            pvals_unmasked(pi) = ttest_manual(d);
        end
    end

    valid_p = isfinite(pvals_unmasked);
    if any(valid_p)
        q_unmasked = fdr_bh(pvals_unmasked(valid_p));
        ec_vs_fc.direction_pvals_unmasked = pvals_unmasked(valid_p);
        ec_vs_fc.direction_pct_sig_unmasked = 100 * sum(q_unmasked < 0.05) / sum(valid_p);
    end

    in_mask = mask_c(sub2ind([N,N], ri, ci)) | mask_c(sub2ind([N,N], ci, ri));
    pvals_masked = pvals_unmasked(in_mask);
    valid_pm = isfinite(pvals_masked);
    if any(valid_pm)
        q_masked = fdr_bh(pvals_masked(valid_pm));
        ec_vs_fc.direction_pvals_masked = pvals_masked(valid_pm);
        ec_vs_fc.direction_pct_sig_masked = 100 * sum(q_masked < 0.05) / sum(valid_pm);
    end

    ec_vs_fc.directionality_nontrivial = ec_vs_fc.direction_pct_sig_masked > 0;
end

% --- Question 3: Is the EC matrix meaningfully asymmetric? -----------
% Pearson correlation between upper and lower triangles per subject: each
% connection (i,j) above the diagonal is paired with its mirror (j,i), read
% from A' at the same position, so a symmetric matrix gives r = 1 and an
% antisymmetric one r = -1. (Indexing A with tril(..,-1) would list the lower
% triangle in a different order from triu(..,1), not as mirror pairs.)
% Low mean r across subjects → asymmetry is consistent (FC would miss it).
% Subjects: valid (Stage 3: not hard-gated and a finite cc_offdiag), so tier 1
% is included and a session too short to split is not; Question 1 above uses
% the off-diagonal group set (tier_offdiag >= 2) instead.

uplo_corr = nan(N_subs, 1);
uplo_corr_masked = nan(N_subs, 1);
upper_idx = triu(true(N), 1);
for i = 1:N_subs
    if ~valid(i) || isempty(ec_storage{i}), continue; end
    A_i = ec_storage{i}.A;
    lower_full = A_i'; % transpose to align (j,i) with (i,j) positions
    upper = A_i(upper_idx);
    lower = lower_full(upper_idx);
    r_mat = corrcoef(upper, lower);
    if ~any(isnan(r_mat(:))), uplo_corr(i) = r_mat(1,2); end

    if ~isempty(mask_offdiag_s{i})
        m = mask_offdiag_s{i};
        upper_m = A_i(upper_idx & m);
        lower_m = lower_full(upper_idx & m);
        if numel(upper_m) >= 5
            r_mat_m = corrcoef(upper_m, lower_m);
            if ~any(isnan(r_mat_m(:))), uplo_corr_masked(i) = r_mat_m(1,2); end
        end
    end
end
ec_vs_fc.uppertri_lowertri_corr = uplo_corr;
ec_vs_fc.uppertri_lowertri_corr_masked = uplo_corr_masked;
ec_vs_fc.symmetry_mean_r = mean(uplo_corr(valid), 'omitnan');
ec_vs_fc.symmetry_mean_r_masked = mean(uplo_corr_masked(valid), 'omitnan');
% Meaningful asymmetry if mean upper/lower r is substantially below 1
% and directionality_nontrivial confirmed
ec_vs_fc.asymmetry_informative = ...
    ec_vs_fc.directionality_nontrivial && ...
    (ec_vs_fc.symmetry_mean_r < 0.90);

% --- Overall recommendation ------------------------------------------
n_yes = double(ec_vs_fc.directionality_nontrivial) + ...
    double(ec_vs_fc.asymmetry_informative);
ec_vs_fc.n_yes = n_yes;
ec_vs_fc.n_questions = 2;
ec_vs_fc.ec_preferred = (n_yes >= 2);

%% --- Summary counts --------------------------------------------------

N_fail       = sum(subject_tier == 0);   % tier 0: hard-gated OR a partition unscorable
% Counts are reported per partition. subject_tier (the stricter of the two) is
% summarised as well, for the combined-analysis case; those pooled counts are
% still printed as a summary (manifest, QC report).
N_fail_p       = [sum(tier_offdiag == 0),  sum(tier_diag == 0)];
N_unreliable_p = [sum(tier_offdiag == 1),  sum(tier_diag == 1)];
N_marginal_p   = [sum(tier_offdiag == 2),  sum(tier_diag == 2)];
N_pass_p       = [sum(tier_offdiag == 3),  sum(tier_diag == 3)];

N_unreliable = sum(subject_tier == 1);
N_marginal   = sum(subject_tier == 2);
N_pass       = sum(subject_tier == 3);
prop_usable  = (N_pass + N_marginal) / N_subs;

%% --- Package output --------------------------------------------------

qc.include_all                 = include_all;
qc.include_group_offdiag       = include_group_offdiag;
qc.include_individual_offdiag  = include_individual_offdiag;
qc.include_group_diag          = include_group_diag;
qc.include_individual_diag     = include_individual_diag;

qc.icc_s_summary = icc_s_summary;

qc.tier_offdiag      = tier_offdiag;
qc.tier_diag         = tier_diag;
qc.subject_tier      = subject_tier;   % min of the two — combined analysis only
qc.hard_gate_flag    = hard_gate_flag;
qc.hard_gate_type    = hard_gate_type;
qc.exclusion_reason  = exclusion_reason;
qc.fail_reason       = fail_reason;
qc.below_chance      = below_chance;
qc.ref_set           = ref_set;

qc.N_pass_partition       = N_pass_p;        % [offdiag diag]
qc.N_marginal_partition   = N_marginal_p;
qc.N_unreliable_partition = N_unreliable_p;
qc.N_fail_partition       = N_fail_p;

qc.mask_n_median = round(n_mask_median);

qc.icc_s_offdiag = icc_s_offdiag;
qc.icc_s_diag = icc_s_diag;
qc.icc_s_offdiag_masked = icc_s_offdiag_masked;
qc.icc_s_diag_masked = icc_s_diag_masked;

% Mismatched-pair null, per partition. Every ICC above is uninterpretable
% without these — see the null block.
qc.null_offdiag_mean   = null_offdiag_mean;
qc.null_offdiag_sd     = null_offdiag_sd;
qc.null_offdiag_pctile = null_offdiag_pctile;
qc.cc_offdiag          = cc_offdiag;   % (ICC - null)/(1 - null)
qc.null_diag_mean      = null_diag_mean;
qc.null_diag_sd        = null_diag_sd;
qc.null_diag_pctile    = null_diag_pctile;
qc.cc_diag             = cc_diag;

% cc rank within cohort (1 = most reliable) and null-percentile saturation.
% cc ranks subjects when the percentile is pinned at the ceiling; the
% saturation flags tell the report when that has happened. See the cc-rank
% block above.
qc.cc_offdiag_rank          = cc_offdiag_rank;
qc.cc_diag_rank             = cc_diag_rank;
qc.n_cc_scorable_offdiag    = n_cc_scorable_offdiag;
qc.n_cc_scorable_diag       = n_cc_scorable_diag;
qc.null_offdiag_saturated    = null_offdiag_saturated;
qc.null_offdiag_ceiling_frac = null_offdiag_ceiling_frac;
qc.null_diag_saturated       = null_diag_saturated;
qc.null_diag_ceiling_frac    = null_diag_ceiling_frac;
qc.pearson_r = pearson_r;
qc.pearson_r_masked = pearson_r_masked;
qc.bias_index = bias_index;
qc.mask_offdiag_s = mask_offdiag_s;
qc.mask_diag_s = mask_diag_s;
qc.outlier_flag = outlier_flag;
qc.outlier_z_score = outlier_z_score;
qc.icc_c_mean_offdiag_no_outlier = icc_c_mean_offdiag_no_outlier;

qc.icc_c            = icc_c;
qc.icc_c_null       = icc_c_null;
qc.icc_c_tier       = icc_c_tier_mat;
qc.icc_c_mean_offdiag   = icc_c_mean_offdiag;
qc.icc_c_diag = icc_c_diag;
qc.icc_c_mean_diag = icc_c_mean_diag;
qc.icc_c_mean_masked = icc_c_mean_masked;
qc.mask_c  = mask_c;
qc.mean_A_group     = mean_A_group;

qc.cosine_sim = cosine_sim;
qc.logF       = logF;

qc.adv_logF          = adv_logF;
qc.adv_reliability   = adv_reliability;
qc.adv_bias          = adv_bias;
qc.adv_ec_outlier    = adv_ec_outlier;
qc.adv_crossnet      = adv_crossnet;   % placeholder; set by orchestrator
qc.n_advisories      = n_advisories;
qc.review_recommended = review_recommended;

qc.R_A_group       = R_A_group;
qc.Z_A_group       = Z_A_group;
qc.R_mean_offdiag  = R_mean_offdiag;
qc.R_mean_masked   = R_mean_masked;
qc.R_mean_diag     = R_mean_diag;
qc.snr_mean_offdiag    = snr_mean_offdiag;
qc.snr_mean_masked     = snr_mean_masked;
qc.snr_mean_diag       = snr_mean_diag;

qc.ec_vs_fc        = ec_vs_fc;
qc.fc_mean_abs     = fc_mean_abs;
qc.fc_quality_flag = fc_quality_flag;

qc.N_subs        = N_subs;
qc.N_pass        = N_pass;         % Tier 3
qc.N_marginal    = N_marginal;     % Tier 2
qc.N_unreliable  = N_unreliable;   % Tier 1
qc.N_fail        = N_fail;         % subject_tier 0 (hard-gated or unscorable)
qc.prop_usable   = prop_usable;

% Recorded for provenance even though it is not a user setting — a manifest
% from an older run should still say which criterion produced its mask.
qc.params_used.mask_criterion = 'KL mean-shift term, ranks as |mu - mu0|';
qc.params_used.mask_source    = 'leave-one-out group mean (never the subject''s own)';
qc.params_used.mask_method = mask_method;
qc.params_used.mask_k = mask_k;
qc.params_used.mask_p = mask_p;
qc.params_used.mask_min_connections = mask_min_conn;
qc.params_used.tier_rule = ['null-referenced per partition: Tier 1 <= 50th pct, ' ...
                            'Tier 3 >= 95th pct of the mismatched-pair null'];
qc.params_used.outlier_z = outlier_z;
qc.params_used.icc_c_fail                    = icc_c_fail;
qc.params_used.icc_c_pass                    = icc_c_pass;
qc.params_used.bias_threshold                = bias_thr;
qc.params_used.adv_d_pca_variance            = adv_d_pca_var;
qc.params_used.adv_d_alpha                   = adv_d_alpha;

end % main function

%% ====================================================================
%  Local helpers
%% ====================================================================

function v = get_param(s, field, default)
if isfield(s, field) && ~isempty(s.(field))
    v = s.(field);
else
    v = default;
end
end

% --------------------------------------------------------------------------
function [nmean, nsd, npctile, cc, na] = mismatch_null(H1, H2, mask_s, icc_matched, has_pair)
% Mismatched-pair null for a split-half ICC partition.
%
% For each subject i, ICC is recomputed pairing i's FIRST half with every OTHER
% subject's SECOND half, and i's second with every other's first — 2(N-1)
% pairings. Subject i's own mask is held fixed throughout, so the only thing
% that varies is whose half it is scored against.
%
% Those pairings share the parcellation geometry, the prior, and the broad
% per-connection shrinkage pattern, but not the subject's own signal. Whatever
% they score is the floor the matched value has to clear.
%
% Returns, per subject:
%   nmean   mean of the null pairings
%   nsd     SD of the null pairings
%   npctile fraction of null pairings the matched value exceeds — the tiering
%           statistic. With a pool of N subjects each has 2(N-1) pairings, so
%           the step is 1/(2(N-1)) and a subject one pairing either side of a
%           threshold is not meaningfully distinguishable; the report prints
%           the percentile for exactly that reason. Under a pool of 11,
%           npctile >= 0.95 needs every pairing beaten (not p < 0.05).
%   cc      (matched - nmean) / (1 - nmean), chance-corrected, kappa-like:
%           0 means chance, 1 means perfect. Comparable across partitions and
%           ROI sets in a way the raw ICC is not.
% and the pool size na (subjects with both halves and a mask; 0 or fewer
% than 3 means no null was formed).

N_subs  = numel(H1);
nmean   = nan(N_subs, 1);
nsd     = nan(N_subs, 1);
npctile = nan(N_subs, 1);
cc      = nan(N_subs, 1);

idx = find(has_pair(:)' & ~cellfun(@isempty, mask_s(:)') & ...
           ~cellfun(@isempty, H1(:)') & ~cellfun(@isempty, H2(:)'));
na  = numel(idx);
if na < 3, return; end     % too few subjects to form a null

for a = 1:na
    i = idx(a);
    m  = mask_s{i};
    v1 = H1{i}(m);
    v2 = H2{i}(m);

    r = nan(1, 2*(na-1));
    k = 0;
    for b = 1:na
        if b == a, continue; end
        j = idx(b);
        k = k + 1; r(k) = icc_sb(v1, H2{j}(m));
        k = k + 1; r(k) = icc_sb(v2, H1{j}(m));
    end
    r = r(isfinite(r));
    if isempty(r), continue; end

    nmean(i)             = mean(r);
    nsd(i)               = std(r);
    if isfinite(icc_matched(i))
        npctile(i) = mean(icc_matched(i) > r);
        if nmean(i) < 1
            cc(i) = (icc_matched(i) - nmean(i)) / (1 - nmean(i));
        end
    end
end
end

% --------------------------------------------------------------------------
function warn_small_pool(params, partition, na)
% Log once (per partition and ROI set, i.e. per call of this file) when the
% mismatched-pair null pool is too small for the 95th percentile to read as
% p < 0.05. Logging only: no value depends on it.
if na >= 3 && na < 11
    bcx_log(params, 1, ['  WARNING [qc]: %s null pool is %d subjects (%d pairings each, ' ...
        'percentile step %.3f). Under 11, pctile >= 0.95 (Tier 3) means the ' ...
        'halves beat EVERY stranger pairing, not p < 0.05.\n'], ...
        partition, na, 2*(na-1), 1/(2*(na-1)));
end
end

% --------------------------------------------------------------------------
function tier = tier_from_null(npctile, icc_matched, hard_gate_flag)
% Tier from the mismatched-pair null. See TIERING in the preamble.
%   0 hard-gated, or this partition has no estimate (NaN ICC or percentile,
%     or a null pool under 3) — the latter is not a hard gate: see Stage 2
%   1 <= 50th percentile of its own null  — no better than a stranger's half
%   2 above the null median, p >= 0.05
%   3 >= 95th percentile                  — significantly above chance

tier = zeros(numel(npctile), 1);
for i = 1:numel(npctile)
    if hard_gate_flag(i) || isnan(icc_matched(i)) || isnan(npctile(i))
        tier(i) = 0;
    elseif npctile(i) <= 0.50
        tier(i) = 1;
    elseif npctile(i) < 0.95
        tier(i) = 2;
    else
        tier(i) = 3;
    end
end
end

% --------------------------------------------------------------------------
function rnk = local_rank_desc(x)
% Descending rank of the finite entries of x: 1 = largest value, so for cc the
% most reliable subject is rank 1. Non-finite entries stay NaN and are not
% counted. Ties are broken by sort order — cc is continuous, so exact ties do
% not occur in practice.
rnk = nan(size(x));
fin = find(isfinite(x));
if isempty(fin), return; end
[~, ord] = sort(x(fin), 'descend');
rr = zeros(numel(fin), 1);
rr(ord) = 1:numel(fin);
rnk(fin) = rr;
end

% --------------------------------------------------------------------------
function [saturated, ceiling_frac] = local_saturation(npctile, frac_thresh)
% Detect a saturated percentile column. A subject is "at the ceiling" when its
% matched value beats all but at most one of its null pairings — the top bin the
% percentile can resolve. With na scorable subjects each has 2(na-1) pairings,
% so that bin is npctile >= 1 - 1/(2(na-1)). When the fraction of scorable
% subjects sitting in it reaches frac_thresh the percentile can no longer order
% the cohort's upper group, and the caller announces it. Returns false / NaN
% when there are too few scorable subjects to form a null.
saturated    = false;
ceiling_frac = NaN;
valid = isfinite(npctile);
na = sum(valid);
if na < 3, return; end
n_pair = 2 * (na - 1);
ceiling_cut = 1 - 1/n_pair;
ceiling_frac = mean(npctile(valid) >= ceiling_cut);
saturated = ceiling_frac >= frac_thresh;
end

% --------------------------------------------------------------------------
function r = icc_sb_cols(V1, V2)
%{
Spearman-Brown-corrected ICC(3,1) computed COLUMNWISE, for [n x C] inputs.

Same arithmetic as icc31/icc_sb, vectorised over columns so a permutation null
over ~17k connections costs array operations rather than 17k function calls.
Callers must pass columns with no non-finite entries (icc_sb's per-call
finite-filtering has no columnwise equivalent — a column with a NaN returns
NaN here rather than being silently computed on a subset).

Not covered by a test (it is a local function, so a test cannot call it); a
one-off scratch comparison on 500 random sets agreed with icc_sb to about
3e-15. If the two ever disagree, icc_sb is the reference.
%}
n = size(V1, 1); k = 2;
sm = (V1 + V2) / 2;                        % subject means  [n x C]
gm = mean(sm, 1);                          % grand means    [1 x C]
SSb = k * sum((sm - gm).^2, 1);
SSw = sum((V1 - sm).^2, 1) + sum((V2 - sm).^2, 1);
SSr = n * ((mean(V1,1) - gm).^2 + (mean(V2,1) - gm).^2);
SSe = SSw - SSr;
MSb = SSb / (n - 1);
MSe = SSe / ((n - 1) * (k - 1));
den = MSb + (k - 1) * MSe;
raw = (MSb - MSe) ./ den;
raw(den < eps) = NaN;
r = 2 * raw ./ (1 + raw);
end

% --------------------------------------------------------------------------
function icc = icc_sb(v1, v2)
% ICC(3,1) with Spearman-Brown split-half correction.
v1 = v1(:); v2 = v2(:);
ok = isfinite(v1) & isfinite(v2);
v1 = v1(ok); v2 = v2(ok);
if numel(v1) < 3
    icc = NaN; return
end
raw = icc31(v1, v2);
if isnan(raw)
    icc = NaN;
else
    icc = 2 * raw / (1 + raw);
end
end

% --------------------------------------------------------------------------
function icc = icc31(v1, v2)
% ICC(3,1) — two-way mixed effects, consistency, single measures.
% Shrout & Fleiss (1979).
n = numel(v1); k = 2;
Y = [v1(:), v2(:)];
grand_mean   = mean(Y(:));
subject_means = mean(Y, 2);
rater_means   = mean(Y, 1);
SSb = k * sum((subject_means - grand_mean).^2);
SSw = sum(sum((Y - subject_means).^2));
SSr = n * sum((rater_means - grand_mean).^2);
SSe = SSw - SSr;
MSb = SSb / (n - 1);
MSe = SSe / ((n-1) * (k-1));
denom = MSb + (k-1) * MSe;
if denom < eps
    icc = NaN;
else
    icc = (MSb - MSe) / denom;
end
end

% --------------------------------------------------------------------------
function m = icc_fisher_mean(vals)
% Fisher-z averaging for ICC/correlation-like values. Prevents bias from
% skewed distributions near the [-1,1] boundaries when taking a mean
% across many connection-wise (or subject-wise) coefficients.
vals = vals(:);
vals = vals(isfinite(vals));
if isempty(vals)
    m = NaN;
    return;
end
vals = min(max(vals, -0.999999), 0.999999); % avoid atanh(+-1) = Inf
z = atanh(vals);
m = tanh(mean(z));
end

% --------------------------------------------------------------------------
function p = ttest_manual(d)
% One-sample t-test (d vs 0), two-tailed, no Statistics Toolbox dependency.
d = d(:); d = d(isfinite(d));
n = numel(d);
if n < 2, p = NaN; return; end
m = mean(d); s = std(d);
if s == 0, p = NaN; return; end
t = m / (s / sqrt(n));
df = n - 1;
p = betainc(df / (df + t^2), df/2, 0.5); % base MATLAB, no toolbox needed
end

% --------------------------------------------------------------------------
function q = fdr_bh(p)
% Benjamini-Hochberg FDR correction.
p = p(:);
n = numel(p);
[p_sorted, idx] = sort(p);
q_sorted = p_sorted .* n ./ (1:n)';
q_sorted = min(q_sorted, 1);
for i = n-1:-1:1
    q_sorted(i) = min(q_sorted(i), q_sorted(i+1));
end
q = nan(n, 1);
q(idx) = q_sorted;
end

% --------------------------------------------------------------------------
function klm = kl_mean_term(mu, mu0, sigma20)
% Mean-shift component of KL(posterior||prior), per connection:
%
%     KL_mean = 1/2 (mu - mu0)^2 / sigma0^2
%
% Depends only on the posterior mean and the two PRIOR quantities, all of which
% are cheap, correctly oriented, and constant within a partition (so within a
% partition this ranks identically to |mu - mu0|). bcx_rdcm_run_single also stores
% this as fit_out.KL_mean_A, but the mask deliberately recomputes it rather than
% reading the cache — see the validation block at the top of this file.
klm = 0.5 * (mu - mu0).^2 ./ sigma20;
klm(~isfinite(klm)) = NaN;
end

% --------------------------------------------------------------------------
function mask = make_sel_mask(rank_stat, region_mask, method, k, p, min_conn)
% Builds a logical mask selecting the best-determined connections within
% region_mask (e.g. offdiag_mask, diag_idx, or true(N)), ranked by rank_stat
% (higher = better determined). The criterion is chosen by the caller; see
% MASK CRITERION in the preamble.
vals = rank_stat(region_mask);
n = numel(vals);
mask = false(size(rank_stat));
if n == 0, return; end
switch lower(method)
    case 'top_k'
        k_use = min(k, n);
        [~, ord] = sort(vals, 'descend');
        ord = ord(isfinite(vals(ord)));
        k_use = min(k_use, numel(ord));
    case 'top_quartile'
        thr = quantile(vals(isfinite(vals)), p);
        region_idx = find(region_mask);
        keep = vals >= thr & isfinite(vals);
        mask(region_idx(keep)) = true;
        if sum(mask(:)) < min_conn
            [~, ord] = sort(vals, 'descend');
            ord = ord(isfinite(vals(ord)));
            k_use = min(min_conn, numel(ord));
            mask(:) = false;
            mask(region_idx(ord(1:k_use))) = true;
        end
        return;
    otherwise
        warning('bcx_rdcm_qc_group:unknownMaskMethod', ...
        'Unknown mask_method "%s". Using top_k.', method);
        k_use = min(k, n);
        [~, ord] = sort(vals, 'descend');
        ord = ord(isfinite(vals(ord)));
        k_use = min(k_use, numel(ord));
    end
    region_idx = find(region_mask);
    mask(region_idx(ord(1:k_use))) = true;
    if sum(mask(:)) < min_conn && numel(ord) >= min_conn
        mask(:) = false;
        mask(region_idx(ord(1:min_conn))) = true;
    end
end

% NOTE: an earlier version sized the mask from an obs/param budget,
% floor(N_TRs_half / ratio), capped at N_ROIs^2. That rule was built on the
% premise that rDCM fits one regression with N_ROIs^2 parameters. It does not:
% tapas_rdcm_ridge fits N_ROIs independent regressions, each with N_ROIs
% parameters, so the budget it computed was not the relevant one. It also
% silently overrode mask_k. The mask size now comes from mask_method with
% mask_k / mask_p directly.

% --------------------------------------------------------------------------
function x = chi2_approx(k, p)
% Approximate chi2 inverse CDF (Wilson-Hilferty method).
% Avoids Statistics Toolbox dependency.
% k: degrees of freedom; p: cumulative probability (e.g. 0.975)
% Standard normal quantile via rational approximation (Abramowitz & Stegun)
z = normal_inv(p);
h = 1 - 2/(9*k);
x = k * (h + z * sqrt(2/(9*k)))^3;
x = max(x, 0);
end

function z = normal_inv(p)
% Rational approximation to the standard normal inverse CDF.
% Abramowitz & Stegun 26.2.23
if p <= 0 || p >= 1, z = Inf * sign(p - 0.5); return; end
q = min(p, 1-p);
t = sqrt(-2 * log(q));
c = [2.515517, 0.802853, 0.010328];
d = [1.432788, 0.189269, 0.001308];
z = t - (c(1) + c(2)*t + c(3)*t^2) / (1 + d(1)*t + d(2)*t^2 + d(3)*t^3);
if p < 0.5, z = -z; end
end
