function [EC_out,fit_out] = bcx_rdcm_run_single(Y, params, A_prior)
%% Preamble
%{
Performs resting-state rDCM on a prepped BOLD data structure Y. Wraps TAPAS
(tapas_rdcm_model_specification, tapas_rdcm_estimate). Returns a clean EC
struct and a fit-metrics struct so that bcx_pipeline can store them directly
in cell_EC / cell_fit without any post-processing. bcx_rdcm_splithalf_single
calls it once per half with the same params.

TAPAS options: none are derived from params. tapas_rdcm_estimate is called
with data type 'r' (empirical) and an EMPTY options struct ([]), so filtering
and the other estimation options are TAPAS's resting-state defaults. Only
params.rdcm.est_method is passed (as TAPAS's methods argument).
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
Y        := struct  Subject BOLD data.
             .y     [T x N_ROIs] double  BOLD timeseries
             .dt    scalar               TR in seconds
             .name  {1 x N_ROIs} cell   ROI label strings
             .subj  char                 subject identifier

params   := struct  Pipeline params (subset used here):
             .rdcm.est_method scalar  1=ridge / 2=sparse   (default: 1)
                              Sparse rDCM (2) is UNTESTED in 0.1.0: the
                              TAPAS source gives its Ep.A and sN the same
                              meaning as for ridge, but no test runs it.
             .verbose         integer 0-3                  (default: 2)

A_prior  := [N_ROIs x N_ROIs] logical/double, or []  (default: [])
             Structural prior mask (DCM.a). If empty no structural prior is
             used. Self-connections (diagonal) are always forced to 1.
             UNTESTED in 0.1.0 and NOT reachable from params: no caller
             passes it (bcx_pipeline and bcx_rdcm_splithalf_single call
             this function with two arguments), so every pipeline run is
             fully connected.
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
All [N x N] matrices are target-by-source, like EC_out.A: entry (i,j) is the
connection from source j to target i.

EC_out   := struct  Effective connectivity results.
             .A      [N x N]  posterior mean EC matrix (== Ep.A)
             .Ep     struct   full TAPAS posterior means struct
             .subj   char     propagated from Y.subj
             .N_ROIs scalar

fit_out  := struct  Fit metrics and posterior summaries (16 fields).
             .cosine_sim_roi    [1 x N]  per-ROI cosine similarity of observed
                                         vs predicted signal (bcx_rdcm_cosine_sim)
             .cosine_sim_mean   scalar   mean across ROIs (NaN-safe)
             .cosine_sim_min    scalar   min across ROIs
             .cosine_sim_max    scalar   max across ROIs
             .N_ROIs_cosine_neg scalar   number of ROIs with cosine_sim < 0
             .logF_roi          [1 x N]  per-ROI negative free energy (TAPAS
                                         output.logF_r)
             .logF              scalar   output.logF / N (mean per ROI)
             .sigma2_A          [N x N]  posterior marginal variances of A
             .prior_var_A       [N x N]  prior marginal variances (== sigma20_A)
             .R_A               [N x N]  sigma2_A ./ prior_var_A, in (0,1)
             .D_A               [N x N]  mu^2 / sigma2_A (distance from ZERO)
             .KL_A              [N x N]  KL(posterior || prior), total
             .KL_var_A          [N x N]  its variance-shrinkage component
             .KL_mean_A         [N x N]  its mean-shift component
             .mu0_A             [N x N]  prior means
             .sigma20_A         [N x N]  prior variances
           R_A and D_A are NaN wherever either is non-finite.
%}

%% --- Defaults -------------------------------------------------------

if nargin < 3,  A_prior = []; end

if ~isfield(params, 'rdcm'),           params.rdcm = struct(); end
if ~isfield(params.rdcm, 'est_method'),params.rdcm.est_method = 1; end
if ~isfield(params, 'verbose'),        params.verbose = 2;     end

%% --- tapas_rdcm_estimate inputs -------------------------------------
% Empirical data ('r'); est_method is TAPAS's methods argument. The options
% struct is empty (below), so TAPAS uses its own resting-state defaults.

data_type  = 'r';                  % empirical (not simulated)
est_method = params.rdcm.est_method;

%% --- Model specification -------------------------------------------

[DCM] = tapas_rdcm_model_specification(Y, [], []);

% Apply structural prior, if provided. Untested in 0.1.0 and reachable only
% from a direct call: no pipeline caller passes A_prior.
if ~isempty(A_prior)
    DCM.a = A_prior;
    DCM.a(logical(eye(size(DCM.a)))) = 1;  % self-connections always on
end

%% --- Estimation (with timer) ----------------------------------------

if params.verbose >= 2
    fprintf('  [bcx_rdcm_run_single] Subject %s | N_ROIs=%d\n', ...
        Y.subj, size(Y.y, 2));
end

rdcm_timer = tic;

% NO need for rdcm_options when rs-fMRI mode
rdcm_options = [];

[output, ~] = tapas_rdcm_estimate(DCM, data_type, rdcm_options, est_method);
elapsed = toc(rdcm_timer);

if params.verbose >= 2
    fprintf('  [bcx_rdcm_run_single] Done (%.1fs).\n', elapsed);
end

%% --- Fit metrics ---------------------------------------------------

N_ROIs = DCM.n;
N_freqs = length(output.signal.yd_source_fft) / N_ROIs;

yd_obs  = reshape(output.signal.yd_source_fft, N_freqs, N_ROIs);
yd_pred = reshape(output.signal.yd_pred_rdcm_fft, N_freqs, N_ROIs);

% Cosine similarity
[cosine_sim_roi, cosine_sim_mean] = bcx_rdcm_cosine_sim(yd_obs, yd_pred);

% logF
logF_roi = output.logF_r;
logF_mean = output.logF/length(output.logF_r);

%% --- Posterior / prior summaries for A ------------------------------
% ORIENTATION — all four matrices below are target-by-source, matching
% output.Ep.A and bcx_connection_labels: entry (i,j) describes the
% connection from SOURCE j to TARGET i.
%
% tapas_rdcm_ridge estimates each region's INCOMING connections
% independently: for target region k it regresses Y(:,k) on the source
% signals, writes the result to ROW k of mN, and stores the posterior
% covariance as sN{k}, indexed by row k's parameter set on BOTH axes.
% tapas_rdcm_store_parameters then sets Ep.A = mN(1:nr,1:nr) with no
% transposition. So diag(sN{k})(1:nr) holds Var(A(k, 1:nr)) and belongs in
% ROW k. Writing it to column k transposes the variances relative to the
% means, which silently corrupts D_A and KL_A — and therefore the
% connection mask that bcx_rdcm_qc_group builds from them.
%
% The priors need no such care: m0(k,:) and l0(k,:) are region k's priors,
% so priors.m0(1:nr,1:nr) and priors.l0(1:nr,1:nr) are already
% target-by-source.
nr = size(output.Ep.A, 1);
mu_A = output.Ep.A;
sigma2_A = nan(nr, nr);

mu0_A     = output.priors.m0(1:nr, 1:nr);
sigma20_A = 1 ./ output.priors.l0(1:nr, 1:nr);

for k = 1:nr
    if isempty(output.sN{k}), continue; end
    d = diag(output.sN{k});
    sigma2_A(k, :) = d(1:nr)';
end

ok = isfinite(mu_A) & isfinite(mu0_A) & ...
     isfinite(sigma2_A) & isfinite(sigma20_A) & ...
     sigma2_A > 0 & sigma20_A > 0;

% KL(posterior || prior) for each connection, stored as its two exact,
% individually non-negative components:
%
%   KL = 1/2[ log(s0^2/s^2) + s^2/s0^2 - 1 ]  +  1/2 (mu - mu0)^2 / s0^2
%        \______ KL_var: variance shrinkage _/     \__ KL_mean: mean shift __/
%
% They answer different questions. KL_var asks how much the data narrowed the
% posterior — largely a property of the design matrix (source-region signal and
% collinearity), near-constant across targets. KL_mean asks how far the data
% moved the estimate away from the prior, which is what "informed by the data"
% is meant to mean. In an underdetermined resting-state fit KL_var dominates the
% sum by an order of magnitude, so the total KL is a poor ranking statistic and
% bcx_rdcm_qc_group ranks on KL_mean_A instead. Both are stored so the split is
% inspectable and KL_A = KL_var_A + KL_mean_A remains exact.
KL_var_A  = nan(nr, nr);
KL_mean_A = nan(nr, nr);

KL_var_A(ok)  = 0.5 * ( log(sigma20_A(ok) ./ sigma2_A(ok)) ...
                        + sigma2_A(ok) ./ sigma20_A(ok) - 1 );
KL_mean_A(ok) = 0.5 * (mu_A(ok) - mu0_A(ok)).^2 ./ sigma20_A(ok);

KL_A = KL_var_A + KL_mean_A;

R_A = sigma2_A ./ sigma20_A;
D_A = (mu_A .^ 2) ./ sigma2_A;

%% --- Package EC output ---------------------------------------------

EC_out.A      = output.Ep.A;
EC_out.Ep     = output.Ep;
EC_out.subj   = Y.subj;
EC_out.N_ROIs = size(Y.y, 2);

% Cosine similarity
fit_out.cosine_sim_roi = cosine_sim_roi;
fit_out.cosine_sim_mean = cosine_sim_mean;
fit_out.cosine_sim_min     = min(cosine_sim_roi,  [], 'omitnan');
fit_out.cosine_sim_max     = max(cosine_sim_roi,  [], 'omitnan');
fit_out.N_ROIs_cosine_neg  = sum(cosine_sim_roi < 0);  % count of negative-cosine ROIs

% logF
fit_out.logF_roi = logF_roi;
fit_out.logF = logF_mean;

% posterior variance and posterior-to-prior variance ratio R_ij
fit_out.sigma2_A    = sigma2_A;    % [N x N] posterior marginal variances
fit_out.prior_var_A = sigma20_A;   % [N x N] prior marginal variances
fit_out.R_A         = R_A;         % [N x N], bounded (0,1)
fit_out.D_A         = D_A;         % [N x N]
fit_out.KL_A        = KL_A;        % KL(posterior||prior), total
fit_out.KL_var_A    = KL_var_A;    % variance-shrinkage component
fit_out.KL_mean_A   = KL_mean_A;   % mean-shift component — mask ranking statistic
fit_out.mu0_A       = mu0_A;
fit_out.sigma20_A   = sigma20_A;

% Guard against zero diagonal entries in sigma2_A
fit_out.R_A(~isfinite(fit_out.D_A)) = NaN;
fit_out.D_A(~isfinite(fit_out.R_A)) = NaN;

end
