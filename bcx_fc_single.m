function fc = bcx_fc_single(Y, params)
%% Preamble
%{
Computes functional connectivity for a single subject's BOLD timeseries:
the full session, and each of the two split halves (when the session is long
enough to split).

FC is entirely independent of rDCM — it is a correlation over the same
timeseries the model was fitted to. It exists here for three reasons,
all of which need FC on the SAME data as the EC estimates:

(1) corr(EC, FC) per subject. At a typical fMRI obs/param ratio the EC
    estimates are heavily shrunk toward the ridge prior. If that
    correlation is near 1, rDCM has returned essentially a linear
    transform of the covariance structure and the "effective" in
    effective connectivity is doing no work.
(2) Split-half FC reliability as a benchmark for split-half EC
    reliability, on the same halves. A given EC reliability means
    something different when FC on the same halves is much higher
    rather than about the same.
(3) A GSR detector. Global signal regression forces mean off-diagonal
    FC to approximately zero and manufactures negative correlations, so
    the FC distribution says whether it was applied whatever the
    provenance block claims.

SPLIT PARITY. The halves come from bcx_split_halves, the same function
bcx_rdcm_splithalf_single uses, including its odd-length trim. Any divergence
would make the EC/FC comparison not like-for-like.

FULL SESSION IS UNTRIMMED. fc.FC is computed on all N_TRs, because the
full-session EC it is compared against (bcx_rdcm_run_single) is also fitted
on all N_TRs. Only the halves see the odd-length trim.

PEARSON ONLY. Partial correlation is ill-conditioned for a whole-brain
atlas against a single session's timepoints and is not offered.

RAW r IS STORED, NEVER FISHER-z. The transform belongs at the point of
averaging — across connections, across subjects, or before running
statistics — which happens downstream in bcx_rdcm_qc_group, matching its
existing icc_fisher_mean convention. Storing z here would make the
matrices unreadable as correlations and would silently double-transform
anything that later averaged them.

Note that z-scoring the ROI timeseries first would be a no-op for
Pearson, so it is not done.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
Y      := struct  Subject BOLD data, already subset to the ROI set.
           .y     [N_TRs x N_ROIs] timeseries
           .subj  char

params := struct  Pipeline params struct. Relevant subfields:
           .splithalf.min_timepoints scalar (default: 50)
                     Read by bcx_split_halves. A session too short to
                     split gets no half-FC (half-FC from other halves would
                     not be comparable to half-EC); its full-session FC is
                     kept.
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
fc := struct with fields:
  .FC          [N x N]  Pearson correlation, full session (untrimmed)
  .FC1         [N x N]  first half   (same split as bcx_rdcm_splithalf_single);
                        ABSENT for a session too short to split
  .FC2         [N x N]  second half; absent likewise
  .subj        char
  .N_ROIs      scalar
  .N_TRs_half  scalar   NaN for a session too short to split
  .warning     char     odd-TR trim message, or the too-short message from
                        bcx_split_halves; '' when none

The diagonal of each matrix is 1 (corrcoef's natural output), not 0.
Downstream code selects the off-diagonal explicitly rather than relying
on a zeroed diagonal.

An ROI with zero variance, or with a NaN anywhere in its column of Y.y,
yields a NaN row and column (corrcoef works pairwise on columns); the
other entries stay finite. Both are upstream data problems that
bcx_diagnose_input is responsible for catching, and both survive into
the output as NaN rather than being silently patched.
%}

%% --- Defaults -------------------------------------------------------

if ~isfield(params, 'splithalf'), params.splithalf = struct(); end

fc         = struct();
fc.subj    = Y.subj;
fc.N_ROIs  = size(Y.y, 2);
fc.warning = '';

%% --- Full-session FC -------------------------------------------------
% Untrimmed, to match the full-session EC it will be correlated against.

fc.FC = local_corr(Y.y);

%% --- Half-session FC -------------------------------------------------
% Same halves as A1/A2. See bcx_split_halves.
%
% A session too short to split keeps its full-session FC and leaves FC1/FC2
% ABSENT, as the EC side keeps the full-session EC without A1/A2
% (bcx_pipeline's split-half catch). Downstream code tests isfield(fc,'FC1'),
% and the export writes NaN half rows. Any other split error propagates.

try
    [Y1, Y2, N_half, warn_msg] = bcx_split_halves(Y, params);
catch ME
    if ~strcmp(ME.identifier, 'bcx_split_halves:tooShort'), rethrow(ME); end
    fc.N_TRs_half = NaN;
    fc.warning    = ME.message;
    return
end

fc.N_TRs_half = N_half;
fc.warning    = warn_msg;

fc.FC1 = local_corr(Y1.y);
fc.FC2 = local_corr(Y2.y);

end

% --------------------------------------------------------------------------
function R = local_corr(y)
% Pearson correlation between ROI timeseries columns.
%
% corrcoef returns a scalar rather than a 1x1 matrix for single-column
% input, which would break the [N x N] contract for a one-ROI set.
R = corrcoef(y);
if size(y, 2) == 1
    R = ones(1, 1);
end
end
