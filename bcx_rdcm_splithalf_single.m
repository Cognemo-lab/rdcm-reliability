function sh = bcx_rdcm_splithalf_single(Y, params)
%% Preamble
%{
Estimates the two split halves of a single subject's BOLD timeseries for
the split-half reliability analysis:

(1) Splits the timeseries into two contiguous halves (bcx_split_halves)
(2) Runs rDCM independently on each half (bcx_rdcm_run_single)
(3) Returns the two EC matrices, A1 and A2; the halves' fit structs are
    not kept

No reliability measure is computed here: all of them are computed
downstream in bcx_rdcm_qc_group, which has the whole subject pool.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
Y      := struct  Subject BOLD data (see bcx_rdcm_run_single for field list).

params := struct  Pipeline params struct. Relevant subfields:
           .rdcm.est_method       scalar  (default: 1)
           .splithalf.min_timepoints scalar (default: 50)
           .splithalf.exclude_diagonal logical (default: false); reserved,
                                  has no effect in 0.1.0 (only echoed
                                  to sh.exclude_diagonal)
           .verbose               integer (default: 2)
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
sh := struct with fields:

Raw EC matrices:
  .A1          [N_ROIs x N_ROIs]  EC matrix from first half
  .A2          [N_ROIs x N_ROIs]  EC matrix from second half

Metadata:
  .N_TRs_half  scalar
  .N_ROIs      scalar
  .exclude_diagonal  logical  echo of the reserved setting; read by nothing
  .subj        char
  .warning     char

A session too short to split (half shorter than min_timepoints) raises
bcx_split_halves:tooShort; bcx_pipeline catches it and stores a failure
struct without A1/A2.

NOTE: All reliability metrics (ICC(3,1) with the Spearman-Brown step-up,
Pearson r, the mismatched-pair nulls) are computed in bcx_rdcm_qc_group,
which has access to the full subject pool those need.
%}

%% --- Defaults -------------------------------------------------------

if ~isfield(params, 'rdcm'),           params.rdcm = struct(); end
if ~isfield(params.rdcm, 'est_method'),params.rdcm.est_method = 1; end
if ~isfield(params, 'splithalf'),      params.splithalf = struct(); end
if ~isfield(params.splithalf, 'min_timepoints')
    params.splithalf.min_timepoints = 50;
end
if ~isfield(params.splithalf, 'exclude_diagonal')
    params.splithalf.exclude_diagonal = false;
end
if ~isfield(params, 'verbose'), params.verbose = 2; end

sh           = struct();
sh.subj      = Y.subj;
sh.N_ROIs    = size(Y.y, 2);
sh.exclude_diagonal = params.splithalf.exclude_diagonal;
sh.warning   = '';

%% --- Split the Timeseries -------------------------------------------
% Shared with bcx_fc_single so that A1/A2 and FC1/FC2 are computed on
% exactly the same timepoints. bcx_split_halves returns the odd-TR
% message rather than raising it; the warning is issued here so the
% identifier and behaviour callers see are unchanged.

[Y1, Y2, N_half, warn_msg] = bcx_split_halves(Y, params);

sh.N_TRs_half = N_half;

if ~isempty(warn_msg)
    warning('bcx_rdcm_splithalf_single:oddTRs', '%s', warn_msg);
    sh.warning = warn_msg;
end

%% --- Run rDCM on Each Half ------------------------------------------
% bcx_rdcm_run_single(Y, params) now returns (EC_out, fit_out).

if params.verbose >= 2
    fprintf('  [split-half] Subject %s — half 1 of 2...\n', Y.subj);
end
[EC1,~] = bcx_rdcm_run_single(Y1, params);

if params.verbose >= 2
    fprintf('  [split-half] Subject %s — half 2 of 2...\n', Y.subj);
end
[EC2,~] = bcx_rdcm_run_single(Y2, params);

%% --- Store Raw Outputs ----------------------------------------------

sh.A1 = EC1.A;
sh.A2 = EC2.A;

%% --- Console Summary ------------------------------------------------

if params.verbose >= 2
    fprintf(' [split-half] %s done. Both halves estimated (N_half=%d TRs).\n', ...
        Y.subj, N_half);
end

end