function [Y1, Y2, N_half, warn_msg] = bcx_split_halves(Y, params)
%% Preamble
%{
Splits a subject's BOLD timeseries into two contiguous halves.

SINGLE SOURCE OF TRUTH FOR THE SPLIT. Both bcx_rdcm_splithalf_single (which
estimates rDCM on each half) and bcx_fc_single (which correlates each
half) call this. If the two ever diverged — by a timepoint, by a rounding
rule, by the odd-length trim — then EC and FC half-session quantities
would come from different data and the EC/FC comparison in the QC report
would not be like-for-like. That comparison is the point of computing FC
at all, so the split lives in one place.

A trailing timepoint is dropped when N_TRs is odd, so the halves are
always equal length. Equal length matters because the two halves are
compared to each other: unequal N would give the halves different
estimation precision and bias the reliability downward.

The odd-TR message is RETURNED, not raised. This function is called twice
per subject per ROI set (once for EC, once for FC), and a warning() here
would double every odd-TR message in the log for no new information.
Callers decide how to surface it.

Note that this trims only for the SPLIT. Full-session quantities
(bcx_rdcm_run_single, fc.FC) are computed on the untrimmed timeseries.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
Y      := struct  Subject BOLD data. Fields read: .y [N_TRs x N_ROIs].
                  All other fields are carried through to Y1/Y2 unchanged.

params := struct  Pipeline params struct. Relevant subfields:
           .splithalf.min_timepoints scalar (default: 50)
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
Y1       := struct  Copy of Y with .y set to the first half
Y2       := struct  Copy of Y with .y set to the second half
N_half   := scalar  Timepoints per half (after any odd-length trim)
warn_msg := char    Non-empty when a trailing timepoint was dropped;
                    '' otherwise
---------------------------------------------------------------------------
ERRORS
---------------------------------------------------------------------------
bcx_split_halves:tooShort  when N_half < params.splithalf.min_timepoints
%}

%% --- Defaults -------------------------------------------------------

if ~isfield(params, 'splithalf'), params.splithalf = struct(); end
if ~isfield(params.splithalf, 'min_timepoints')
    params.splithalf.min_timepoints = 50;
end

warn_msg = '';

%% --- Validate and trim ----------------------------------------------

N_TRs = size(Y.y, 1);

if mod(N_TRs, 2) ~= 0
    Y.y      = Y.y(1:end-1, :);
    N_TRs    = N_TRs - 1;
    warn_msg = sprintf('Odd N_TRs: dropped last timepoint (now N=%d).', N_TRs);
end

N_half = N_TRs / 2;

if N_half < params.splithalf.min_timepoints
    error('bcx_split_halves:tooShort', ...
        ['bcx_split_halves: half-length (%d TRs) is below minimum ' ...
         '(%d TRs). Increase scan length or lower ' ...
         'params.splithalf.min_timepoints.'], ...
        N_half, params.splithalf.min_timepoints);
end

%% --- Build half-session structs --------------------------------------

Y1 = Y;  Y1.y = Y.y(1:N_half,     :);
Y2 = Y;  Y2.y = Y.y(N_half+1:end, :);

end
