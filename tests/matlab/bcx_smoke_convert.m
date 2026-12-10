function data = bcx_smoke_convert(params)
%% bcx_smoke_convert — synthetic input converter for bcx_smoke
%{
Returns the converter contract (README "Input Converters") for a tiny
synthetic dataset: N_subs subjects x 6 ROIs x 200 volumes, TR 2 s. Each
subject is a stable linear system x(t) = A x(t-1) + noise with one planted
coupling (ROI_1 -> ROI_2) plus measurement noise. Deterministic (fixed
seed), and it reads no file.

Settings read from params (all optional):
  params.smoke.N_subs   number of subjects (default 4)
  params.smoke.N_t      volumes per subject (default 200)
%}

N_subs = 4;
N_t    = 200;
if isfield(params, 'smoke')
    if isfield(params.smoke, 'N_subs'), N_subs = params.smoke.N_subs; end
    if isfield(params.smoke, 'N_t'),    N_t    = params.smoke.N_t;    end
end
N_ROIs = 6;
dt     = params.rdcm.dt;

roi_names = arrayfun(@(r) sprintf('ROI_%d', r), 1:N_ROIs, 'UniformOutput', false);

% A(i,j): source j -> target i (the rDCM convention)
A = 0.3 * eye(N_ROIs);
A(2, 1) = 0.5;                     % the planted coupling: ROI_1 -> ROI_2

rng_state = rng;
rng(50, 'twister');
Yall        = cell(1, N_subs);
subject_ids = cell(1, N_subs);
for s = 1:N_subs
    x = zeros(N_t, N_ROIs);
    for t = 2:N_t
        x(t, :) = (A * x(t-1, :)')' + randn(1, N_ROIs);
    end
    Y.y    = x + 0.2 * randn(N_t, N_ROIs);
    Y.dt   = dt;
    Y.name = roi_names;
    Y.subj = sprintf('sub-%02d', s);
    Yall{s}        = Y;
    subject_ids{s} = Y.subj;
end
rng(rng_state);

data.Yall          = Yall;
data.all_roi_names = roi_names;
data.subject_ids   = subject_ids;

end
