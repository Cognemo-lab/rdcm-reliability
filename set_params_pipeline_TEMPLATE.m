function params = set_params_pipeline(params) %#ok<FNDEF> renamed when copied
%% set_params_pipeline — cluster/remote path overrides  [NOT FOR GIT REPO]
%{
INSTRUCTIONS: Copy this file into the output directory on the cluster and
save the copy as set_params_pipeline.m. Add set_params_pipeline.m to your
.gitignore.

The filename matters: bcx_run looks for exactly
  <output_dir>/set_params_pipeline.m
and calls set_params_pipeline(params). Keep the function name and the
filename in step, or MATLAB will warn about the mismatch on every run.

This function receives the params struct saved by bcx_setup and overrides
only the fields that differ on the cluster (log_mode, verbose, plotting).
It may change only params.verbose, params.log_mode, params.log.*,
params.report.* and params.filenames.network_labels: bcx_run stops,
naming the field, on any other change (params.dirs.*, params.rdcm.*,
params.qc.*, params.sub_id_pattern, ...).

If the file is not found, bcx_run uses the frozen params from
bcx_params.mat (rdcm_params.mat in a workspace set up before the rename)
as-is, which is what you want for local runs.
%}

% Cluster jobs have no console — write to file only
params.log_mode = 'file';
params.verbose  = 1;

% Headless compute nodes usually have no display; skip figure generation.
% Text reports and CSV exports are still written.
params.report.skip_plots = true;

% Visual-QC PDF settings are inherited from setup; uncomment to override here.
% params.report.pdf_content = 'image';  % PDF pages: 'image' (fast) or 'vector' (slow)
% params.report.pdf_dpi     = 150;      % image page resolution

end
