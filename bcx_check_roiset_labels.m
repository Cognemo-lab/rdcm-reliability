function bcx_check_roiset_labels(roi_subsets, caller)
%% bcx_check_roiset_labels — refuse ROI sets whose export file labels collide
%{
  bcx_check_roiset_labels(roi_subsets, caller)

The exporters name every ROI set's files by matlab.lang.makeValidName of its
label, so two labels that differ only in characters it replaces ('DMN 1' and
'DMN1', 'a-b' and 'a_b') would write the same ec_ / fc_ / a1_ / qc_metrics_
/ meta files, the later set's over the earlier one's. This refuses them with
the error <caller>:roiSetFileCollision, naming the labels (never a subject).

One check, two callers: bcx_setup (caller 'bcx_setup', right after the ROI
sets are defined, before the grid and the params are saved) and
bcx_pipeline's run-start checks (caller 'bcx_pipeline', before anything is
estimated; every route into a run passes there).
%}

labels = arrayfun(@(rs) char(rs.label), roi_subsets(:)', 'UniformOutput', false);
files  = cellfun(@matlab.lang.makeValidName, labels, 'UniformOutput', false);
[u, ~, j] = unique(files);
if numel(u) == numel(files), return; end

n = accumarray(j(:), 1);
k = find(n > 1, 1);
clash = labels(j == k);
if strcmp(caller, 'bcx_setup')
    tail = 'The job grid and the params were not saved.';
else
    tail = 'Nothing was estimated.';
end
error([caller ':roiSetFileCollision'], ['%s: the ROI sets "%s" give the ' ...
    'same export file label "%s" (matlab.lang.makeValidName), so the later set''s ' ...
    'ec_ / fc_ / a1_ / qc_metrics_ / meta files would overwrite the earlier one''s ' ...
    '(%d clash(es) in all). Rename the ROI sets so their labels differ in letters or ' ...
    'digits (roi_subsets file or params.roi_subsets_preset), then run bcx_setup again. ' ...
    '%s'], caller, strjoin(clash, '", "'), u{k}, sum(n > 1), tail);
end
