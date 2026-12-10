function out = bcx_convert_xcpd(params)
%% bcx_convert_xcpd — input converter: XCP-D parcellated time series
%{
Set params.convert_input_fn = 'bcx_convert_xcpd'. Reads the parcellated
series XCP-D writes per run and atlas under
<xcp_d>/sub-*/[ses-*/]func/, in any of its three naming generations:
  ..._atlas-<A>_timeseries.tsv                               (XCP-D <= 0.5)
  ..._space-<S>_seg-<A>[_den-91k]_stat-mean_timeseries.tsv    (0.7-0.10)
  ..._space-<S>_atlas-<A>[_den-91k]_stat-mean_timeseries.tsv  (current)
CIFTI runs also write a .ptseries.nii; the TSV twin is read instead (and
the .ptseries.nii header gives the TR, see below).

  data = bcx_convert_xcpd(params)     the converter contract (bcx_setup)
  s    = bcx_convert_xcpd(params)     with params.input.survey = true: counts
                                      only, nothing converted (see SURVEY)

Options (params.input.*; paths relative to params.dirs.root or absolute;
every default is the behaviour before the option existed):
  dir             the XCP-D output folder (the one holding sub-*/)
  atlas           REQUIRED, the atlas entity, e.g. '4S256Parcels'
  task            task entity (default 'rest'; '' = any)
  ses, run, space optional entity filters ('' = any; a file without
                  that entity passes)
  acq             acq entity filter (default '' = any). Unlike the filters
                  above it matches the value EXACTLY, and a file without an
                  acq entity does NOT pass: acq = '800' keeps acq-800 and
                  refuses acq-800VARIANTNumVolumes. This is how CuBIDS
                  variant groups (acq-<value>VARIANT<what>) are left out.
  acq_variants    'exclude' (default) | 'include': 'include' also keeps
                  acq-<acq>VARIANT* runs
  subject_list    a plain-text file of subject labels to convert (default
                  '' = all): one per line, 'sub-' prefix optional, blank
                  lines and '#' comments ignored; matched to the sub-
                  entity. The log gives three counts (listed subjects
                  found, listed subjects with no matching file, files left
                  out because they are not listed), never the ids. A listed
                  subject with no file is not an error (a list may span
                  sessions); an empty list file is.
  ses_in_id       true: the subject id gets "_ses-<x>" (default false)
  require_source_tr  true: a run whose TR comes from params.rdcm.dt alone
                  is an error (default false)
  drop_rois       a cell of parcel names dropped from EVERY run before any
                  other check (default {}); a name not in a run's header is
                  an error
  empty_parcels   'keep' (default) | 'exclude_run' (see EMPTY PARCELS)
  min_volumes     runs with fewer volumes are EXCLUDED and counted (default
                  []: none excluded, a warning below 2 x
                  params.splithalf.min_timepoints). A number, or
                  'splithalf' = 2 x params.splithalf.min_timepoints, the
                  length below which bcx_split_halves stops the estimation.
  survey          true: count, convert nothing (default false)
  allow_censored  true: censored series pass with a warning (default
                  false; not recommended, see below)
  write_network_labels  true: write the network labels (see below) to
                  params.filenames.network_labels (overwrites it)
Also read: params.sub_id_pattern (default 'sub-[A-Za-z0-9]+'), params.rdcm.dt,
params.splithalf.min_timepoints.

One call yields one cohort, which bcx_setup turns into one run folder:
with two sessions, set params.input.ses (one session per run folder) and
convert each session in its own folder. The subject ids carry no session
(unless ses_in_id), so the cohorts of two sessions pair by subject id.

ROI names: the TSV header. Columns are aligned by name to the first run.

TR, per run, in this order:
  (a) a numeric RepetitionTime (or SamplingFrequency) in the series' JSON
      sidecar. SamplingFrequency: "TR" (a string, as XCP-D 0.10 writes)
      counts as no numeric TR here;
  (b) the series step of the CIFTI twin: the .ptseries.nii in the same
      folder with the same entities (plus den-), read from its header by
      bcx_cifti_series_step (SeriesStep x 10^SeriesExponent, in seconds).
      When (a) and (b) both give a TR they must agree (1 ms);
  (c) the run's *_desc-denoised_bold.json, else its *_motion.json;
  (d) params.rdcm.dt (an error with require_source_tr = true).
One TR for all runs, equal to params.rdcm.dt (1 ms) when that is set. A data
TR of exactly 1.0 s is a common placeholder written by some pipelines: the
mismatch error says so, and when params.rdcm.dt is not set it is a warning.

EMPTY PARCELS. A parcel with too little coverage is NaN (n/a) for the whole
run (a partly-NaN parcel is an error). bcx_setup runs bcx_diagnose_input,
which drops a parcel from EVERY run when it is empty in ANY run
(exclude_ROI) or drops every run with an empty parcel (exclude_sub), and it
runs BEFORE params.filenames.roi_list is applied: one run with many empty
parcels can cost the whole cohort those parcels, and roi_list cannot spare
them. So the policy belongs here, at conversion:
  'keep'         empty parcels pass; bcx_diagnose_input decides (default)
  'exclude_run'  a run with any empty parcel left after drop_rois is
                 excluded (counted, and per parcel in the record)
The usual route: survey first, then drop the one or two parcels that are
empty in many runs (drop_rois) and exclude the few runs left with an
empty parcel ('exclude_run'). Nothing is then left for exclude_ROI to drop.
Run exclusions are counted in this order: not listed, empty parcel,
length floor (a run is counted under its first reason).

SURVEY (params.input.survey = true; run it first, to choose the policy).
Reads every selected file (after the filters, the subject list and the TR
sources) and returns a struct of counts: runs found and runs per acq value
(variants included, so they are visible); TR values and sources; parcels
per run; the volume distribution; per parcel, the runs where it is empty;
and the runs that 'exclude_run' alone, drop_rois + 'exclude_run', the
length floor, and the given settings would exclude; partly-NaN runs are
counted after drop_rois (as the conversion checks them) and before. s.lines holds the
printout (also logged). Not for bcx_setup: call it directly. A file listed
but not fetched (DataLad) does not stop the survey: s.unfetched counts them
per kind (series, sidecar, motion, twin, atlas) and the runs that could not
be fully checked, and the first lines say so; a run whose series has no
content is not read (s.runs_read).

DataLad inputs: run `datalad get` first; a conversion names the files listed
but not fetched (git-annex) in one notFetched error before reading any.

PROVENANCE. A conversion returns data.converter_record, counts and
settings only (no ids, no paths): the converter, pipeline 1's version
(bcx_version), git commit and dirty flag, the XCP-D name and version from
<dir>/dataset_description.json (GeneratedBy), the git commit of the source
folder when it is the top level of a git / DataLad checkout ('' otherwise,
and when <dir> is a plain folder inside a larger repository), the file
pattern and filters, the atlas, the TR and its sources, drop_rois,
empty_parcels, min_volumes, the subject-list counts, and the runs converted
and excluded per reason. bcx_setup writes it as
converter_record.json next to the input .mat.

CENSORING GUARD. rDCM works in the frequency domain and needs evenly spaced
volumes. XCP-D's 'linc' mode removes high-motion volumes from the series,
while its *_motion.tsv / *_outliers.tsv keep every volume, so a series with
fewer rows than its motion file was censored: that is an error (rerun
XCP-D with --fd-thresh 0, or an interpolating mode) unless
params.input.allow_censored = true. A run without a motion file cannot be
checked (warning), nor can a series LONGER than its motion file (the motion
file of another run, or a truncated one): warned and counted
(motionShorter; the survey counts them too).
ORDER OF THE CHECKS. The censoring guard, the sidecar / twin TR check
(trSources) and require_source_tr run over EVERY matched run (after the
subject list and drop_rois), BEFORE the exclusions (empty_parcels,
min_volumes): a run that would be excluded anyway still stops the
conversion. This is deliberate (the stricter order); fix or leave out such a
run (narrow the filters or the subject list).

Network labels (optional): from the atlas dseg.tsv under
<xcp_d>/atlases/atlas-<A>/ (a network column), else parsed from
Schaefer-style names (7Networks_LH_Vis_1 -> Vis). Returned as
data.network_labels {1 x R}, in data.all_roi_names order.
params.input.write_network_labels = true also writes them, one per line, to
params.filenames.network_labels. When no labels are found it writes nothing
and warns (noNetworkLabels); it never deletes a file, so a labels file from
an earlier run stays where the QC figures read it, and the warning says so.

Errors (id bcx_convert_xcpd:<id>): noAtlas, noFolder, noFiles, notFetched,
badOption, noSubjectList, emptySubjectList, noListedFiles, unknownDropROI,
noHeader, trSources, noSourceTR, noRunsLeft, censored, noLabelsFile,
cannotWrite, and the shared ones of bcx_convert_common (emptyTable,
nonNumeric, noSubjectId, duplicateSubject, duplicateROINames,
roiNameMismatch, partialNaN, noTR, trMismatch, trParams). Warnings:
noMotionFile, motionShorter, censored (when allowed), ciftiNoStep,
noNetworkLabels, shortSeries, placeholderTR.
%}

tag = 'bcx_convert_xcpd';
atlas = char(bcx_convert_common('opt', params, 'atlas', ''));
if isempty(atlas)
    error('bcx_convert_xcpd:noAtlas', ['bcx_convert_xcpd: params.input.atlas is not set ' ...
        '(the atlas entity of the series files, e.g. ''4S256Parcels'').']);
end
task  = char(bcx_convert_common('opt', params, 'task', 'rest'));
ses   = char(bcx_convert_common('opt', params, 'ses', ''));
run   = char(bcx_convert_common('opt', params, 'run', ''));
space = char(bcx_convert_common('opt', params, 'space', ''));
acq   = char(bcx_convert_common('opt', params, 'acq', ''));
acq_variants = choice(params, 'acq_variants', 'exclude', {'exclude', 'include'});
empty_policy = choice(params, 'empty_parcels', 'keep', {'keep', 'exclude_run'});
allow_censored    = bcx_convert_common('opt', params, 'allow_censored', false);
require_source_tr = bcx_convert_common('opt', params, 'require_source_tr', false);
survey            = bcx_convert_common('opt', params, 'survey', false);
list_file = char(bcx_convert_common('opt', params, 'subject_list', ''));
drop_rois = bcx_convert_common('opt', params, 'drop_rois', {});
if ischar(drop_rois) || isstring(drop_rois), drop_rois = cellstr(drop_rois); end
drop_rois = reshape(drop_rois, 1, []);
min_volumes = bcx_convert_common('opt', params, 'min_volumes', []);
min_tp = 50;
if isfield(params, 'splithalf') && isfield(params.splithalf, 'min_timepoints')
    min_tp = params.splithalf.min_timepoints;
end
floor_T = volume_floor(min_volumes, min_tp);
id_pattern = 'sub-[A-Za-z0-9]+';
if isfield(params, 'sub_id_pattern') && ~isempty(params.sub_id_pattern)
    id_pattern = params.sub_id_pattern;
end

folder = bcx_convert_common('path', params, bcx_convert_common('opt', params, 'dir', ''));
folder = regexprep(folder, '[\\/]+$', '');
if ~isfolder(folder)
    error('bcx_convert_xcpd:noFolder', 'bcx_convert_xcpd: params.input.dir is not a folder:\n  %s', folder);
end

%% --- Find the series ---------------------------------------------------

d = dir(fullfile(folder, '**', '*_timeseries.tsv'));
d = d(~[d.isdir] & ~startsWith({d.name}, '.'));
files = {};
ents  = {};
gens  = [];
atlases_seen = {};
acq_seen = {};                 % acq values of the runs that pass every filter but acq
for k = 1:numel(d)
    fpath = strrep(fullfile(d(k).folder, d(k).name), '\', '/');
    if isempty(regexp(fpath, '/sub-[^/]+/(ses-[^/]+/)?func/[^/]+$', 'once')), continue; end
    [ent, suffix] = entities(d(k).name);
    if ~strcmp(suffix, 'timeseries'), continue; end
    if isfield(ent, 'stat') && ~strcmp(ent.stat, 'mean'), continue; end
    if isfield(ent, 'atlas'), a = ent.atlas; elseif isfield(ent, 'seg'), a = ent.seg; else, continue; end
    atlases_seen{end+1} = a; %#ok<AGROW>
    if ~strcmp(a, atlas), continue; end
    if ~entity_ok(ent, 'task', task) || ~entity_ok(ent, 'ses', ses) ...
            || ~entity_ok(ent, 'run', run) || ~entity_ok(ent, 'space', space)
        continue
    end
    if isfield(ent, 'acq'), acq_seen{end+1} = ent.acq; else, acq_seen{end+1} = '(none)'; end %#ok<AGROW>
    if ~acq_ok(ent, acq, acq_variants), continue; end
    files{end+1} = fullfile(d(k).folder, d(k).name); %#ok<AGROW>
    ents{end+1} = ent; %#ok<AGROW>
    if isfield(ent, 'seg'), g = 2; elseif isfield(ent, 'stat'), g = 3; else, g = 1; end
    gens(end+1) = g; %#ok<AGROW>
end
[files, order] = sort(files);
gens = gens(order);
ents = ents(order);
acq_txt = acq;
if ~isempty(acq) && strcmp(acq_variants, 'include'), acq_txt = [acq ' + ' acq 'VARIANT*']; end
pattern = sprintf(['sub-*/[ses-*/]func/*_{atlas,seg}-%s[_den-*][_stat-mean]_timeseries.tsv ' ...
    '(task "%s", acq "%s", ses "%s", run "%s", space "%s"; '''' = any)'], ...
    atlas, task, acq_txt, ses, run, space);
if isempty(files)
    seen = unique(atlases_seen);
    if isempty(seen), seen = {'none'}; end
    acq_note = '';
    if ~isempty(acq_seen)
        acq_note = sprintf(' Without the acq filter %d file(s) match; their acq values: %s.', ...
            numel(acq_seen), strjoin(unique(acq_seen), ', '));
    end
    error('bcx_convert_xcpd:noFiles', ['bcx_convert_xcpd: 0 files match %s in folder:\n  %s\n' ...
        '%d XCP-D series files seen; their atlases: %s.%s'], ...
        pattern, folder, numel(atlases_seen), strjoin(seen, ', '), acq_note);
end
n_matched = numel(files);
bcx_log(params, 1, '%s: %d run(s) for atlas %s (naming: %d <=0.5, %d seg-, %d atlas-+stat-)\n', ...
    tag, n_matched, atlas, sum(gens == 1), sum(gens == 2), sum(gens == 3));

%% --- Subject inclusion list --------------------------------------------

slist = struct('used', false, 'listed', 0, 'found', 0, 'missing', 0, 'files_not_listed', 0);
list_unfetched = false;
if ~isempty(list_file)
    list_path = bcx_convert_common('path', params, list_file);
    list_unfetched = ~isempty(bcx_convert_common('unfetched', {list_path}));
end
if list_unfetched && ~survey
    % the runs are not known without the list: report every matched run's files
    rf = run_files(files, ents);
    bcx_convert_common('require_fetched', params, tag, [{list_path}, file_list(rf), ...
        atlas_files(folder, atlas), {fullfile(folder, 'dataset_description.json')}], folder);
elseif list_unfetched
    bcx_log(params, 1, '%s: the subject list has no content (not fetched): surveying every run\n', tag);
elseif ~isempty(list_file)
    labels = read_subject_list(params, list_file);
    subs = cellfun(@(e) field_or(e, 'sub', ''), ents, 'UniformOutput', false);
    listed = ismember(subs, labels);
    slist.used    = true;
    slist.listed  = numel(labels);
    slist.found   = numel(intersect(labels, subs(listed)));
    slist.missing = slist.listed - slist.found;
    slist.files_not_listed = sum(~listed);
    bcx_log(params, 1, ['%s: subject list: %d listed subject(s) found, %d listed with no ' ...
        'matching file, %d file(s) left out (not listed)\n'], ...
        tag, slist.found, slist.missing, slist.files_not_listed);
    if ~any(listed)
        error('bcx_convert_xcpd:noListedFiles', ['bcx_convert_xcpd: none of the %d subject(s) in ' ...
            'params.input.subject_list has a file among the %d matching %s in folder:\n  %s'], ...
            slist.listed, n_matched, pattern, folder);
    end
    files = files(listed);
    ents  = ents(listed);
end

%% --- Content check: every file the runs read, before reading any -------

N = numel(files);
rf = run_files(files, ents);
dsegs = atlas_files(folder, atlas);
no_content = {};
if ~survey
    bcx_convert_common('require_fetched', params, tag, [file_list(rf), dsegs, ...
        {fullfile(folder, 'dataset_description.json')}], folder);
else
    [unf, no_content] = survey_unfetched(rf, dsegs, list_unfetched);
end
is_read = ~ismember({rf.series}, no_content);

%% --- Read each run: series, TR sources, censoring, empty parcels ------

runs = struct('y', cell(1, N), 'names', [], 'n_parcels', [], 'dt', [], 'src', [], ...
    'dt_sidecar', [], 'dt_twin', [], 'twin_why', [], 'T', [], 'T_motion', [], ...
    'motion_unfetched', [], 'subj', [], 'label', [], 'empty_names', [], ...
    'empty_after_drop', [], 'partial', [], 'partial_before_drop', []);
for k = 1:N
    if ~is_read(k), continue; end         % survey: a series without content
    label = bcx_convert_common('label', params, files{k}, k, N);
    [y, names] = bcx_convert_common('read_table', files{k}, tag, label);
    if isempty(names)
        error('bcx_convert_xcpd:noHeader', ...
            'bcx_convert_xcpd: %s has no header row of parcel names.', label);
    end
    % TR: (a) sidecar, (b) CIFTI twin, (c) companions, (d) params (NaN here).
    % In a survey, files without content are not read (a JSON reads as NaN).
    dt_a = bcx_convert_common('read_tr_json', rf(k).sidecar);
    if ismember(rf(k).twin, no_content)
        dt_b = NaN; why_b = 'unfetched';
    else
        [dt_b, why_b] = twin_tr(rf(k).twin);
    end
    if ~isnan(dt_a)
        dt = dt_a; src = 1;
    elseif ~isnan(dt_b)
        dt = dt_b; src = 2;
    else
        dt = companion_tr(rf(k).bold_json); src = 3;
        if isnan(dt), dt = companion_tr(rf(k).motion_json); src = 4; end
        if isnan(dt), src = 5; end
    end

    % Empty parcels (all NaN for the run), before and after drop_rois
    nonfin = ~isfinite(y);
    empty = all(nonfin, 1);
    partial_cols = any(nonfin, 1) & ~empty;
    empty_names = names(empty);
    if ~isempty(drop_rois)
        [found, idx] = ismember(drop_rois, names);
        if ~all(found)
            bad = drop_rois{find(~found, 1)};
            error('bcx_convert_xcpd:unknownDropROI', ['bcx_convert_xcpd: params.input.drop_rois ' ...
                'names "%s", which is not a parcel of %s (%d parcels; folder %s, pattern "%s").'], ...
                bad, label, numel(names), folder, pattern);
        end
        y(:, idx) = [];
        names(idx) = [];
        empty(idx) = [];
        partial_before = any(partial_cols);
        partial_cols(idx) = [];
    else
        partial_before = any(partial_cols);
    end

    runs(k).names      = names;
    runs(k).n_parcels  = numel(names) + numel(drop_rois);
    runs(k).dt         = dt;
    runs(k).src        = src;
    runs(k).dt_sidecar = dt_a;
    runs(k).dt_twin    = dt_b;
    runs(k).twin_why   = why_b;
    runs(k).T          = size(y, 1);
    runs(k).motion_unfetched = ismember(rf(k).motion, no_content);
    runs(k).T_motion   = NaN;
    if ~runs(k).motion_unfetched, runs(k).T_motion = motion_rows(rf(k).motion); end
    runs(k).subj       = bcx_convert_common('subid', params, files{k}, tag, id_pattern, label);
    runs(k).label      = label;
    runs(k).empty_names      = empty_names;
    runs(k).empty_after_drop = any(empty);
    runs(k).partial    = any(partial_cols);     % after drop_rois, as the conversion checks
    runs(k).partial_before_drop = partial_before;
    if ~survey, runs(k).y = y; end
end

if survey
    out = make_survey(params, tag, runs(is_read), N, unf, acq_seen, slist, drop_rois, ...
        empty_policy, floor_T, min_volumes, min_tp, atlas, pattern);
    return
end

%% --- Run-level checks: censoring, TR sources ---------------------------

T = [runs.T];
T_motion = [runs.T_motion];
censored = find(~isnan(T_motion) & T < T_motion);
if ~isempty(censored)
    k = censored(1);
    msg = sprintf(['bcx_convert_xcpd: XCP-D removed volumes (censoring) in %d of %d run(s) ' ...
        '(first: %d of %d volumes left in %s). rDCM needs evenly spaced volumes: rerun XCP-D ' ...
        'with --fd-thresh 0 (or an interpolating mode), or set params.input.allow_censored = true ' ...
        '(not recommended).'], numel(censored), N, T(k), T_motion(k), runs(k).label);
    if allow_censored
        warning('bcx_convert_xcpd:censored', '%s', msg);
        bcx_log(params, 1, 'WARNING: %s\n', msg);
    else
        error('bcx_convert_xcpd:censored', '%s', msg);
    end
end
longer = find(~isnan(T_motion) & T > T_motion);
if ~isempty(longer)
    k = longer(1);
    msg = sprintf(['bcx_convert_xcpd: %d of %d run(s) have MORE volumes than their motion ' ...
        'file (first: %d volumes, %d motion rows in %s): the motion file may belong to another ' ...
        'run, or be truncated, so censoring cannot be checked for them.'], ...
        numel(longer), N, T(k), T_motion(k), runs(k).label);
    warning('bcx_convert_xcpd:motionShorter', '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
end
n_nomotion = sum(isnan(T_motion) & ~[runs.motion_unfetched]);
if n_nomotion > 0
    msg = sprintf(['bcx_convert_xcpd: %d of %d run(s) have no *_motion.tsv or ' ...
        '*_outliers.tsv next to the series: censoring cannot be checked for them.'], n_nomotion, N);
    warning('bcx_convert_xcpd:noMotionFile', '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
end

tr = tr_summary(runs);
if tr.twin_unusable > 0
    msg = sprintf(['bcx_convert_xcpd: %d of %d CIFTI twin(s) (.ptseries.nii) give no series ' ...
        'step (%s); those runs take the TR from the next source.'], ...
        tr.twin_unusable, tr.twins, tr.twin_reasons);
    warning('bcx_convert_xcpd:ciftiNoStep', '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
end
if tr.disagree > 0
    k = find(abs([runs.dt_sidecar] - [runs.dt_twin]) > 1e-3, 1);
    error('bcx_convert_xcpd:trSources', ['bcx_convert_xcpd: the series sidecar and the CIFTI ' ...
        'twin give different TRs in %d of %d run(s) (first: sidecar %g s, twin %g s in %s; ' ...
        'folder %s, pattern "%s"). Check which one is right before converting.'], ...
        tr.disagree, N, runs(k).dt_sidecar, runs(k).dt_twin, runs(k).label, folder, pattern);
end
if require_source_tr && tr.counts(5) > 0
    error('bcx_convert_xcpd:noSourceTR', ['bcx_convert_xcpd: %d of %d run(s) have no TR in the ' ...
        'sidecar, the CIFTI twin or the companions (folder %s, pattern "%s"); pass ' ...
        'params.rdcm.dt and set require_source_tr = false only if you know the TR.'], ...
        tr.counts(5), N, folder, pattern);
end
bcx_log(params, 1, ['%s: TR from the series sidecar %d (checked against the CIFTI twin in %d), ' ...
    'the CIFTI twin %d, *_desc-denoised_bold.json %d, *_motion.json %d, params.rdcm.dt %d\n'], ...
    tag, tr.counts(1), tr.both, tr.counts(2), tr.counts(3), tr.counts(4), tr.counts(5));

%% --- Exclusions: empty parcels, length floor ----------------------------

ex_empty = false(1, N);
if strcmp(empty_policy, 'exclude_run'), ex_empty = [runs.empty_after_drop]; end
ex_floor = false(1, N);
if ~isempty(floor_T), ex_floor = ~ex_empty & T < floor_T; end
keep = ~ex_empty & ~ex_floor;
by_parcel = parcel_counts(runs(ex_empty), drop_rois);
if ~isempty(drop_rois)
    bcx_log(params, 1, '%s: drop_rois: %d parcel(s) dropped from every run (%d left)\n', ...
        tag, numel(drop_rois), numel(runs(1).names));
end
if strcmp(empty_policy, 'exclude_run')
    bcx_log(params, 1, '%s: empty_parcels = ''exclude_run'': %d of %d run(s) excluded (%s)\n', ...
        tag, sum(ex_empty), N, counts_text(by_parcel, 'parcel', 'runs'));
end
if ~isempty(floor_T)
    bcx_log(params, 1, '%s: min_volumes: %d run(s) excluded (fewer than %d volumes)\n', ...
        tag, sum(ex_floor), floor_T);
end
if ~any(keep)
    error('bcx_convert_xcpd:noRunsLeft', ['bcx_convert_xcpd: all %d run(s) are excluded ' ...
        '(%d with an empty parcel, %d below %d volumes; folder %s, pattern "%s"). Run the ' ...
        'survey (params.input.survey = true) to choose drop_rois and min_volumes.'], ...
        N, sum(ex_empty), sum(ex_floor), floor_T_or_zero(floor_T), folder, pattern);
end
vols = volume_dist(T(keep));
bcx_log(params, 1, '%s: volumes per run (%d kept): %s\n', tag, sum(keep), vols.text);

%% --- The contract ------------------------------------------------------

recs = struct('y', {runs(keep).y}, 'names', {runs(keep).names}, 'dt', {runs(keep).dt}, ...
    'subj', {runs(keep).subj}, 'label', {runs(keep).label});
ctx = struct('folder', folder, 'pattern', pattern, 'ref_names', {{}}, 'dup_hint', ...
    ['set params.input.ses (one session per run folder), or narrow the match with ' ...
     'params.input.run, .acq, .space or .task (or set params.input.ses_in_id = true)']);
data = bcx_convert_common('finish', params, recs, tag, ctx);
data.params_used.sub_id_pattern = id_pattern;

%% --- Network labels (optional) -----------------------------------------

labels = network_labels(dsegs, data.all_roi_names);
write_labels = bcx_convert_common('opt', params, 'write_network_labels', false);
if ~isempty(labels)
    data.network_labels = labels;
    bcx_log(params, 1, '%s: network labels for all %d parcels (%d networks)\n', ...
        tag, numel(labels), numel(unique(labels)));
    if write_labels
        if ~isfield(params, 'filenames') || ~isfield(params.filenames, 'network_labels') ...
                || isempty(params.filenames.network_labels)
            error('bcx_convert_xcpd:noLabelsFile', ['bcx_convert_xcpd: write_network_labels ' ...
                'is set but params.filenames.network_labels is empty.']);
        end
        out_file = bcx_convert_common('path', params, params.filenames.network_labels);
        fid = fopen(out_file, 'w');
        if fid < 0
            error('bcx_convert_xcpd:cannotWrite', ['bcx_convert_xcpd: cannot write the ' ...
                'network labels (params.filenames.network_labels):\n  %s'], out_file);
        end
        fprintf(fid, '%s\n', labels{:});
        fclose(fid);
        bcx_log(params, 1, '%s: network labels written to %s\n', tag, out_file);
    end
elseif write_labels
    % Nothing is written, and an existing file is left as it is: say so, or
    % the QC figures would read an earlier run's labels without a word.
    stale = '';
    if isfield(params, 'filenames') && isfield(params.filenames, 'network_labels') ...
            && ~isempty(params.filenames.network_labels) ...
            && isfile(bcx_convert_common('path', params, params.filenames.network_labels))
        stale = [' The existing file params.filenames.network_labels is left unchanged and ' ...
            'the QC figures read it: delete it, or set params.filenames.network_labels = ''''.'];
    end
    warning('bcx_convert_xcpd:noNetworkLabels', ['bcx_convert_xcpd: write_network_labels ' ...
        'is set, but no network labels were found for these parcels (no network column in ' ...
        'the atlas dseg.tsv, and the names are not Schaefer-style); nothing is written.%s'], stale);
end

%% --- Provenance record (counts and settings; no ids, no paths) ----------

rec.record_version = 1;
rec.converter = tag;
rec.version = bcx_version();
[rec.code_commit, rec.code_dirty] = bcx_code_version();
rec.created = char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss'));
rec.source = source_info(folder);
rec.selection = struct('pattern', pattern, 'atlas', atlas, 'task', task, 'acq', acq, ...
    'acq_variants', acq_variants, 'ses', ses, 'run', run, 'space', space, ...
    'naming', struct('atlas_le_0_5', sum(gens == 1), 'seg', sum(gens == 2), 'atlas_stat', sum(gens == 3)));
rec.subject_list = slist;
rec.tr = struct('value', data.Yall{1}.dt, 'require_source_tr', logical(require_source_tr), ...
    'sources', tr_sources_struct(runs(keep)));
rec.parcels = struct('in_files', runs(1).n_parcels, 'drop_rois', {drop_rois}, ...
    'converted', numel(data.all_roi_names));
rec.empty_parcels = struct('policy', empty_policy, ...
    'runs_with_empty_after_drop', sum([runs.empty_after_drop]), ...
    'excluded_runs_per_parcel', {num2cell(by_parcel)});
rec.min_volumes = struct('setting', min_volumes, 'floor', floor_T);
rec.runs = struct('matched', n_matched, 'converted', sum(keep), 'excluded', ...
    struct('not_listed', slist.files_not_listed, 'empty_parcel', sum(ex_empty), ...
    'length_floor', sum(ex_floor)));
rec.volumes = rmfield(vols, 'text');
data.converter_record = rec;
out = data;

end

%% ===================================================================
%  LOCAL HELPERS
%% ===================================================================

function v = choice(params, field, default, allowed)
v = lower(char(bcx_convert_common('opt', params, field, default)));
if ~ismember(v, allowed)
    error('bcx_convert_xcpd:badOption', 'bcx_convert_xcpd: params.input.%s is "%s"; use %s.', ...
        field, v, strjoin(strcat('''', allowed, ''''), ' or '));
end
end

function f = volume_floor(min_volumes, min_tp)
% The length floor in volumes ([] = none).
f = [];
if isempty(min_volumes), return; end
if (ischar(min_volumes) || isstring(min_volumes)) && strcmpi(min_volumes, 'splithalf')
    f = 2 * min_tp;
elseif isnumeric(min_volumes) && isscalar(min_volumes) && min_volumes >= 0
    f = double(min_volumes);
else
    error('bcx_convert_xcpd:badOption', ['bcx_convert_xcpd: params.input.min_volumes must be ' ...
        'a number of volumes, ''splithalf'' or [].']);
end
end

function v = floor_T_or_zero(f)
v = 0;
if ~isempty(f), v = f; end
end

function v = field_or(s, f, default)
v = default;
if isfield(s, f), v = s.(f); end
end

function [ent, suffix] = entities(name)
% BIDS entities of a file name: key-value pairs before the suffix.
stem  = regexprep(name, '\.[^_]*$', '');
parts = strsplit(stem, '_');
suffix = parts{end};
ent = struct();
for i = 1:numel(parts) - 1
    kv = regexp(parts{i}, '^([A-Za-z]+)-(.*)$', 'tokens', 'once');
    if ~isempty(kv), ent.(kv{1}) = kv{2}; end
end
end

function tf = entity_ok(ent, key, want)
% A filter drops files whose entity differs; files without it pass (BIDS
% leaves out run- when a subject has one run).
tf = isempty(want) || ~isfield(ent, key) || strcmp(ent.(key), want);
end

function tf = acq_ok(ent, want, variants)
% The acq filter is exact, and a file without acq does not pass; CuBIDS
% variants (acq-<want>VARIANT...) pass only when variants = 'include'.
tf = isempty(want) || (isfield(ent, 'acq') && (strcmp(ent.acq, want) || ...
    (strcmp(variants, 'include') && startsWith(ent.acq, [want 'VARIANT']))));
end

function labels = read_subject_list(params, file)
path = bcx_convert_common('path', params, file);
if ~isfile(path)
    error('bcx_convert_xcpd:noSubjectList', ...
        'bcx_convert_xcpd: params.input.subject_list not found:\n  %s', path);
end
lines = regexprep(regexp(fileread(path), '\r?\n', 'split'), '#.*$', '');
lines = strtrim(lines);
lines = lines(~cellfun(@isempty, lines));
labels = unique(regexprep(lines, '^sub-', ''));
if isempty(labels)
    error('bcx_convert_xcpd:emptySubjectList', ['bcx_convert_xcpd: params.input.subject_list ' ...
        'holds no subject label (blank lines and # comments only):\n  %s'], path);
end
end

function f = companions(folder, ent, suffix, desc, ext)
% Files in folder for the same run (sub, ses, task, acq, run) with this
% suffix (and desc, if given).
f = {};
d = dir(fullfile(folder, ['*_' suffix ext]));
keys = {'sub', 'ses', 'task', 'acq', 'run'};
for k = 1:numel(d)
    [e, s] = entities(d(k).name);
    if ~strcmp(s, suffix), continue; end
    if ~isempty(desc) && ~(isfield(e, 'desc') && strcmp(e.desc, desc)), continue; end
    same = true;
    for q = 1:numel(keys)
        a = isfield(ent, keys{q});
        if a ~= isfield(e, keys{q}) || (a && ~strcmp(ent.(keys{q}), e.(keys{q})))
            same = false;
            break
        end
    end
    if same, f{end+1} = fullfile(d(k).folder, d(k).name); end %#ok<AGROW>
end
end

function rf = run_files(files, ents)
% Per run, the files a conversion may read besides the series: its sidecar
% (it may be missing), the CIFTI twin ('' = none), the desc-denoised bold and
% motion JSONs, and the motion (else outliers) table ('' = none).
rf = struct('series', files, 'sidecar', '', 'twin', '', 'bold_json', {{}}, ...
    'motion_json', {{}}, 'motion', '');
for k = 1:numel(files)
    [p, b] = fileparts(files{k});
    ent = ents{k};
    rf(k).sidecar     = fullfile(p, [b '.json']);
    rf(k).twin        = twin_file(p, ent);
    rf(k).bold_json   = companions(p, ent, 'bold', 'denoised', '.json');
    rf(k).motion_json = companions(p, ent, 'motion', '', '.json');
    f = companions(p, ent, 'motion', '', '.tsv');
    if isempty(f), f = companions(p, ent, 'outliers', '', '.tsv'); end
    if ~isempty(f), rf(k).motion = f{1}; end
end
end

function f = file_list(rf)
% Every file of run_files, run by run.
f = {};
for k = 1:numel(rf)
    f = [f, {rf(k).series, rf(k).sidecar, rf(k).twin}, rf(k).bold_json, ...
        rf(k).motion_json, {rf(k).motion}]; %#ok<AGROW>
end
end

function [u, bad] = survey_unfetched(rf, dsegs, list_unfetched)
% Survey: the files without content per kind, and the runs they touch.
kinds = {'series', 'sidecar', 'motion', 'twin'};
per_run = cell(numel(rf), 4);
for k = 1:numel(rf)
    per_run(k, :) = {{rf(k).series}, [{rf(k).sidecar}, rf(k).bold_json], ...
        [{rf(k).motion}, rf(k).motion_json], {rf(k).twin}};
end
bad = bcx_convert_common('unfetched', [file_list(rf), dsegs]);
n = cellfun(@(c) sum(ismember(c, bad)), per_run);
if isempty(n), n = zeros(0, 4); end
u.runs_not_fully_checked = nnz(any(n > 0, 2));
u.runs_not_read = nnz(n(:, 1) > 0);
for q = 1:4, u.(kinds{q}) = sum(n(:, q)); end
u.atlas = nnz(ismember(dsegs, bad));
u.subject_list = list_unfetched;
end

function dt = companion_tr(f)
% The first TR in the JSON files f.
dt = NaN;
for k = 1:numel(f)
    dt = bcx_convert_common('read_tr_json', f{k});
    if ~isnan(dt), return; end
end
end

function best = twin_file(folder, ent)
% The run's CIFTI twin: the .ptseries.nii in folder whose entities equal the
% TSV's, den- aside (the TSV may or may not carry it; den-91k preferred).
% '' when there is none.
d = dir(fullfile(folder, '*_timeseries.ptseries.nii'));
keys = setdiff(fieldnames(ent), {'den'});
best = '';
for k = 1:numel(d)
    [e, s] = entities(d(k).name);
    if ~strcmp(s, 'timeseries') || ~isequal(sort(setdiff(fieldnames(e), {'den'})), sort(keys))
        continue
    end
    same = all(cellfun(@(q) strcmp(e.(q), ent.(q)), keys));
    if same && isfield(ent, 'den'), same = isfield(e, 'den') && strcmp(e.den, ent.den); end
    if ~same, continue; end
    if isempty(best) || (isfield(e, 'den') && strcmp(e.den, '91k'))
        best = fullfile(d(k).folder, d(k).name);
    end
end
end

function [dt, why] = twin_tr(twin)
% The series step of the twin. why: '' (a step), 'none' (no twin), or the
% reason bcx_cifti_series_step gives.
dt = NaN;
why = 'none';
if isempty(twin), return; end
[dt, why] = bcx_cifti_series_step(twin);
end

function T = motion_rows(f)
% Data rows of the run's motion (else outliers) file f; NaN if none.
T = NaN;
if isempty(f), return; end
lines = regexp(fileread(f), '\r?\n', 'split');
T = sum(~cellfun(@isempty, strtrim(lines))) - 1;     % minus the header
end

function tr = tr_summary(runs)
% Run counts per TR source (sidecar, twin, denoised json, motion json,
% params), sidecar-and-twin agreement, unusable twins and why.
src = [runs.src];
tr.counts = arrayfun(@(s) sum(src == s), 1:5);
a = [runs.dt_sidecar];
b = [runs.dt_twin];
tr.both = sum(~isnan(a) & ~isnan(b));
tr.disagree = sum(abs(a - b) > 1e-3);                % NaN compares false
why = {runs.twin_why};
has = ~ismember(why, {'none', 'unfetched'});        % unfetched: survey only
tr.twins = sum(has);
bad = why(has & ~cellfun(@isempty, why));
tr.twin_unusable = numel(bad);
tr.twin_reasons = '';
if ~isempty(bad)
    [u, ~, j] = unique(bad);
    tr.twin_reasons = strjoin(arrayfun(@(k) sprintf('%s: %d', u{k}, sum(j == k)), 1:numel(u), ...
        'UniformOutput', false), ', ');
end
end

function s = tr_sources_struct(runs)
src = [runs.src];
s = struct('series_sidecar', sum(src == 1), 'cifti_twin', sum(src == 2), ...
    'sidecar_checked_against_twin', sum(src == 1 & ~isnan([runs.dt_twin])), ...
    'denoised_bold_json', sum(src == 3), 'motion_json', sum(src == 4), ...
    'params_rdcm_dt', sum(src == 5));
end

function c = parcel_counts(runs, drop_rois)
% Per parcel, the runs in which it is empty (dropped parcels left out),
% most first: struct array .parcel, .runs.
names = [runs.empty_names];
if ~isempty(names), names = names(~ismember(names, drop_rois)); end
c = struct('parcel', {}, 'runs', {});
if isempty(names), return; end
[u, ~, j] = unique(names);
n = accumarray(j(:), 1);
[n, o] = sort(n, 'descend');
c = struct('parcel', u(o)', 'runs', num2cell(n));
c = reshape(c, 1, []);
end

function c = tally(values, key)
% struct array .<key>, .runs: each distinct value and its count of runs.
c = struct(key, {}, 'runs', {});
if isempty(values), return; end
[u, ~, j] = unique(values);
n = accumarray(j(:), 1);
for k = 1:numel(n)
    if iscell(u), c(k).(key) = u{k}; else, c(k).(key) = u(k); end
    c(k).runs = n(k);
end
end

function t = counts_text(c, key, val)
if isempty(c), t = 'none'; return; end
t = strjoin(arrayfun(@(x) sprintf('%s %d', x.(key), x.(val)), c, 'UniformOutput', false), ', ');
end

function v = volume_dist(T)
% min, median, max; the count per distinct length when there are 5 or fewer.
v.min = min(T); v.median = median(T); v.max = max(T);
v.lengths = []; v.runs = [];
if isempty(T), v.text = 'no run read'; return; end
v.text = sprintf('min %d, median %g, max %d', v.min, v.median, v.max);
u = unique(T);
if numel(u) <= 5
    v.lengths = u;
    v.runs = arrayfun(@(x) sum(T == x), u);
    v.text = [v.text '; ' strjoin(arrayfun(@(k) sprintf('%d: %d run(s)', u(k), v.runs(k)), ...
        1:numel(u), 'UniformOutput', false), ', ')];
end
end

function src = source_info(folder)
% XCP-D name and version (dataset_description.json GeneratedBy) and the
% git commit of the source folder; '' when absent. Never the folder path.
src.generated_by = '';
src.generated_by_version = '';
f = fullfile(folder, 'dataset_description.json');
if isfile(f)
    try
        s = jsondecode(fileread(f));
        g = {};
        if isfield(s, 'GeneratedBy')
            g = s.GeneratedBy;
            if isstruct(g), g = num2cell(g); end
        end
        nm = cellfun(@(x) field_or(x, 'Name', ''), g, 'UniformOutput', false);
        k = find(contains(lower(nm), 'xcp'), 1);
        if isempty(k) && ~isempty(g), k = 1; end
        if ~isempty(k)
            src.generated_by = char(nm{k});
            src.generated_by_version = char(field_or(g{k}, 'Version', ''));
        end
    catch
    end
end
src.git_commit = bcx_code_version(folder);
if strcmp(src.git_commit, 'unavailable'), src.git_commit = ''; end
end

function s = make_survey(params, tag, runs, n_found, unf, acq_seen, slist, drop_rois, ...
    empty_policy, floor_T, min_volumes, min_tp, atlas, pattern)
% Counts only: what a conversion with these settings would find and exclude.
% runs: the runs read (a run whose series has no content is not); unf: the
% files without content (survey_unfetched).
N = numel(runs);
T = [runs.T];
s.survey = true;
s.converter = tag;
s.atlas = atlas;
s.pattern = pattern;
s.runs_found = n_found;
s.runs_read = N;
s.unfetched = unf;
s.acq_seen = tally(acq_seen, 'acq');
s.subject_list = slist;
tr = tr_summary(runs);
dts = [runs.dt];
[tu, ~, tj] = unique(round(dts(~isnan(dts)) * 1e6) / 1e6);
s.tr.values = tu;
s.tr.runs = reshape(accumarray(tj(:), 1, [numel(tu) 1]), 1, []);
s.tr.sources = tr_sources_struct(runs);
s.tr.sidecar_twin_disagree = tr.disagree;
s.tr.twin_unusable = tr.twin_unusable;
s.parcels.per_run = tally([runs.n_parcels], 'parcels');
s.parcels.name_sets = numel(unique(cellfun(@(n) strjoin(sort(n), newline), {runs.names}, ...
    'UniformOutput', false)));
s.parcels.drop_rois = drop_rois;
s.volumes = volume_dist(T);
n_empty = cellfun(@numel, {runs.empty_names});
s.empty.runs_with_empty = sum(n_empty > 0);
s.empty.runs_by_n_empty = tally(n_empty(n_empty > 0), 'n_empty');
s.empty.by_parcel = parcel_counts(runs, {});
s.partial_nan_runs = sum([runs.partial]);                       % after drop_rois
s.partial_nan_runs_before_drop = sum([runs.partial_before_drop]);
Tm = [runs.T_motion];
s.censored_runs = sum(~isnan(Tm) & T < Tm);
s.longer_than_motion_runs = sum(~isnan(Tm) & T > Tm);
s.no_motion_file_runs = sum(isnan(Tm) & ~[runs.motion_unfetched]);
[iu, ~, ij] = unique({runs.subj});
s.ids_with_several_runs = sum(accumarray(ij(:), 1, [numel(iu) 1]) > 1);
f = floor_T;
f_note = 'min_volumes';
if isempty(f), f = 2 * min_tp; f_note = 'splithalf floor; min_volumes unset'; end
s.excluded.exclude_run_alone = s.empty.runs_with_empty;
s.excluded.drop_rois_and_exclude_run = sum([runs.empty_after_drop]);
s.excluded.length_floor = sum(T < f);
s.excluded.floor = f;
ex = false(1, N);
if strcmp(empty_policy, 'exclude_run'), ex = [runs.empty_after_drop]; end
if ~isempty(floor_T), ex = ex | T < floor_T; end
s.excluded.under_settings = sum(ex);
s.kept_under_settings = N - sum(ex);
s.settings = struct('drop_rois', {drop_rois}, 'empty_parcels', empty_policy, ...
    'min_volumes', min_volumes);

L = {};
L{end+1} = sprintf('%s survey: %d run(s), atlas %s', tag, n_found, atlas);
if unf.subject_list
    L{end+1} = '  NOT FETCHED: the subject list has no content: every matching run is surveyed';
end
if unf.runs_not_fully_checked > 0 || unf.atlas > 0
    L{end+1} = sprintf(['  NOT FETCHED: %d of %d run(s) could not be fully checked (%d not read: ' ...
        'the series has no content); files without content: series %d, sidecar %d, motion %d, ' ...
        'twin %d, atlas %d. Run `datalad get` and survey again.'], unf.runs_not_fully_checked, ...
        n_found, unf.runs_not_read, unf.series, unf.sidecar, unf.motion, unf.twin, unf.atlas);
end
L{end+1} = sprintf('  acq values among the matching runs (acq filter aside): %s', ...
    counts_text(s.acq_seen, 'acq', 'runs'));
if slist.used
    L{end+1} = sprintf(['  subject list: %d listed subject(s) found, %d listed with no file, ' ...
        '%d file(s) not listed'], slist.found, slist.missing, slist.files_not_listed);
end
L{end+1} = sprintf('  TR: %s; %d run(s) with no source TR', strjoin(arrayfun(@(k) ...
    sprintf('%g s: %d run(s)', s.tr.values(k), s.tr.runs(k)), 1:numel(s.tr.values), ...
    'UniformOutput', false), ', '), tr.counts(5));
L{end+1} = sprintf(['  TR sources: series sidecar %d, CIFTI twin %d, denoised json %d, ' ...
    'motion json %d, none %d; sidecar and twin disagree %d; twins without a step %d'], ...
    tr.counts, tr.disagree, tr.twin_unusable);
L{end+1} = sprintf('  parcels per run: %s (%d name set(s)); drop_rois: %d', strjoin(arrayfun(@(x) ...
    sprintf('%d: %d run(s)', x.parcels, x.runs), s.parcels.per_run, 'UniformOutput', false), ', '), ...
    s.parcels.name_sets, numel(drop_rois));
L{end+1} = sprintf('  volumes per run: %s', s.volumes.text);
L{end+1} = sprintf('  runs with an empty parcel: %d (%s)', s.empty.runs_with_empty, ...
    [strjoin(arrayfun(@(x) sprintf('%d empty: %d run(s)', x.n_empty, x.runs), s.empty.runs_by_n_empty, ...
    'UniformOutput', false), ', ') repmat('none', 1, isempty(s.empty.runs_by_n_empty))]);
L{end+1} = sprintf('  empty parcels, runs per parcel: %s', counts_text(s.empty.by_parcel, 'parcel', 'runs'));
L{end+1} = sprintf(['  partly-NaN runs %d (after drop_rois; %d before); censored runs %d; ' ...
    'runs longer than their motion file %d; runs without a motion file %d; ' ...
    'subject ids with several runs %d'], s.partial_nan_runs, s.partial_nan_runs_before_drop, ...
    s.censored_runs, s.longer_than_motion_runs, s.no_motion_file_runs, s.ids_with_several_runs);
L{end+1} = sprintf(['  excluded: exclude_run alone %d; drop_rois (%d parcel(s)) + exclude_run %d; ' ...
    'length floor (< %d volumes, %s) %d; under these settings %d, kept %d'], ...
    s.excluded.exclude_run_alone, numel(drop_rois), s.excluded.drop_rois_and_exclude_run, f, f_note, ...
    s.excluded.length_floor, s.excluded.under_settings, s.kept_under_settings);
s.lines = L;
for k = 1:numel(L), bcx_log(params, 1, '%s\n', L{k}); end
end

function f = atlas_files(folder, atlas)
% The atlas dseg.tsv files network_labels reads.
d = dir(fullfile(folder, 'atlases', ['atlas-' atlas], '**', '*_dseg.tsv'));
d = d(~[d.isdir]);
f = reshape(fullfile({d.folder}, {d.name}), 1, []);
end

function labels = network_labels(dsegs, roi_names)
% From the atlas dseg.tsv (a network column), else Schaefer-style names.
labels = {};
for k = 1:numel(dsegs)
    lines = regexp(fileread(dsegs{k}), '\r?\n', 'split');
    lines = lines(~cellfun(@isempty, strtrim(lines)));
    if numel(lines) < 2, continue; end
    hdr = strtrim(strsplit(lines{1}, sprintf('\t')));
    c_name = find(ismember(lower(hdr), {'name', 'label'}), 1);
    c_net  = find(ismember(lower(hdr), {'network_label', 'network', 'network_name', 'community'}), 1);
    if isempty(c_name) || isempty(c_net), continue; end
    rows = cellfun(@(s) strtrim(strsplit(s, sprintf('\t'))), lines(2:end), 'UniformOutput', false);
    rows = rows(cellfun(@numel, rows) >= max(c_name, c_net));
    nm  = cellfun(@(r) r{c_name}, rows, 'UniformOutput', false);
    net = cellfun(@(r) r{c_net},  rows, 'UniformOutput', false);
    [found, idx] = ismember(roi_names, nm);
    if all(found)
        labels = reshape(net(idx), 1, []);
        return
    end
end
tok = regexp(roi_names, '^\d+Networks_[LR]H_([A-Za-z]+)_', 'tokens', 'once');
if all(~cellfun(@isempty, tok))
    labels = reshape(cellfun(@(t) t{1}, tok, 'UniformOutput', false), 1, []);
end
end
