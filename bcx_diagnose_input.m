function data = bcx_diagnose_input(data, params)
%% bcx_diagnose_input — validate, diagnose, and trim rDCM input data
%{
Always called from bcx_setup immediately after the input converter
(params.convert_input_fn). Converter functions produce the minimal data contract; this
function handles all format-agnostic work that would otherwise have to
be duplicated across converters.

Responsibilities:
  1. Apply format-agnostic defaults (verbose, log_mode, params.log)
  2. Validate the minimal data contract from the converter
  3. Diagnose each subject's timeseries for problematic ROIs
  4. Apply the configured exclusion strategy (exclude_ROI / exclude_sub)
  5. Trim data.Yall and data.all_roi_names to retained entries
  6. Append bookkeeping structs (data.subs, data.ROIs)
  7. Save the enriched data struct to params.filenames.data_mat

MINIMAL INPUT CONTRACT (produced by the converter):
  data.Yall          {1 x N_subs} cell, each entry:
    .y               [N_t x N_ROI] double
    .dt              TR in seconds
    .name            {1 x N_ROI} ROI label cell
    .subj            subject ID string
  data.all_roi_names {1 x N_ROI} cell
  data.subject_ids   {1 x N_subs} cell

OUTPUT: enriched data struct, adding:
  data.subs.subs_all      struct with .name — all subjects before diagnosis
  data.subs.subs_problem  struct with .bool, .name — subjects with problems
  data.subs.subs_input    struct with .bool, .name — subjects kept
  data.ROIs.ROIs_all      struct with .name — all ROIs before diagnosis
  data.ROIs.ROIs_problem  struct with .bool, .name — ROIs flagged
  data.ROIs.ROIs_input    struct with .bool, .name — ROIs kept
  data.Yall               trimmed to retained subjects x retained ROIs
  data.all_roi_names      trimmed to retained ROIs
  data.subject_ids        trimmed to retained subjects

A ROI is flagged as problematic in a given subject if its column is:
  - entirely non-finite (all NaN or all Inf)
  - entirely zero
  - zero-variance
A single occurrence across any subject flags the ROI (exclude_ROI)
or that subject (exclude_sub).

Near-constant columns (variance below 1e-12 x the subject's median ROI
variance, not already flagged) are WARNED (bcx_diagnose_input:nearConstant,
logged), not excluded. The log gives, per problem ROI, the number of
subjects that flagged it (counts, no ids).

Contract errors carry ids bcx_diagnose_input:<id> (missingField,
noSubjects, noROIs, subjectCount, emptyCell, missingYField, badY, badDt,
columnCount, subjectIdMismatch: subject_ids{i} must equal Yall{i}.subj).
Subject ids appear in messages only at params.verbose >= 2.

Errors, not flags (rDCM cannot use these data, whatever the strategy):
  - a column that is PARTLY NaN/Inf          (bcx_diagnose_input:partialNaN)
  - a Y.dt differing from params.rdcm.dt by more than 1 ms: Y.dt is the TR
    TAPAS uses                               (bcx_diagnose_input:trMismatch)

params.diagnose_ROIs controls strategy:
  'exclude_ROI' — remove problem ROIs, keep all subjects (default)
  'exclude_sub' — remove subjects with any problem ROI, keep all ROIs
%}

%% ===================================================================
% FORMAT-AGNOSTIC DEFAULTS (owned here, not in converters)
%% ===================================================================

if ~isfield(params, 'diagnose_ROIs') || isempty(params.diagnose_ROIs)
    params.diagnose_ROIs = 'exclude_ROI';
end
if ~isfield(params, 'verbose'),  params.verbose  = 2;      end
if ~isfield(params, 'log_mode'), params.log_mode = 'both'; end

if ~isfield(params, 'log') || ~isfield(params.log, 'log_file')
    if ~isfolder(params.dirs.logs), mkdir(params.dirs.logs); end
    params.log.log_file = fullfile(params.dirs.logs, ...
        sprintf('diagnose_input_%s.log', datestr(now, 'yyyymmdd_HHMMSS')));
    params.log.run_id = 'diagnose_input';
end

bcx_log(params, 1, '=== bcx_diagnose_input ===\n');
bcx_log(params, 1, 'diagnose_ROIs strategy: %s\n', params.diagnose_ROIs);

%% ===================================================================
% VALIDATE MINIMAL CONTRACT
%% ===================================================================

required_top = {'Yall', 'all_roi_names', 'subject_ids'};
for f = 1:numel(required_top)
    if ~isfield(data, required_top{f})
        error('bcx_diagnose_input:missingField', ['bcx_diagnose_input: data.%s is missing.\n' ...
               'The converter (params.convert_input_fn) must produce: Yall, all_roi_names, subject_ids.'], ...
            required_top{f});
    end
end

N_subs = numel(data.Yall);
N_ROI  = numel(data.all_roi_names);

if N_subs == 0
    error('bcx_diagnose_input:noSubjects', 'bcx_diagnose_input: data.Yall is empty.');
end
if N_ROI == 0
    error('bcx_diagnose_input:noROIs', 'bcx_diagnose_input: data.all_roi_names is empty.');
end
if numel(data.subject_ids) ~= N_subs
    error('bcx_diagnose_input:subjectCount', ...
        'bcx_diagnose_input: subject_ids has %d entries but Yall has %d cells.', ...
        numel(data.subject_ids), N_subs);
end

required_y = {'y', 'dt', 'name', 'subj'};
for i = 1:N_subs
    Y_i = data.Yall{i};
    if isempty(Y_i)
        who = '';
        if params.verbose >= 2, who = sprintf(' (subject "%s" had no data)', data.subject_ids{i}); end
        error('bcx_diagnose_input:emptyCell', 'bcx_diagnose_input: data.Yall{%d} is empty%s.', i, who);
    end
    for f = 1:numel(required_y)
        if ~isfield(Y_i, required_y{f})
            error('bcx_diagnose_input:missingYField', ...
                'bcx_diagnose_input: data.Yall{%d} missing field ".%s".', i, required_y{f});
        end
    end
    if ~isnumeric(Y_i.y) || ~ismatrix(Y_i.y)
        error('bcx_diagnose_input:badY', ...
            'bcx_diagnose_input: data.Yall{%d}.y must be a 2-D numeric matrix.', i);
    end
    if ~isnumeric(Y_i.dt) || ~isscalar(Y_i.dt) || ~(Y_i.dt > 0)
        error('bcx_diagnose_input:badDt', ...
            'bcx_diagnose_input: data.Yall{%d}.dt must be the TR in seconds (a positive scalar).', i);
    end
    if size(Y_i.y, 2) ~= N_ROI
        error('bcx_diagnose_input:columnCount', ['bcx_diagnose_input: Yall{%d}.y has %d columns but ' ...
               'all_roi_names has %d entries.'], i, size(Y_i.y, 2), N_ROI);
    end
end

% subject_ids{i} must be Yall{i}.subj: the later steps read Y.subj, the
% bookkeeping (data.subs) reads subject_ids, and they must name the same
% subject. Counts only (no id) in the message.
same = cellfun(@(Y, id) isequal(char(Y.subj), char(id)), data.Yall, ...
    reshape(data.subject_ids, size(data.Yall)));
if ~all(same)
    error('bcx_diagnose_input:subjectIdMismatch', ['bcx_diagnose_input: data.subject_ids ' ...
        'differs from data.Yall{i}.subj in %d of %d subjects (first: subject %d). The ' ...
        'converter must set subject_ids{i} = Yall{i}.subj.'], sum(~same), N_subs, find(~same, 1));
end

bcx_log(params, 1, 'Found %d subjects, %d ROIs.\n', N_subs, N_ROI);

%% ===================================================================
% TR CHECK: Y.dt (what TAPAS uses) must equal params.rdcm.dt
%% ===================================================================

if ~isfield(params, 'rdcm') || ~isfield(params.rdcm, 'dt') || isempty(params.rdcm.dt) ...
        || ~(params.rdcm.dt > 0)
    error('bcx_diagnose_input:noTR', ['bcx_diagnose_input: params.rdcm.dt is not set ' ...
        '(it must be the data TR in seconds, > 0).']);
end
dts    = cellfun(@(Y) double(Y.dt), data.Yall);
bad_tr = abs(dts - params.rdcm.dt) > 1e-3;
if any(bad_tr)
    error('bcx_diagnose_input:trMismatch', ['bcx_diagnose_input: %d of %d subjects have a TR ' ...
        '(Y.dt) that differs from params.rdcm.dt by more than 1 ms: Y.dt = %s s, ' ...
        'params.rdcm.dt = %g s. TAPAS uses Y.dt: set params.rdcm.dt to the data TR, ' ...
        'or fix the converter.'], sum(bad_tr), N_subs, ...
        strjoin(arrayfun(@(v) sprintf('%g', v), unique(dts(bad_tr)), 'UniformOutput', false), ', '), ...
        params.rdcm.dt);
end

%% ===================================================================
% STEP 1: DIAGNOSE ROIs ACROSS SUBJECTS
%% ===================================================================

bcx_log(params, 1, 'Step 1: Diagnosing ROIs across subjects...\n');

ROIs_problem_bool = false(1, N_ROI);
subs_problem_bool = false(N_subs, 1);
partial_nan       = false(N_subs, N_ROI);
n_flagged         = zeros(1, N_ROI);     % subjects that flag each ROI
near_const        = false(N_subs, N_ROI);
NEAR_CONST_REL    = 1e-12;               % relative variance tolerance (R87)

for i = 1:N_subs
    ts_i           = data.Yall{i}.y;
    problem_mask_i = false(1, N_ROI);
    nonfin_i       = ~isfinite(ts_i);
    partial_nan(i, :) = any(nonfin_i, 1) & ~all(nonfin_i, 1);

    v_i = zeros(1, N_ROI);
    for r = 1:N_ROI
        col = ts_i(:, r);
        v_i(r) = var(double(col));
        if all(~isfinite(col)) || all(col == 0) || v_i(r) == 0
            problem_mask_i(r) = true;
        end
    end
    % Near-constant: a variance below NEAR_CONST_REL x the median variance
    % of this subject's finite, non-flagged columns (one value plus rounding
    % noise). Warned, not excluded.
    ok_v = isfinite(v_i) & ~problem_mask_i;
    if any(ok_v)
        near_const(i, :) = ok_v & v_i < NEAR_CONST_REL * median(v_i(ok_v));
    end
    n_flagged = n_flagged + problem_mask_i;

    if any(problem_mask_i)
        subs_problem_bool(i)             = true;
        ROIs_problem_bool(problem_mask_i) = true;
        bcx_log(params, 2, '  Subject %s: %d problem ROI(s): %s\n', ...
            data.subject_ids{i}, sum(problem_mask_i), ...
            strjoin(data.all_roi_names(problem_mask_i), ', '));
    end
end

% A partly-NaN column cannot be estimated and is not dropped by either
% strategy: stop here (an all-NaN column is flagged above and dropped).
if any(partial_nan(:))
    first_roi = find(any(partial_nan, 1), 1);
    error('bcx_diagnose_input:partialNaN', ['bcx_diagnose_input: %d column(s) in %d of %d ' ...
        'subject(s) are partly NaN/Inf (first: ROI "%s"). rDCM needs complete series; ' ...
        'all-NaN ROIs are dropped (exclude_ROI), partly-NaN ones are not: fix them upstream ' ...
        'or in the converter.'], nnz(partial_nan), sum(any(partial_nan, 2)), N_subs, ...
        data.all_roi_names{first_roi});
end

subs_all.name        = data.subject_ids;
ROIs_all.name        = data.all_roi_names;
ROIs_problem.bool    = ROIs_problem_bool;
ROIs_problem.name    = data.all_roi_names(ROIs_problem_bool);
subs_problem.bool    = subs_problem_bool;
subs_problem.name    = data.subject_ids(subs_problem_bool);

bcx_log(params, 1, 'Diagnosis complete: %d problem ROI(s), %d problem subject(s).\n', ...
    sum(ROIs_problem_bool), sum(subs_problem_bool));
if any(ROIs_problem_bool)
    % Per problem ROI, the number of subjects that flag it (no ids): under
    % exclude_ROI one subject's empty ROI removes it from the whole cohort.
    idx = find(ROIs_problem_bool);
    bcx_log(params, 1, 'Problem ROIs (subjects flagging each, of %d): %s\n', N_subs, ...
        strjoin(arrayfun(@(r) sprintf('%s %d', data.all_roi_names{r}, n_flagged(r)), idx, ...
        'UniformOutput', false), ', '));
end
if any(near_const(:))
    nc_roi = find(any(near_const, 1));
    msg = sprintf(['bcx_diagnose_input: %d column(s) in %d of %d subject(s) are near-constant ' ...
        '(variance below %g x the subject''s median ROI variance; ROIs: %s). They are not ' ...
        'excluded: check them upstream.'], nnz(near_const), sum(any(near_const, 2)), N_subs, ...
        NEAR_CONST_REL, strjoin(arrayfun(@(r) sprintf('%s (%d subjects)', data.all_roi_names{r}, ...
        sum(near_const(:, r))), nc_roi, 'UniformOutput', false), ', '));
    warning('bcx_diagnose_input:nearConstant', '%s', msg);
    bcx_log(params, 1, 'WARNING: %s\n', msg);
end

%% ===================================================================
% STEP 2: APPLY EXCLUSION STRATEGY
%% ===================================================================

switch lower(params.diagnose_ROIs)
    case 'exclude_roi'
        ROIs_input.bool = ~ROIs_problem_bool;
        ROIs_input.name = data.all_roi_names(ROIs_input.bool);
        subs_input.bool = true(N_subs, 1);
        subs_input.name = data.subject_ids;
        bcx_log(params, 1, 'Strategy: excluding %d ROI(s), keeping all %d subjects.\n', ...
            sum(ROIs_problem_bool), N_subs);

    case 'exclude_sub'
        subs_input.bool = ~subs_problem_bool;
        subs_input.name = data.subject_ids(subs_input.bool);
        ROIs_input.bool = true(1, N_ROI);
        ROIs_input.name = data.all_roi_names;
        bcx_log(params, 1, 'Strategy: excluding %d subject(s), keeping all %d ROIs.\n', ...
            sum(subs_problem_bool), N_ROI);

    otherwise
        error('bcx_diagnose_input:badStrategy', ['bcx_diagnose_input: unknown diagnose_ROIs value "%s". ' ...
               'Use ''exclude_ROI'' or ''exclude_sub''.'], params.diagnose_ROIs);
end

if sum(subs_input.bool) == 0
    error('bcx_diagnose_input:noSubjectsLeft', 'bcx_diagnose_input: no subjects remain after diagnosis. Check your data.');
end
if sum(ROIs_input.bool) == 0
    error('bcx_diagnose_input:noROIsLeft', 'bcx_diagnose_input: no ROIs remain after diagnosis. Check your data.');
end

%% ===================================================================
% STEP 3: TRIM Yall AND all_roi_names
%% ===================================================================

subs_keep_idx = find(subs_input.bool);
roi_keep_idx  = find(ROIs_input.bool);
N_subs_out    = numel(subs_keep_idx);

bcx_log(params, 1, 'Step 2: Assembling Y structs (%d subjects, %d ROIs)...\n', ...
    N_subs_out, sum(ROIs_input.bool));

Yall_out        = cell(1, N_subs_out);
subject_ids_out = cell(1, N_subs_out);

for k = 1:N_subs_out
    i     = subs_keep_idx(k);
    Y_old = data.Yall{i};

    Y_new.y    = Y_old.y(:, roi_keep_idx);
    Y_new.dt   = Y_old.dt;
    Y_new.name = ROIs_input.name;
    Y_new.subj = Y_old.subj;

    Yall_out{k}        = Y_new;
    subject_ids_out{k} = Y_old.subj;

    bcx_log(params, 2, '  Assembled %s  [%d TRs x %d ROIs]\n', ...
        Y_old.subj, size(Y_new.y, 1), size(Y_new.y, 2));
end

%% ===================================================================
% WRITE BACK AND SAVE
%% ===================================================================

data.Yall              = Yall_out;
data.all_roi_names     = ROIs_input.name;
data.subject_ids       = subject_ids_out;
data.subs.subs_all     = subs_all;
data.subs.subs_problem = subs_problem;
data.subs.subs_input   = subs_input;
data.ROIs.ROIs_all     = ROIs_all;
data.ROIs.ROIs_problem = ROIs_problem;
data.ROIs.ROIs_input   = ROIs_input;

out_path = fullfile(params.dirs.output, params.filenames.data_mat);
if ~isfolder(params.dirs.output), mkdir(params.dirs.output); end
save(out_path, 'data', '-v7.3');

bcx_log(params, 1, 'data struct saved to:\n  %s\n', out_path);
bcx_log(params, 1, '  %d subjects, %d ROIs, %g s TR\n', ...
    N_subs_out, numel(ROIs_input.name), data.Yall{1}.dt);
bcx_log(params, 1, '=== bcx_diagnose_input complete ===\n\n');

end
