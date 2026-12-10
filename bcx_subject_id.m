function [ids, ids_raw] = bcx_subject_id(varargin)
%% bcx_subject_id — the export's subject-id rule, shared by the three exporters
%{
  sub_id = bcx_subject_id(sub_raw, params)
      The rule on one raw id string (a cell's .subj, or the converter's
      data.subject_ids entry): the first match of params.sub_id_pattern
      (default 'sub-[A-Za-z0-9]+'; bcx_extract_subid, which falls back to the
      name up to the first '_' or '.' with a warning when nothing matches),
      then, when params.input.ses_in_id is true, '_' plus the first
      'ses-<x>' in sub_raw (x = letters and digits), unless the match already
      holds it. That is the id the converters build (bcx_convert_common
      'subid'), so the session the converter kept is kept here too.
  [ids, ids_raw] = bcx_subject_id(results, i_rs, params, rs_label)
      The subject_id and subject_id_raw of every row of ROI set i_rs
      (results.qc{i_rs}.N_subs rows), as bcx_export_ec, bcx_export_fc and
      bcx_export_splithalf write them, so the rows of ec_ / fc_ / fc1_ /
      fc2_ / a1_ / a2_ / qc_metrics_ line up. Error
      bcx_subject_id:duplicateId when two rows get the same id: the export
      is refused before it writes a file (bcx_pipeline refuses the same
      configuration before the run starts; this is the backstop for a
      direct call). The message gives counts and rs_label, never an id.

Raw id of a row: the .subj of the first non-empty cell among results.grid,
.sh, .fc, .fit for that row; else results.qc{i_rs}.subject_ids; else the
placeholder MISSING_sub<row>, which is its own raw id.

WHY THE PATTERN IS RE-APPLIED. A raw id can carry a condition suffix (a
custom converter's 'sub-01_condB'), which the pattern strips on purpose: a
paired design loads the bundles of two conditions (two runs) and joins them
on the SAME subject_id. subject_id_raw keeps the suffix. With ses_in_id true
the session is part of the subject's identity within one run (two sessions
of one subject are two rows), so it is kept; such ids pair across runs only
with runs that also set ses_in_id. To pair the sessions of one subject
across runs (one run per session), leave ses_in_id false.
%}

if nargin == 2
    ids = one_id(varargin{1}, varargin{2});
    return
end
narginchk(4, 4);
[results, i_rs, params, rs_label] = varargin{:};

N_subs  = results.qc{i_rs}.N_subs;
ids     = cell(N_subs, 1);
ids_raw = cell(N_subs, 1);
for i_sub = 1:N_subs
    sub_raw = raw_id(results, i_rs, i_sub);
    if isempty(sub_raw)
        ids{i_sub}     = sprintf('MISSING_sub%02d', i_sub);
        ids_raw{i_sub} = ids{i_sub};
    else
        ids{i_sub}     = one_id(sub_raw, params);
        ids_raw{i_sub} = sub_raw;
    end
end

[u, ~, j] = unique(ids);
if numel(u) < N_subs
    n = accumarray(j(:), 1);
    error('bcx_subject_id:duplicateId', ['bcx_subject_id: ROI set "%s": %d subject id(s) ' ...
        'are shared by %d of the %d rows, so the bundle''s join key would not be unique; ' ...
        'nothing was exported. Set params.sub_id_pattern (or params.input.ses_in_id = true ' ...
        'for several sessions of one subject) so that every row gets its own id.'], ...
        rs_label, sum(n > 1), sum(n(n > 1)), N_subs);
end
end

%% ====================================================================

function sub_id = one_id(sub_raw, params)
pattern = 'sub-[A-Za-z0-9]+';
if isfield(params, 'sub_id_pattern') && ~isempty(params.sub_id_pattern)
    pattern = params.sub_id_pattern;
end
sub_id = bcx_extract_subid(sub_raw, pattern);
if isfield(params, 'input') && isfield(params.input, 'ses_in_id') ...
        && ~isempty(params.input.ses_in_id) && params.input.ses_in_id
    ses = regexp(sub_raw, 'ses-[A-Za-z0-9]+', 'match', 'once');
    if ~isempty(ses) && ~contains(sub_id, ses)
        sub_id = [sub_id '_' ses];
    end
end
end

function sub_raw = raw_id(results, i_rs, i_sub)
sub_raw = '';
cand = {'grid', 'sh', 'fc', 'fit'};
for c = 1:numel(cand)
    f = cand{c};
    if ~isfield(results, f), continue; end
    cell_i = results.(f){i_rs, i_sub};
    if ~isempty(cell_i) && isstruct(cell_i) && isfield(cell_i, 'subj') ...
            && ~isempty(cell_i.subj)
        sub_raw = cell_i.subj;
        return
    end
end
qc_cell = results.qc{i_rs};
if isfield(qc_cell, 'subject_ids') && numel(qc_cell.subject_ids) >= i_sub
    sub_raw = qc_cell.subject_ids{i_sub};
end
end
