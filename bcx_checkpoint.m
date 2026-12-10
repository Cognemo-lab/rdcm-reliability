function [completed, ck_path] = bcx_checkpoint(params, action, token, completed_in)
%% Preamble
%{
Machine-readable checkpoint manager for the rDCM pipeline.

Purpose
-------
Tracks which grid cells (ROI set x subject) have already completed, so
interrupted runs can resume idempotently.

Checkpoint file format
----------------------
A '#' header line, then one token per line, as bcx_pipeline writes it:
  rs<i>_sub<jj>        (ROI set index, subject index, two digits or more)
Example:
  rs2_sub07

Lines that match neither that pattern nor the 3-part form rs<i>_snr<j>_sub<k>
of checkpoints written before SNR stopped being a grid axis are ignored on
read. This makes the file robust to partial writes and keeps a simple
append-only format.

Actions
-------
'init'  : resume from an existing checkpoint (one RESUME banner), or start a
          fresh checkpoint and a fresh pipeline log. A fresh start never
          overwrites an older pipeline log: it is renamed
          pipeline_<run_id>_<yyyymmdd_HHMMSS>.log (its last-modified time)
          and the new log names it.
'mark'  : append a completed token to disk and update the in-memory map
'query' : return the map (the live one if passed, else read from disk),
          writing nothing and logging nothing

The live map is passed back in as the 4th input:
  completed = bcx_checkpoint(params, 'mark', token, completed)
If it is missing or invalid, the map is rebuilt from disk.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
params       struct   Pipeline params. Required fields:
                     params.log.run_id
                     params.log.log_file
                     params.log.ck_file

action       char     'init' | 'mark' | 'query'

token        char     Token string, required for 'mark'

completed_in containers.Map (optional; required for fast/clean 'mark')
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
completed    containers.Map  completed-token set
ck_path      char            checkpoint file path
%}

%% --- Defaults -------------------------------------------------------
if nargin < 3, token = ''; end
if nargin < 4, completed_in = []; end

%% --- Validate params ------------------------------------------------
required_fields = {'run_id', 'log_file', 'ck_file'};
for f = 1:numel(required_fields)
    if ~isfield(params, 'log') || ~isfield(params.log, required_fields{f})
        error('bcx_checkpoint: params.log.%s is required.', required_fields{f});
    end
end

ck_path = params.log.ck_file;

%% --- Action router --------------------------------------------------
switch lower(action)

    case 'init'
        completed = local_load_or_init(params, ck_path);

    case 'mark'
        if isempty(token)
            error('bcx_checkpoint: token must be provided for ''mark'' action.');
        end

        % Prefer the live caller map if valid; otherwise rebuild from disk.
        if isa(completed_in, 'containers.Map')
            completed = completed_in;
        else
            completed = local_read_map_from_disk(ck_path);
            bcx_log(params, 1, ...
                'WARNING [checkpoint]: reconstructed in-memory map from disk before marking %s\n', ...
                token);
        end

        % Avoid duplicate appends if token is already present.
        if ~isKey(completed, token)
            completed(token) = true;

            fid = fopen(ck_path, 'a');
            if fid == -1
                error('bcx_checkpoint: cannot open checkpoint file for appending: %s', ck_path);
            end
            fprintf(fid, '%s\n', token);
            fclose(fid);

            bcx_log(params, 3, '  [checkpoint] marked: %s\n', token);
        else
            bcx_log(params, 3, '  [checkpoint] already marked: %s\n', token);
        end

    case 'query'
        if isa(completed_in, 'containers.Map')
            completed = completed_in;
        else
            completed = local_read_map_from_disk(ck_path);
        end

    otherwise
        error('bcx_checkpoint: unknown action ''%s''. Use init|mark|query.', action);
end

end

%% ===================================================================
function completed = local_load_or_init(params, ck_path)

if isfile(ck_path)
    % One banner, on a resume only (a fresh run logs FRESH RUN below).
    completed = local_read_map_from_disk(ck_path);
    bcx_log(params, 1, '------------------------------------------------------------\n');
    bcx_log(params, 1, ...
        'RESUME: checkpoint loaded (%d completed indices) at %s. Run ID: %s\n', ...
        completed.Count, datestr(now, 'yyyy-mm-dd HH:MM:SS'), params.log.run_id); %#ok<TNOW1,DATST>
    bcx_log(params, 1, '------------------------------------------------------------\n');
else
    completed = containers.Map('KeyType', 'char', 'ValueType', 'logical');

    fid = fopen(ck_path, 'w');
    if fid == -1
        error('bcx_checkpoint: cannot create checkpoint file: %s', ck_path);
    end
    fprintf(fid, '# brainconnx-estimate (rDCM) checkpoint | run_id: %s | created: %s\n', ...
        params.log.run_id, datestr(now, 'yyyy-mm-dd HH:MM:SS'));
    fclose(fid);

    % Keep an older pipeline log (a clean restart after deleting the
    % checkpoint): rename it, never overwrite it.
    kept_log = local_keep_old_log(params.log.log_file);

    fid2 = fopen(params.log.log_file, 'w');
    if fid2 == -1
        error('bcx_checkpoint: cannot create log file: %s', params.log.log_file);
    end
    fprintf(fid2, '# brainconnx-estimate (rDCM) pipeline log | run_id: %s | created: %s\n', ...
        params.log.run_id, datestr(now, 'yyyy-mm-dd HH:MM:SS'));
    fclose(fid2);

    bcx_log(params, 1, 'FRESH RUN. Run ID: %s\n', params.log.run_id);
    if ~isempty(kept_log)
        bcx_log(params, 1, 'Previous pipeline log kept as: %s\n', kept_log);
    end
end

end

%% ===================================================================
function kept = local_keep_old_log(log_file)
% Rename an existing log_file to <name>_<yyyymmdd_HHMMSS><ext>, stamped with
% its last-modified time (a counter is added if that name is taken). Returns
% the new path, or '' when there was nothing to keep.
kept = '';
if ~isfile(log_file), return; end
info = dir(log_file);
[folder, name, ext] = fileparts(log_file);
stamp = datestr(info.datenum, 'yyyymmdd_HHMMSS'); %#ok<DATST>
kept  = fullfile(folder, sprintf('%s_%s%s', name, stamp, ext));
k = 1;
while isfile(kept)
    k = k + 1;
    kept = fullfile(folder, sprintf('%s_%s_%d%s', name, stamp, k, ext));
end
[ok, msg] = movefile(log_file, kept);
if ~ok
    error('bcx_checkpoint: cannot keep the previous log %s: %s', log_file, msg);
end
end

%% ===================================================================
function completed = local_read_map_from_disk(ck_path)

completed = containers.Map('KeyType', 'char', 'ValueType', 'logical');

if ~isfile(ck_path)
    return
end

raw = fileread(ck_path);
if isempty(raw)
    return
end

lines = regexp(raw, '\r\n|\n|\r', 'split');
for i = 1:numel(lines)
    line_i = strtrim(lines{i});
    if isempty(line_i)
        continue
    end
    % Accept both 2D format (rs<i>_sub<j>) and legacy 3D format (rs<i>_snr<j>_sub<k>)
    if ~isempty(regexp(line_i, '^rs\d+_sub\d+$', 'once')) || ...
       ~isempty(regexp(line_i, '^rs\d+_snr\d+_sub\d+$', 'once'))
        completed(line_i) = true;
    end
end

end
