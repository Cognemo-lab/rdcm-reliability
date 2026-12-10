function sub_id = bcx_extract_subid(filename, pattern)
%% Preamble
%{
Extracts a subject identifier from a filename using a regex pattern.

Examples:
  bcx_extract_subid('sub-01_task-rest_bold.tsv', 'sub-[0-9]+')
    -> 'sub-01'
  bcx_extract_subid('sub-control01_ses-01_bold.tsv', 'sub-[a-z]+[0-9]+')
    -> 'sub-control01'

Set params.sub_id_pattern to control matching, e.g.:
  params.sub_id_pattern = 'sub-[0-9]+';      % numeric BIDS ids only
  params.sub_id_pattern = 'sub-[A-Za-z0-9]+'; % generic BIDS (default)

If no match is found, sub_id falls back to the filename stem (everything
before the first underscore or dot) with a warning
(bcx_extract_subid:noMatch) that names the pattern, not the id. In a run,
bcx_pipeline counts the fallbacks at the start, logs one warning with the
count (the ids only at params.verbose >= 2) and turns the per-call warning
off for the rest of the run.
---------------------------------------------------------------------------
INPUTS
---------------------------------------------------------------------------
filename:=  char — filename string (basename or full path)
pattern:=   char — MATLAB regexp pattern stored in params.sub_id_pattern
---------------------------------------------------------------------------
OUTPUTS
---------------------------------------------------------------------------
sub_id:=    char — matched subject identifier string
%}

[~, basename, ext] = fileparts(filename);
basename_full      = [basename ext];

tokens = regexp(basename_full, pattern, 'match');

if isempty(tokens)
    parts  = strsplit(basename_full, {'_', '.'});
    sub_id = parts{1};
    % No id in the message (it may be printed at any verbosity); a run
    % turns this warning off and bcx_pipeline logs one line with the count.
    warning('bcx_extract_subid:noMatch', ...
        ['Pattern "%s" (params.sub_id_pattern) did not match a subject id; it falls back ' ...
         'to the text before the first "_" or ".".'], pattern);
else
    sub_id = tokens{1};
end

end