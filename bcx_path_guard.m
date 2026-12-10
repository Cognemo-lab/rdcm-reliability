function notes = bcx_path_guard(params)
%% bcx_path_guard — undo FieldTrip compat folders that shadow MATLAB functions
%{
  notes = bcx_path_guard()         check and clean; return the log lines
  notes = bcx_path_guard(params)   the same, and log each line (bcx_log)

SPM12 ships FieldTrip's external/fieldtrip/compat/matlablt*/ folders:
replacements for functions MATLAB added after R2013b-R2017b. On a newer
MATLAB they shadow the real ones. Each replacement removes its own folder
from the path the first time it is called, and flip's replacement then
errors once; legend and colorbar reach flip (through flipud), so the first
QC figure of a session fails.

For each name below, while which(name) is a copy in a FieldTrip compat
folder (a folder matching */compat/matlablt*, outside matlabroot), this
calls the shadowing function once with a harmless argument, inside
try/catch and with warnings off: FieldTrip's own clean-up removes its
folder. A copy of the name anywhere else (a user's or another toolbox's) is
neither called nor reported. Nothing else is added to or removed from
the path. Each folder that went is one line in notes ('Path guard:
removed ...'); a name still shadowed afterwards warns
bcx_path_guard:shadowed, naming the folder to take off the path. FieldTrip
spreads the names over several folders (flip and istable in matlablt2013b,
isfile and isfolder in matlablt2017b, contains / startsWith / endsWith /
newline / pad in matlablt2016b), so one flip({}) call is not enough.

Called at the start of bcx_setup, bcx_run, bcx_pipeline, bcx_visual_qc and
bcx_plot_qc_distributions; once a folder is gone the later calls find
nothing. Never raises an error.
%}

% name, then a harmless argument list for the one call
checks = { ...
    'flip',       {{}}; ...
    'istable',    {[]}; ...
    'isfile',     {''}; ...
    'isfolder',   {''}; ...
    'contains',   {'', ''}; ...
    'startsWith', {'', ''}; ...
    'endsWith',   {'', ''}; ...
    'newline',    {}; ...
    'pad',        {''}};

notes = {};
for k = 1:size(checks, 1)
    name = checks{k, 1};
    w = which(name);
    while is_shadowed(w)
        folder = fileparts(w);
        ws = warning('off', 'all');
        try
            feval(name, checks{k, 2}{:});
        catch
        end
        warning(ws);
        w_after = which(name);
        if strcmp(w_after, w)
            warning('bcx_path_guard:shadowed', ...
                ['bcx_path_guard: %s is shadowed by a copy that did not remove itself ' ...
                 'from the path; QC figures may fail. Take this folder off the MATLAB ' ...
                 'path:\n  %s'], name, folder);
            break
        end
        notes{end+1} = sprintf(['Path guard: removed %s from the MATLAB path for ' ...
            'this session (it shadowed MATLAB''s %s).'], folder, name); %#ok<AGROW>
        w = w_after;
    end
end

if nargin >= 1 && ~isempty(params)
    for k = 1:numel(notes)
        bcx_log(params, 1, '%s\n', notes{k});
    end
end
end

function tf = is_shadowed(w)
% True for an m-file outside MATLAB's own folder that sits in a FieldTrip
% compat folder (.../compat/matlablt<release>/). A user's or another
% toolbox's own copy of the name is left alone: it is never called here.
% Built-ins print as 'built-in (<matlabroot>/...)'; a name MATLAB lacks
% gives ''.
tf = ~isempty(w) && ~strncmp(w, matlabroot, numel(matlabroot)) && ...
     ~strncmp(w, 'built-in', 8) && ...
     ~isempty(regexp(fileparts(w), '[\\/]compat[\\/]matlablt[^\\/]*$', 'once'));
end
