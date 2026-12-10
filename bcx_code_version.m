function [hash, dirty] = bcx_code_version(folder)
%% bcx_code_version — git commit and dirty flag of a folder (best effort)
%{
  [hash, dirty] = bcx_code_version()
      The pipeline code: the folder holding bcx_pipeline.m (not the current
      folder; on a cluster that is the output folder).
  [hash, dirty] = bcx_code_version(folder)
      The git repository rooted at folder (e.g. a DataLad dataset).

hash is the full commit; dirty is 'yes' / 'no': 'yes' when tracked files
differ from that commit, or when an untracked bcx_*.m file sits in the
folder itself (it is on the MATLAB path and runs, but is not in the
commit). Other untracked files (a user's set_params.m, job scripts) and
untracked files in subfolders do not count. Both are 'unavailable' on any
failure (no git, the folder is not in a repository, etc.); it never raises
an error. Used by bcx_export_manifest and by the input converters'
provenance record.

The folder must be the top level of its repository. A plain folder inside
someone else's repository (the code copied into a project repo, an XCP-D
folder inside a larger one) gives 'unavailable', not that repository's
commit, which would not describe the folder. The version that holds without
git is bcx_version.
%}

hash  = 'unavailable';
dirty = 'unavailable';
try
    if nargin < 1 || isempty(folder)
        folder = fileparts(which('bcx_pipeline'));
    end
    if isempty(folder) || ~isfolder(folder), return; end
    % No shell redirection: system captures stderr in result, and a nonzero
    % status already means "not available" (cmd.exe has no /dev/null).
    git = sprintf('git -C "%s" ', folder);
    % --show-prefix is the folder's path below the top level: empty only at
    % the top level (no path comparison, so /var vs /private/var is moot).
    [status, result] = system([git 'rev-parse --show-prefix']);
    if status ~= 0 || ~isempty(strtrim(result)), return; end
    [status, result] = system([git 'rev-parse HEAD']);
    result = strtrim(result);
    if status ~= 0 || isempty(regexp(result, '^[0-9a-f]{40,64}$', 'once')), return; end
    hash = result;
    [status, result] = system([git 'status --porcelain --untracked-files=no']);
    if status ~= 0, return; end
    if ~isempty(strtrim(result)), dirty = 'yes'; return; end
    % Untracked (or ignored) bcx_*.m files in the folder itself
    [status, result] = system([git 'ls-files --others -- ":(glob)bcx_*.m"']);
    if status ~= 0, return; end
    names = strtrim(strsplit(strtrim(result), newline));
    if any(~cellfun(@isempty, regexp(names, '^bcx_[^/\\]*\.m$', 'once')))
        dirty = 'yes';
    else
        dirty = 'no';
    end
catch
end
end
