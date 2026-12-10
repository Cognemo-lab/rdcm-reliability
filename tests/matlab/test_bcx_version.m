function tests = test_bcx_version
%% test_bcx_version — bcx_version and bcx_code_version's provenance (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Covers the version string, and
that bcx_code_version records a commit only for the top level of a git
repository: a folder (or a copy of the pipeline code) that is a plain
subfolder of an enclosing repository gives 'unavailable', not that
repository's commit. Synthetic repositories under tempname; the git tests
are skipped without git. TAPAS is not needed.
%}
% SPM's bundled FieldTrip compat folders shadow MATLAB's flip on some paths,
% which silently drops the first test file from runtests; one call lets
% FieldTrip remove its folder from the path (its own cleanup).
if ~startsWith(which('flip'), matlabroot)
    try
        flip({});
    catch
    end
end
tests = functiontests(localfunctions);
end

function setupOnce(tc)
here = fileparts(mfilename('fullpath'));
tc.TestData.code_root = fileparts(fileparts(here));
tc.applyFixture(matlab.unittest.fixtures.PathFixture(tc.TestData.code_root));
end

function setup(tc)
tc.TestData.root = tempname;
mkdir(tc.TestData.root);
end

function teardown(tc)
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

function hash = git_repo(tc, folder)
% A repository rooted at folder with one empty commit; its hash.
[st, ~] = system('git --version');
tc.assumeEqual(st, 0, 'git is not available');
[st, out] = system(sprintf(['git -C "%s" init -q && git -C "%s" -c user.name=t -c user.email=t@t ' ...
    'commit -q --allow-empty -m synthetic && git -C "%s" rev-parse HEAD'], folder, folder, folder));
tc.assumeEqual(st, 0, out);
hash = strtrim(out);
end

%% --- tests -----------------------------------------------------------------

function test_version_is_x_y_z(tc)
v = bcx_version();
tc.verifyClass(v, 'char');
tc.verifyMatches(v, '^\d+\.\d+\.\d+$');
end

function test_top_level_records_the_commit(tc)
hash = git_repo(tc, tc.TestData.root);
[h, d] = bcx_code_version(tc.TestData.root);
tc.verifyEqual(h, hash);
tc.verifyEqual(d, 'no');                       % untracked files do not count
end

function test_subfolder_of_a_repo_is_unavailable(tc)
git_repo(tc, tc.TestData.root);
sub = fullfile(tc.TestData.root, 'xcp_d');
mkdir(sub);
[h, d] = bcx_code_version(sub);
tc.verifyEqual(h, 'unavailable');
tc.verifyEqual(d, 'unavailable');
end

function test_code_copied_into_a_repo_is_unavailable(tc)
% The pipeline code as a plain folder inside someone else's repository: the
% default call (the folder holding bcx_pipeline.m) must not report that
% repository's commit.
git_repo(tc, tc.TestData.root);
code = fullfile(tc.TestData.root, 'tools', 'bcx');
mkdir(code);
copyfile(fullfile(tc.TestData.code_root, 'bcx_pipeline.m'), code);
tc.applyFixture(matlab.unittest.fixtures.PathFixture(code));
tc.assumeEqual(fileparts(which('bcx_pipeline')), code);
[h, d] = bcx_code_version();
tc.verifyEqual(h, 'unavailable');
tc.verifyEqual(d, 'unavailable');
end

function test_no_repository_is_unavailable(tc)
[h, d] = bcx_code_version(tc.TestData.root);   % tempname is not a checkout
tc.verifyEqual(h, 'unavailable');
tc.verifyEqual(d, 'unavailable');
tc.verifyEqual(bcx_code_version(fullfile(tc.TestData.root, 'missing')), 'unavailable');
end
