function tests = test_bcx_cifti_series_step
%% test_bcx_cifti_series_step — the header-only CIFTI-2 series-step reader (matlab.unittest)
%{
Run with the suite: runtests('tests/matlab'). Hand-made .ptseries.nii
headers from bcx_test_fixtures('ptseries'), written under tempname.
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
tc.applyFixture(matlab.unittest.fixtures.PathFixture(fileparts(fileparts(here))));
tc.applyFixture(matlab.unittest.fixtures.PathFixture(here));
end

function setup(tc)
tc.TestData.root = tempname;
mkdir(tc.TestData.root);
tc.TestData.names = {'A', 'B', 'C'};
end

function teardown(tc)
if isfolder(tc.TestData.root), rmdir(tc.TestData.root, 's'); end
end

function f = make(tc, name, opts)
f = fullfile(tc.TestData.root, [name '.ptseries.nii']);
bcx_test_fixtures('ptseries', f, 50, tc.TestData.names, opts);
end

function test_exponent_scales_the_step(tc)
[step, why] = bcx_cifti_series_step(make(tc, 'ms', struct('step', 800, 'exponent', -3)));
tc.verifyEqual(step, 0.8, 'AbsTol', 1e-12);
tc.verifyEmpty(why);
end

function test_plain_seconds_both_byte_orders(tc)
tc.verifyEqual(bcx_cifti_series_step(make(tc, 'le', struct('step', 0.72))), 0.72, 'AbsTol', 1e-12);
tc.verifyEqual(bcx_cifti_series_step(make(tc, 'be', struct('step', 0.72, 'endian', 'b'))), 0.72, 'AbsTol', 1e-12);
end

function test_header_only_no_data_block(tc)
% The file ends at vox_offset: the reader never touches the data block.
f = make(tc, 'nodata', struct('step', 2, 'no_data', true));
d = dir(f);
[step, why] = bcx_cifti_series_step(f);
tc.verifyEqual(step, 2);
tc.verifyEmpty(why);
full = make(tc, 'withdata', struct('step', 2));
tc.verifyGreaterThan(dir(full).bytes, d.bytes);
end

function test_missing_series_map_is_nan(tc)
[step, why] = bcx_cifti_series_step(make(tc, 'scalars', struct('no_series', true)));
tc.verifyTrue(isnan(step));
tc.verifyEqual(why, 'no series map');
end

function test_unknown_unit_is_nan(tc)
[step, why] = bcx_cifti_series_step(make(tc, 'hz', struct('unit', 'HERTZ')));
tc.verifyTrue(isnan(step));
tc.verifyEqual(why, 'series unit HERTZ');
end

function test_not_cifti_is_nan_never_an_error(tc)
[step, why] = bcx_cifti_series_step(make(tc, 'noext', struct('no_ext', true)));
tc.verifyTrue(isnan(step));
tc.verifyEqual(why, 'no CIFTI-2 extension');
f = fullfile(tc.TestData.root, 'text.ptseries.nii');
fid = fopen(f, 'w');
fprintf(fid, 'not a NIfTI file\n');
fclose(fid);
[step, why] = bcx_cifti_series_step(f);
tc.verifyTrue(isnan(step));
tc.verifyEqual(why, 'not a NIfTI-2 file');
[step, why] = bcx_cifti_series_step(fullfile(tc.TestData.root, 'missing.ptseries.nii'));
tc.verifyTrue(isnan(step));
tc.verifyEqual(why, 'cannot open');
end
