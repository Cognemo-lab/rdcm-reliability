function out = bcx_test_fixtures(kind, varargin)
%% bcx_test_fixtures — synthetic inputs for the converter tests (tests/matlab/test_*.m)
%{
Writes SYNTHETIC input layouts into a folder the caller made under
tempname, and returns what the converters should read back. Reads no data.

  params = bcx_test_fixtures('params', root)
      Base params for a converter run under root (log to a file, verbose 1).
  truth = bcx_test_fixtures('xcpd', root, opts)
      An XCP-D tree root/xcp_d: 3 subjects x 10 parcels x 120 volumes, TR
      0.8 s. opts (all optional): gen (1 | 2 | 3, the naming generation;
      default 3), permute_sub, censor_sub, allnan_sub, partialnan_sub,
      two_runs_sub, tr_sub (that subject's sidecar says 2.0 s), tr_where
      ('series' | 'denoised' | 'motion' | 'none'; default 'series'),
      no_motion (true: no motion files), dseg (true: write an atlas dseg.tsv
      with a network column), ses (true: ses-01 folders).
  truth = bcx_test_fixtures('xcpd_ses', root, opts)
      An XCP-D 0.10-style tree root/xcp_d: 4 subjects x 2 sessions (ses-1,
      ses-2), task rest, acq-800, atlas 4S20Parcels (20 parcels), 120-160
      volumes, seg- naming, plus one run acq-800VARIANTNumVolumes (sub-05,
      ses-1). Sidecars hold ONLY SamplingFrequency: "TR" and Sources; a
      .ptseries.nii twin (_den-91k_) beside each TSV carries the TR (0.8 s);
      motion files; dataset_description.json with GeneratedBy. opts (all
      optional): empty (Cerebellum_1 empty in 3 ses-1 runs, sub-01..03, and
      7Networks_RH_Default_2 also empty in sub-03 ses-1), step (twin step,
      s), ms (true: the step written as milliseconds, SeriesExponent -3),
      step_run ([sub ses step]: one twin differs), unit (twin SeriesUnit),
      no_twin, sidecar_tr (a numeric RepetitionTime in every sidecar),
      noacq_run (true: also sub-06 ses-1 without an acq entity), list
      (true: root/subjects.txt lists sub-01, 02, sub-03 and sub-09, with a
      comment and a blank line).
      truth: .names, .Y {ses, sub} [T x 20], .T [2 x 5] (NaN = no run),
      .files {ses, sub} (the TSV paths), .empty_parcel, .empty_parcel2.
  out = bcx_test_fixtures('ptseries', path, T, names, opts)
      A minimal CIFTI-2 .ptseries.nii: a NIfTI-2 header, the CIFTI-2 XML
      extension (ecode 32) with a series map and a parcels map, and a zero
      data block [T x R] float32. opts: step (0.8), exponent (0), unit
      ('SECOND'), no_series (a scalars map instead), endian ('l' | 'b'),
      no_data (the file ends at vox_offset), no_ext (no extension).
  truth = bcx_test_fixtures('conn', root, opts)
      A CONN project root/conn_synth(.mat): 3 subjects, two conditions, 120
      volumes, the ROI-file variables of a real CONN file (names and shapes
      only). Condition 1 keeps volumes 1-60, condition 2 volumes 61-120.
      opts: noncontiguous (condition 1 keeps two blocks), multicol (one
      atlas ROI has 2 columns; the converter keeps column 1), rt_vector
      (RT one value per subject).
  truth = bcx_test_fixtures('onesubmat', root, opts)
      root/mats/sub-0k.mat with y [120 x 10], roi_names, tr. opts: permute_sub.
  truth = bcx_test_fixtures('cpac', root)
      root/cpac/sub-0k_..._timeseries.1D with a '#Mean_1 ...' header, and
      root/cpac_rois.txt (the names, one per line).
  truth = bcx_test_fixtures('tsv', root, opts)
      root/tsv/sub-0k_task-rest_atlas-Synth10_timeseries.tsv (header row,
      'n/a' for NaN) plus JSON sidecars. opts: ext ('.tsv' | '.csv'), no_json.
  problems = bcx_test_fixtures('contract', data, N, R)
      {} when data meets the converter contract with N subjects x R ROIs.
  data = bcx_test_fixtures('diagnose', data, params)
      Runs bcx_diagnose_input on data (output under params.dirs.root).
  bcx_test_fixtures('write_table', path, names, Y, delim)
      A table with a header row; NaN written as 'n/a'.

truth: .names {1 x R} (canonical order), .Y {1 x N} [T x R] (what the
converter must return, canonical column order), .ids {1 x N}, .dt.
%}

switch kind
    case 'params',    out = base_params(varargin{:});
    case 'xcpd',      out = make_xcpd(varargin{:});
    case 'xcpd_ses',  out = make_xcpd_ses(varargin{:});
    case 'ptseries',  out = write_ptseries(varargin{:});
    case 'conn',      out = make_conn(varargin{:});
    case 'onesubmat', out = make_onesubmat(varargin{:});
    case 'cpac',      out = make_cpac(varargin{:});
    case 'tsv',       out = make_tsv(varargin{:});
    case 'contract',  out = contract(varargin{:});
    case 'diagnose',  out = run_diagnose(varargin{:});
    case 'write_table'
        write_table(varargin{:});
        out = [];
    otherwise, error('bcx_test_fixtures:unknownKind', 'unknown fixture "%s"', kind);
end
end

%% ===================================================================

function params = base_params(root)
params.dirs.root   = root;
params.dirs.output = fullfile(root, 'bcx-output');
params.dirs.logs   = fullfile(params.dirs.output, 'logs');
if ~isfolder(params.dirs.logs), mkdir(params.dirs.logs); end
params.filenames.data_mat = 'bcx_input.mat';
params.rdcm.dt = 0.8;
params.splithalf.min_timepoints = 25;
params.verbose  = 1;
params.log_mode = 'file';
params.log.log_file = fullfile(params.dirs.logs, 'test.log');
params.log.run_id   = 'test';
params.input = struct();
end

function names = parcel_names()
names = {'7Networks_LH_Vis_1', '7Networks_LH_Vis_2', '7Networks_LH_SomMot_1', ...
    '7Networks_LH_DorsAttn_1', '7Networks_LH_Default_1', '7Networks_RH_Vis_1', ...
    '7Networks_RH_SomMot_1', '7Networks_RH_DorsAttn_1', '7Networks_RH_Default_1', ...
    '7Networks_RH_Default_2'};
end

function Y = series(T, R, seed)
s = rng;
rng(seed, 'twister');
Y = randn(T, R);
rng(s);
end

function v = getopt(opts, f, default)
v = default;
if isfield(opts, f) && ~isempty(opts.(f)), v = opts.(f); end
end

function write_table(path, names, Y, delim)
fid = fopen(path, 'w');
fprintf(fid, '%s\n', strjoin(names, delim));
for t = 1:size(Y, 1)
    c = arrayfun(@(v) sprintf('%.17g', v), Y(t, :), 'UniformOutput', false);
    c(isnan(Y(t, :))) = {'n/a'};
    fprintf(fid, '%s\n', strjoin(c, delim));
end
fclose(fid);
end

function write_json(path, s)
fid = fopen(path, 'w');
fprintf(fid, '%s', jsonencode(s));
fclose(fid);
end

%% --- XCP-D ---------------------------------------------------------------

function truth = make_xcpd(root, opts)
if nargin < 2, opts = struct(); end
gen = getopt(opts, 'gen', 3);
tr_where = getopt(opts, 'tr_where', 'series');
use_ses = getopt(opts, 'ses', false);
names = parcel_names();
R = numel(names); T = 120; N = 3;
xroot = fullfile(root, 'xcp_d');
truth.names = names; truth.dt = 0.8; truth.ids = {}; truth.Y = {};
for s = 1:N
    sub = sprintf('sub-%02d', s);
    if use_ses
        fdir = fullfile(xroot, sub, 'ses-01', 'func'); pre = [sub '_ses-01'];
    else
        fdir = fullfile(xroot, sub, 'func'); pre = sub;
    end
    mkdir(fdir);
    runs = {''};
    if isequal(getopt(opts, 'two_runs_sub', 0), s), runs = {'_run-1', '_run-2'}; end
    for r = 1:numel(runs)
        base = [pre '_task-rest' runs{r}];
        Y = series(T, R, 100 * s + r);
        if isequal(getopt(opts, 'allnan_sub', 0), s), Y(:, 4) = NaN; end
        if isequal(getopt(opts, 'partialnan_sub', 0), s), Y(10:12, 6) = NaN; end
        T_motion = T;
        if isequal(getopt(opts, 'censor_sub', 0), s), Y = Y([1:40 46:end], :); end
        if r == 1, truth.Y{s} = Y; truth.ids{s} = sub; end
        switch gen
            case 1, stem = [base '_atlas-Synth10_timeseries'];
            case 2, stem = [base '_space-MNI152NLin6Asym_seg-Synth10_stat-mean_timeseries'];
            case 3, stem = [base '_space-MNI152NLin6Asym_atlas-Synth10_stat-mean_timeseries'];
        end
        cols = 1:R;
        if isequal(getopt(opts, 'permute_sub', 0), s), cols = [3 1 2 10 9 8 7 6 5 4]; end
        write_table(fullfile(fdir, [stem '.tsv']), names(cols), Y(:, cols), sprintf('\t'));
        dt = 0.8;
        if isequal(getopt(opts, 'tr_sub', 0), s), dt = 2.0; end
        switch tr_where
            case 'series',   write_json(fullfile(fdir, [stem '.json']), struct('RepetitionTime', dt));
            case 'denoised', write_json(fullfile(fdir, [base '_space-MNI152NLin6Asym_desc-denoised_bold.json']), ...
                    struct('RepetitionTime', dt));
            case 'motion',   write_json(fullfile(fdir, [base '_motion.json']), struct('SamplingFrequency', 1 / dt));
        end
        if ~getopt(opts, 'no_motion', false)
            write_table(fullfile(fdir, [base '_motion.tsv']), {'framewise_displacement', 'trans_x'}, ...
                abs(series(T_motion, 2, 7)), sprintf('\t'));
        end
        % a distractor: another atlas, and a connectivity matrix
        write_table(fullfile(fdir, [base '_space-MNI152NLin6Asym_atlas-Other4_stat-mean_timeseries.tsv']), ...
            {'a', 'b', 'c', 'd'}, series(T, 4, 9), sprintf('\t'));
        write_table(fullfile(fdir, [base '_space-MNI152NLin6Asym_atlas-Synth10_stat-pearsoncorrelation_relmat.tsv']), ...
            names, series(R, R, 11), sprintf('\t'));
    end
end
if getopt(opts, 'dseg', false)
    adir = fullfile(xroot, 'atlases', 'atlas-Synth10');
    mkdir(adir);
    nets = {'Visual', 'Visual', 'Motor', 'Attention', 'DMN', 'Visual', 'Motor', 'Attention', 'DMN', 'DMN'};
    fid = fopen(fullfile(adir, 'atlas-Synth10_dseg.tsv'), 'w');
    fprintf(fid, 'index\tname\tnetwork_label\n');
    for k = 1:R, fprintf(fid, '%d\t%s\t%s\n', k, names{k}, nets{k}); end
    fclose(fid);
    truth.networks = nets;
end
end

%% --- XCP-D 0.10-style, two sessions -------------------------------------

function names = parcel_names20()
hemi = {'LH', 'RH'};
nets = {'Vis_1', 'Vis_2', 'SomMot_1', 'SomMot_2', 'DorsAttn_1', 'SalVentAttn_1', 'Default_1', 'Default_2'};
names = {};
for h = 1:2
    for n = 1:numel(nets)
        names{end+1} = sprintf('7Networks_%s_%s', hemi{h}, nets{n}); %#ok<AGROW>
    end
end
names = [names, {'Thalamus_L', 'Thalamus_R', 'Cerebellum_1', 'Cerebellum_2'}];
end

function truth = make_xcpd_ses(root, opts)
if nargin < 2, opts = struct(); end
names = parcel_names20();
R = numel(names);
xroot = fullfile(root, 'xcp_d');
mkdir(xroot);
write_json(fullfile(xroot, 'dataset_description.json'), struct('Name', 'synthetic', ...
    'BIDSVersion', '1.9.0', 'DatasetType', 'derivative', ...
    'GeneratedBy', {{struct('Name', 'xcp_d', 'Version', '0.10.0')}}));
% volumes per run: rows = session, columns = subject (5 = the variant run)
Ts = [120 130 140 160 125; 160 150 140 130 NaN];
truth.names = names; truth.dt = 0.8;
truth.T = [Ts, NaN(2, 1)];
truth.Y = cell(2, 6); truth.files = cell(2, 6);
truth.empty_parcel = 'Cerebellum_1';
truth.empty_parcel2 = '7Networks_RH_Default_2';
plan = {};                                     % {sub, ses, acq, T}
for s = 1:4
    for ses = 1:2, plan(end+1, :) = {s, ses, '800', Ts(ses, s)}; end %#ok<AGROW>
end
plan(end+1, :) = {5, 1, '800VARIANTNumVolumes', Ts(1, 5)};
if getopt(opts, 'noacq_run', false)
    plan(end+1, :) = {6, 1, '', 135};
    truth.T(1, 6) = 135;
end
for q = 1:size(plan, 1)
    [s, ses, acq, T] = plan{q, :};
    sub = sprintf('sub-%02d', s); sesl = sprintf('ses-%d', ses);
    fdir = fullfile(xroot, sub, sesl, 'func');
    if ~isfolder(fdir), mkdir(fdir); end
    acq_part = '';
    if ~isempty(acq), acq_part = ['_acq-' acq]; end
    base = [sub '_' sesl '_task-rest' acq_part];
    Y = series(T, R, 1000 * ses + s);
    if getopt(opts, 'empty', false) && ses == 1
        if s <= 3, Y(:, strcmp(names, truth.empty_parcel)) = NaN; end
        if s == 3, Y(:, strcmp(names, truth.empty_parcel2)) = NaN; end
    end
    stem = [base '_space-fsLR_seg-4S20Parcels_stat-mean_timeseries'];
    tsv = fullfile(fdir, [stem '.tsv']);
    write_table(tsv, names, Y, sprintf('\t'));
    truth.Y{ses, s} = Y; truth.files{ses, s} = tsv;
    side = struct('SamplingFrequency', 'TR', 'Sources', ...
        {{['bids:preprocessed:' sub '/' sesl '/func/' base '_space-fsLR_den-91k_bold.dtseries.nii']}});
    if ~isempty(getopt(opts, 'sidecar_tr', [])), side.RepetitionTime = opts.sidecar_tr; end
    write_json(fullfile(fdir, [stem '.json']), side);
    if ~getopt(opts, 'no_twin', false)
        step = getopt(opts, 'step', 0.8);
        sr = getopt(opts, 'step_run', []);
        if ~isempty(sr) && sr(1) == s && sr(2) == ses, step = sr(3); end
        po = struct('step', step, 'unit', getopt(opts, 'unit', 'SECOND'));
        if getopt(opts, 'ms', false), po.step = step * 1000; po.exponent = -3; end
        write_ptseries(fullfile(fdir, [base '_space-fsLR_seg-4S20Parcels_den-91k_stat-mean_timeseries.ptseries.nii']), ...
            T, names, po);
    end
    write_table(fullfile(fdir, [base '_motion.tsv']), {'framewise_displacement', 'trans_x'}, ...
        abs(series(T, 2, 7)), sprintf('\t'));
    % a distractor: the parcel connectivity matrix
    write_table(fullfile(fdir, [base '_space-fsLR_seg-4S20Parcels_stat-pearsoncorrelation_relmat.tsv']), ...
        names, series(R, R, 11), sprintf('\t'));
end
if getopt(opts, 'list', false)
    fid = fopen(fullfile(root, 'subjects.txt'), 'w');
    fprintf(fid, '# synthetic inclusion list\nsub-01\n02\n\nsub-03  # trailing comment\nsub-09\n');
    fclose(fid);
end
end

function out = write_ptseries(path, T, names, opts)
% A minimal CIFTI-2 parcel series: NIfTI-2 header, CIFTI-2 XML extension,
% zero data block. out: .vox_offset, .bytes (the file size).
if nargin < 4, opts = struct(); end
step = getopt(opts, 'step', 0.8);
expo = getopt(opts, 'exponent', 0);
unit = getopt(opts, 'unit', 'SECOND');
R = numel(names);
if getopt(opts, 'no_series', false)
    map0 = ['<MatrixIndicesMap AppliesToMatrixDimension="0" IndicesMapToDataType="CIFTI_INDEX_TYPE_SCALARS">' ...
        '<NamedMap><MapName>mean</MapName></NamedMap></MatrixIndicesMap>'];
else
    map0 = sprintf(['<MatrixIndicesMap AppliesToMatrixDimension="0" ' ...
        'IndicesMapToDataType="CIFTI_INDEX_TYPE_SERIES" NumberOfSeriesPoints="%d" ' ...
        'SeriesExponent="%d" SeriesStart="0.0000000000" SeriesStep="%.10g" SeriesUnit="%s"/>'], ...
        T, expo, step, unit);
end
parcels = strjoin(cellfun(@(n) sprintf('<Parcel Name="%s"></Parcel>', n), names, 'UniformOutput', false), '');
xml = sprintf(['<?xml version="1.0" encoding="UTF-8"?>\n<CIFTI Version="2">\n<Matrix>\n%s\n' ...
    '<MatrixIndicesMap AppliesToMatrixDimension="1" IndicesMapToDataType="CIFTI_INDEX_TYPE_PARCELS">' ...
    '%s</MatrixIndicesMap>\n</Matrix>\n</CIFTI>\n'], map0, parcels);
no_ext = getopt(opts, 'no_ext', false);
esize = 8 + 16 * ceil(numel(xml) / 16);
if no_ext, vox = 544; else, vox = 544 + esize; end
fid = fopen(path, 'w', getopt(opts, 'endian', 'l'));
fwrite(fid, 540, 'int32');
fwrite(fid, uint8(['n+2' 0 13 10 26 10]), 'uint8');
fwrite(fid, [16 32], 'int16');                       % float32
fwrite(fid, [6 1 1 1 1 T R 1], 'int64');
fwrite(fid, zeros(1, 3), 'double');                  % intent_p1-3
fwrite(fid, ones(1, 8), 'double');                   % pixdim
fwrite(fid, vox, 'int64');                           % vox_offset
fwrite(fid, [1 0 0 0 0 0], 'double');                % scl_slope ... toffset
fwrite(fid, [0 0], 'int64');                         % slice_start, slice_end
fwrite(fid, zeros(1, 80 + 24), 'uint8');             % descrip, aux_file
fwrite(fid, [0 0], 'int32');                         % qform_code, sform_code
fwrite(fid, zeros(1, 6 + 12), 'double');             % quatern, srow
fwrite(fid, [0 0 3004], 'int32');                    % slice_code, xyzt_units, intent_code
fwrite(fid, uint8([double('ConnParcelSries') 0]), 'uint8');
fwrite(fid, zeros(1, 16), 'uint8');                  % dim_info, unused_str
if no_ext
    fwrite(fid, [0 0 0 0], 'uint8');
else
    fwrite(fid, [1 0 0 0], 'uint8');
    fwrite(fid, [esize 32], 'int32');
    fwrite(fid, uint8([double(xml) zeros(1, esize - 8 - numel(xml))]), 'uint8');
end
if ~getopt(opts, 'no_data', false)
    fwrite(fid, zeros(T * R, 1, 'single'), 'single');
end
fclose(fid);
d = dir(path);
out = struct('vox_offset', vox, 'bytes', d.bytes);
end

%% --- CONN ----------------------------------------------------------------

function truth = make_conn(root, opts)
if nargin < 2, opts = struct(); end
atlas = arrayfun(@(k) sprintf('atlas.Region%02d', k), 1:6, 'UniformOutput', false);
names = [{'Grey Matter', 'White Matter', 'CSF'}, atlas, {'realignment', 'QC_timeseries', 'Effect of rest'}];
R = numel(names); T = 120; N = 3;
pdir = fullfile(root, 'conn_synth', 'results', 'preprocessing');
mkdir(pdir);
truth.names = atlas; truth.dt = 0.8; truth.ids = {}; truth.Y = {}; truth.Y2 = {};
truth.source = fullfile(root, 'SOURCE_SENTINEL_atlas.nii');
for s = 1:N
    allser = cell(1, R);
    for k = 1:R
        d = 1;
        if any(k == [1 2 3]), d = 5; end            % tissue entries: several components
        if k == R - 2, d = 6; end                     % realignment: 6 parameters
        if getopt(opts, 'multicol', false) && k == 4, d = 2; end
        allser{k} = series(T, d, 1000 * s + k);
    end
    for c = 1:2
        w = zeros(T, 1);
        if c == 1, w(1:60) = 1; else, w(61:120) = 1; end
        if c == 1 && getopt(opts, 'noncontiguous', false), w(:) = 0; w([1:30 61:90]) = 1; end
        keep = w > 0;
        Y = zeros(sum(keep), numel(atlas));
        for k = 1:numel(atlas)
            x = allser{3 + k};
            Y(:, k) = x(keep, 1);             % column 1: CONN's ROI mean (multicol)
        end
        if c == 1, truth.Y{s} = Y; else, truth.Y2{s} = Y; end
        conditionname    = sprintf('condition%d', c);
        conditionweights = {w, [], [], [], []};
        crop    = 0;
        data    = allser;
        d1data  = cellfun(@(x) diff([x; x(end, :)]), allser, 'UniformOutput', false);
        d2data  = d1data;
        fbdata  = allser;
        xyz     = arrayfun(@(k) [k 0 0], 1:R, 'UniformOutput', false);
        source  = truth.source;
        save(fullfile(pdir, sprintf('ROI_Subject%03d_Condition%03d.mat', s, c)), 'conditionname', ...
            'conditionweights', 'crop', 'data', 'd1data', 'd2data', 'fbdata', 'names', 'xyz', 'source');
    end
    truth.ids{s} = sprintf('Subject%03d', s);
end
CONN_x.Setup.RT = 0.8;
if getopt(opts, 'rt_vector', false), CONN_x.Setup.RT = [0.8 0.8 0.8]; end
CONN_x.Setup.conditions.names = {'rest', 'task', ' '};
CONN_x.Setup.l1covariates.names = {'realignment', 'QC_timeseries', ' '};
save(fullfile(root, 'conn_synth.mat'), 'CONN_x');
end

%% --- one .mat per subject ---------------------------------------------

function truth = make_onesubmat(root, opts)
if nargin < 2, opts = struct(); end
names = parcel_names();
mdir = fullfile(root, 'mats');
mkdir(mdir);
truth.names = names; truth.dt = 0.8; truth.ids = {}; truth.Y = {};
for s = 1:3
    Yc = series(120, numel(names), 300 + s);
    cols = 1:numel(names);
    if isequal(getopt(opts, 'permute_sub', 0), s), cols = numel(names):-1:1; end
    y = Yc(:, cols);
    roi_names = names(cols);
    tr = 0.8;
    save(fullfile(mdir, sprintf('sub-%02d.mat', s)), 'y', 'roi_names', 'tr');
    truth.Y{s} = Yc;
    truth.ids{s} = sprintf('sub-%02d', s);
end
end

%% --- C-PAC-style .1D -------------------------------------------------------

function truth = make_cpac(root)
names = parcel_names();
cdir = fullfile(root, 'cpac');
mkdir(cdir);
truth.names = names; truth.dt = 0.8; truth.ids = {}; truth.Y = {};
for s = 1:3
    Y = series(120, numel(names), 500 + s);
    fid = fopen(fullfile(cdir, sprintf('sub-%02d_ses-1_task-rest_atlas-Synth10_desc-Mean_timeseries.1D', s)), 'w');
    fprintf(fid, '# generated by a synthetic fixture\n');
    fprintf(fid, '#%s\n', strjoin(arrayfun(@(k) sprintf('Mean_%d', k), 1:numel(names), 'UniformOutput', false), sprintf('\t')));
    for t = 1:size(Y, 1)
        fprintf(fid, '%s\n', strjoin(arrayfun(@(v) sprintf('%.17g', v), Y(t, :), 'UniformOutput', false), sprintf('\t')));
    end
    fclose(fid);
    truth.Y{s} = Y;
    truth.ids{s} = sprintf('sub-%02d', s);
end
fid = fopen(fullfile(root, 'cpac_rois.txt'), 'w');
fprintf(fid, '%s\n', names{:});
fclose(fid);
end

%% --- generic TSV / CSV ------------------------------------------------------

function truth = make_tsv(root, opts)
if nargin < 2, opts = struct(); end
ext = getopt(opts, 'ext', '.tsv');
if strcmp(ext, '.csv'), delim = ','; else, delim = sprintf('\t'); end
names = parcel_names();
tdir = fullfile(root, 'tsv');
mkdir(tdir);
truth.names = names; truth.dt = 0.8; truth.ids = {}; truth.Y = {};
for s = 1:3
    Y = series(120, numel(names), 700 + s);
    stem = sprintf('sub-%02d_task-rest_atlas-Synth10_timeseries', s);
    write_table(fullfile(tdir, [stem ext]), names, Y, delim);
    if ~getopt(opts, 'no_json', false)
        write_json(fullfile(tdir, [stem '.json']), struct('RepetitionTime', 0.8));
    end
    truth.Y{s} = Y;
    truth.ids{s} = sprintf('sub-%02d', s);
end
end

%% --- checks ------------------------------------------------------------------

function p = contract(data, N, R)
p = {};
for f = {'Yall', 'all_roi_names', 'subject_ids'}
    if ~isfield(data, f{1}), p{end+1} = ['missing data.' f{1}]; end %#ok<AGROW>
end
if ~isempty(p), return; end
if ~iscell(data.Yall) || ~isequal(size(data.Yall), [1 N]), p{end+1} = 'Yall is not {1 x N}'; end
if ~iscell(data.all_roi_names) || ~isequal(size(data.all_roi_names), [1 R]), p{end+1} = 'all_roi_names is not {1 x R}'; end
if ~iscell(data.subject_ids) || ~isequal(size(data.subject_ids), [1 N]), p{end+1} = 'subject_ids is not {1 x N}'; end
for i = 1:numel(data.Yall)
    Y = data.Yall{i};
    for f = {'y', 'dt', 'name', 'subj'}
        if ~isfield(Y, f{1}), p{end+1} = sprintf('Yall{%d} lacks .%s', i, f{1}); end %#ok<AGROW>
    end
    if isfield(Y, 'y') && (~isa(Y.y, 'double') || size(Y.y, 2) ~= R)
        p{end+1} = sprintf('Yall{%d}.y is not double [T x %d]', i, R); %#ok<AGROW>
    end
    if isfield(Y, 'name') && ~isequal(Y.name, data.all_roi_names)
        p{end+1} = sprintf('Yall{%d}.name differs from all_roi_names', i); %#ok<AGROW>
    end
    if isfield(Y, 'subj') && ~strcmp(Y.subj, data.subject_ids{i})
        p{end+1} = sprintf('Yall{%d}.subj differs from subject_ids', i); %#ok<AGROW>
    end
end
if ~isfield(data, 'params_used'), p{end+1} = 'missing data.params_used'; end
end

function data = run_diagnose(data, params)
if ~isfield(params, 'diagnose_ROIs'), params.diagnose_ROIs = 'exclude_ROI'; end
data = bcx_diagnose_input(data, params);
end
