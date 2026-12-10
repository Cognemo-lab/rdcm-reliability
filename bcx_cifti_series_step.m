function [step, why] = bcx_cifti_series_step(file)
%% bcx_cifti_series_step — the series step (TR) of a CIFTI-2 file, from its header only
%{
Used by bcx_convert_xcpd to take the TR from the .ptseries.nii twin of an
XCP-D parcel series when the TSV sidecar holds no numeric TR.

Reads the HEADER ONLY, never the data block: the NIfTI-2 header (540
bytes, either byte order), then the header extensions up to vox_offset,
then the XML of the CIFTI-2 extension (ecode 32). The step comes from the
MatrixIndicesMap with IndicesMapToDataType="CIFTI_INDEX_TYPE_SERIES":
SeriesStep x 10^SeriesExponent, in SeriesUnit="SECOND". Base MATLAB only
(fopen / fread / regexp): no toolbox, no cifti-matlab.

  [step, why] = bcx_cifti_series_step(file)
      step  the series step in seconds; NaN when it cannot be read
      why   '' when step is a number, else the reason ('cannot open',
            'not a NIfTI-2 file', 'no CIFTI-2 extension', 'no series map',
            'series unit HERTZ', 'bad series step', ...)

It never raises an error: the caller counts the files with NaN and warns
once for the cohort.
%}

step = NaN;
fid  = -1;
try
    [fid, why] = open_nifti2(file);
    if fid < 0, return; end
    fseek(fid, 168, 'bof');
    vox_offset = fread(fid, 1, 'int64=>double');
    fseek(fid, 540, 'bof');
    extender = fread(fid, 4, 'uint8=>double');
    if numel(extender) < 4 || extender(1) == 0
        why = 'no CIFTI-2 extension';
        fclose(fid);
        return
    end
    xml = '';
    pos = 544;
    while pos + 8 <= vox_offset
        fseek(fid, pos, 'bof');
        esize = fread(fid, 1, 'int32=>double');
        ecode = fread(fid, 1, 'int32=>double');
        if isempty(esize) || isempty(ecode) || esize < 8, break; end
        if ecode == 32
            xml = fread(fid, esize - 8, 'uint8=>char')';
            break
        end
        pos = pos + esize;
    end
    fclose(fid);
    fid = -1;
    if isempty(xml)
        why = 'no CIFTI-2 extension';
        return
    end
    [step, why] = series_step(xml);
catch
    if fid >= 0, fclose(fid); end
    step = NaN;
    why  = 'unreadable header';
end
end

function [fid, why] = open_nifti2(file)
% Opens file in the byte order whose sizeof_hdr reads 540 (NIfTI-2).
why = '';
for order = {'l', 'b'}
    fid = fopen(file, 'r', order{1});
    if fid < 0
        why = 'cannot open';
        return
    end
    hdr = fread(fid, 1, 'int32=>double');
    magic = fread(fid, 4, 'uint8=>char')';
    if isequal(hdr, 540) && numel(magic) == 4 && any(strcmp(magic(1:3), {'n+2', 'ni2'}))
        return
    end
    fclose(fid);
end
fid = -1;
why = 'not a NIfTI-2 file';
end

function [step, why] = series_step(xml)
step = NaN;
maps = regexp(xml, '<MatrixIndicesMap\s([^>]*)>', 'tokens');
for k = 1:numel(maps)
    a = attributes(maps{k}{1});
    if ~isfield(a, 'IndicesMapToDataType') || ~strcmp(a.IndicesMapToDataType, 'CIFTI_INDEX_TYPE_SERIES')
        continue
    end
    unit = '';
    if isfield(a, 'SeriesUnit'), unit = a.SeriesUnit; end
    if ~strcmp(unit, 'SECOND')
        if isempty(unit), unit = 'missing'; end
        why = ['series unit ' unit];
        return
    end
    s = NaN; e = 0;
    if isfield(a, 'SeriesStep'), s = str2double(a.SeriesStep); end
    if isfield(a, 'SeriesExponent'), e = str2double(a.SeriesExponent); end
    v = s * 10 ^ e;
    if ~isfinite(v) || v <= 0
        why = 'bad series step';
        return
    end
    step = v;
    why  = '';
    return
end
why = 'no series map';
end

function a = attributes(s)
% XML attributes name="value" (or 'value') of one tag.
a = struct();
t = regexp(s, '([A-Za-z_][\w.-]*)\s*=\s*("[^"]*"|''[^'']*'')', 'tokens');
for k = 1:numel(t)
    name = t{k}{1};
    if isvarname(name), a.(name) = strtrim(t{k}{2}(2:end-1)); end
end
end
