function d5_watermark(signal, channels)
% D5: run the FFI Watermark V1.0 benchmark (unmodified) for one signal in NOF1 and NCS1, then export
% every packet without noise via Watermark's own sfetch (Doppler re-instated by sfetch).
%
%   matlab -batch "cd experiment-4; d5_watermark('janus_like')"
%
% Outputs: Watermark/output/<channel>/<signal>/ (Watermark's own files), and
%          watermark/export/<channel>/<signal>/pkt_NNNN.wav (32-bit float) + run_<signal>.json
% Noise is added afterwards (d5_decode.py) with sfetch.m's definition, so that one noise-free copy of each
% packet serves every Eb/N0 point instead of ~10 s of noise per packet per point on disk.

here = fileparts(mfilename('fullpath'));
wm = fullfile(here, 'watermark', 'Watermark', 'matlab');
addpath(wm);
if nargin < 2, channels = {'NOF1', 'NCS1'}; end
if ischar(channels), channels = {channels}; end
info = struct('signal', signal, 'matlab', version, 'signal_toolbox', ver('signal').Version, 'channels', struct());
for ch = channels
    c = ch{1};
    t0 = tic;
    fprintf('[%s] %s: watermark(''%s'', ''%s'', ''all'') ...\n', datestr(now, 'HH:MM:SS'), signal, signal, c);
    watermark(signal, c, 'all');
    S = load(fullfile(wm, '..', 'output', c, signal, 'bookkeeping.mat'));
    bk = S.bk;
    fprintf('[%s] %s %s: %d packets (%d per sounding x %d soundings), effective bit rate %.2f bit/s, %.0f s\n', ...
        datestr(now, 'HH:MM:SS'), signal, c, bk.nPackets, bk.nPacketsPerSounding, bk.nSoundings, bk.effectiveBitRate, toc(t0));
    out = fullfile(here, 'watermark', 'export', c, signal);
    if ~exist(out, 'dir'), mkdir(out); end
    for k = 1:bk.nPackets
        [y, fs] = sfetch(signal, c, k);
        audiowrite(fullfile(out, sprintf('pkt_%04d.wav', k)), y, fs, 'BitsPerSample', 32);
        if mod(k, 100) == 0
            fprintf('[%s] %s %s: exported %d/%d packets\n', datestr(now, 'HH:MM:SS'), signal, c, k, bk.nPackets);
        end
    end
    info.channels.(c) = struct('nPackets', bk.nPackets, 'nPacketsPerSounding', bk.nPacketsPerSounding, ...
        'nSoundings', bk.nSoundings, 'nBits', bk.nBits, 'effectiveBitRate', bk.effectiveBitRate, ...
        'dopplerV_mps', bk.V(:)', 'fs', fs, 'seconds', toc(t0));
end
fid = fopen(fullfile(here, 'watermark', 'export', ['run_' signal '_' strjoin(channels, '_') '.json']), 'w');
fprintf(fid, '%s', jsonencode(info, 'PrettyPrint', true));
fclose(fid);
fprintf('[%s] %s: done\n', datestr(now, 'HH:MM:SS'), signal);
end
