function d5_sfetch_check()
% Check that d5_decode.py adds noise exactly as Watermark's sfetch does: for a few packets, take the
% official noisy output sfetch(signal, channel, k, SNR) and the noise-free sfetch(signal, channel, k),
% locate the packet, and measure the noise variance and the record length against sfetch's definition
% (Eb = sum(data.^2)/nBits, N0 = 2 sigma^2, record 10 s longer than the packet, start 4-6 s).
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'watermark', 'Watermark', 'matlab'));
rows = {};
for sig = {'w2_bok'}
    for ch = {'NOF1', 'NCS1'}
        S = load(fullfile(here, 'watermark', 'Watermark', 'output', ch{1}, sig{1}, 'bookkeeping.mat'));
        for k = [1 50 200]
            for snr = [6 14]
                [d, fs] = sfetch(sig{1}, ch{1}, k);
                [y, ~] = sfetch(sig{1}, ch{1}, k, snr);
                c = conv(y, flipud(d), 'valid');                % locate the packet in the noisy record
                [~, i0] = max(abs(c));
                n = y; n(i0:i0 + numel(d) - 1) = y(i0:i0 + numel(d) - 1) - d;
                Eb = sum(d.^2) / S.bk.nBits;
                rows{end + 1} = struct('signal', sig{1}, 'channel', ch{1}, 'packet', k, 'ebn0_db', snr, ...
                    'record_minus_packet_s', (numel(y) - numel(d)) / fs, 'start_s', (i0 - 1) / fs, ...
                    'noise_var_measured', var(n), 'noise_var_sfetch_definition', Eb / 2 * 10^(-snr / 10)); %#ok<AGROW>
            end
        end
    end
end
fid = fopen(fullfile(here, 'watermark', 'export', 'sfetch_check.json'), 'w');
fprintf(fid, '%s', jsonencode(rows, 'PrettyPrint', true));
fclose(fid);
disp('sfetch check written');
end
