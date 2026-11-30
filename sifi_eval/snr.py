"""The ONE definition of SNR used by every Acoustic Data Link experiment.

Everything else (noise scaling, Eb/N0) is derived from ``snr_occupied_db`` below.
"""
from __future__ import annotations

import numpy as np


def band_power(x: np.ndarray, fs: int, band_hz: tuple[float, float]) -> float:
    """Mean power of x inside [f_lo, f_hi] (Parseval over the one-sided rFFT)."""
    x = np.asarray(x, dtype=np.float64)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    m = (f >= band_hz[0]) & (f <= band_hz[1])
    w = np.where((f == 0) | (f == fs / 2), 1.0, 2.0)          # one-sided weights
    return float(np.sum(w[m] * np.abs(X[m]) ** 2) / len(x) ** 2)


def snr_occupied_db(signal: np.ndarray, noise_sigma: float, fs: int, band_hz: tuple[float, float]) -> float:
    """SNR in the occupied band, in dB.

    Formula
        SNR_occ = P_s,B / P_n,B
        P_s,B   = mean power of the received (channel-filtered, noise-free) signal inside
                  the occupied band B = [f_lo, f_hi], measured over the frame's duration;
        P_n,B   = sigma^2 * 2 (f_hi - f_lo) / fs  for real white Gaussian noise of variance
                  sigma^2 sampled at fs (its power spreads evenly over 0 .. fs/2).
        SNR_occ,dB = 10 log10(SNR_occ)

    Bandwidth: B is the modem's own occupied band (``Modem.band_hz``), e.g.
    0.9-6.9 kHz extended by half a tone spacing at each edge for 96-MFSK.
    The noise bandwidth used is therefore f_hi - f_lo (state it in every report).
    """
    p_s = band_power(signal, fs, band_hz)
    p_n = noise_sigma ** 2 * 2 * (band_hz[1] - band_hz[0]) / fs
    return float(10 * np.log10(p_s / p_n))


def noise_sigma_for(snr_db: float, signal: np.ndarray, fs: int, band_hz: tuple[float, float]) -> float:
    """White-noise standard deviation that gives ``snr_occupied_db(...) == snr_db``."""
    p_s = band_power(signal, fs, band_hz)
    p_n = p_s / 10 ** (snr_db / 10)
    return float(np.sqrt(p_n * fs / (2 * (band_hz[1] - band_hz[0]))))


def ebn0_db(snr_db: float, band_hz: tuple[float, float], duration_s: float, n_bits: int) -> float:
    """Eb/N0 implied by snr_occupied_db.

        Eb = P_s,B * T / n_bits          (signal energy per payload bit over the frame)
        N0 = P_n,B / (f_hi - f_lo)       (one-sided noise PSD)
        Eb/N0 = SNR_occ * (f_hi - f_lo) * T / n_bits
    """
    return float(snr_db + 10 * np.log10((band_hz[1] - band_hz[0]) * duration_s / n_bits))
