"""Willie's detectors (threat model W10). Each returns one score per 12 s window at 16 kHz;
a larger score means "signal present". Willie knows the band, the waveform family and its
public parameters (W1), but not the key or the timing.

D1a energy_wide   mean power over 0-8 kHz
D1b energy_band   in-band power / out-of-band power (100 Hz - 7.9 kHz outside the band)
D2a flatness      -log spectral flatness (geometric / arithmetic mean) of the time-averaged
                  in-band spectrum
D2b kurtosis      max over in-band frequency bins of the temporal kurtosis of the spectrogram
D3a cyclo_chip    envelope |analytic(band-passed x)|^2: spectral line at the chip rate
                  R_c = 2400 Hz, relative to the median of the envelope spectrum around it
D3b cyclo_carrier BPSK carrier doubling: |sum y^2| / sum |y|^2 for y = complex baseband at f_c
                  (conjugate cyclic feature at 2 f_c)
D4  cnn           small CNN on the log spectrogram (cnn.py)
The cyclostationary detectors use the DSSS parameters (f_c = 4 kHz, R_c = 2400) for every
waveform; for MFSK and BOK they therefore look for a feature that is not there by design.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import stft

FS = 16000
NFFT, HOP = 1024, 512
FC, RC = 4000.0, 2400.0
POOL_BANDS = 64


def spectrogram(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f, _, Z = stft(x, fs=FS, nperseg=NFFT, noverlap=NFFT - HOP, window="hann", boundary=None, padded=False)
    return f, (np.abs(Z) ** 2).astype(np.float32)


def pooled_log_spec(P: np.ndarray) -> np.ndarray:
    """(POOL_BANDS, frames) log10 power, bands of equal width over 0-8 kHz, median-normalised."""
    nb = P.shape[0] - 1
    edges = np.linspace(0, nb, POOL_BANDS + 1).astype(int)
    q = np.stack([P[edges[i]:max(edges[i + 1], edges[i] + 1)].mean(axis=0) for i in range(POOL_BANDS)])
    L = np.log10(q + 1e-20)
    return (L - np.median(L)).astype(np.float32)


def handcrafted(x: np.ndarray, band: tuple[float, float]) -> dict:
    f, P = spectrogram(x)
    inb = (f >= band[0]) & (f <= band[1])
    outb = (f >= 100) & (f <= 7900) & ~inb
    s = P.mean(axis=1)
    feats = {}
    feats["energy_wide"] = float(np.mean(x ** 2))
    feats["energy_band"] = float(s[inb].mean() / (s[outb].mean() + 1e-30))
    sb = s[inb] + 1e-30
    feats["flatness"] = float(-(np.mean(np.log(sb)) - np.log(np.mean(sb))))
    Pb = P[inb]
    mu = Pb.mean(axis=1, keepdims=True)
    var = Pb.var(axis=1, keepdims=True) + 1e-30
    kurt = np.mean((Pb - mu) ** 4, axis=1) / var[:, 0] ** 2
    feats["kurtosis"] = float(np.max(kurt))
    # cyclostationary features (DSSS parameters)
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1 / FS)
    m = (fr >= FC - RC) & (fr <= FC + RC)
    xa = np.fft.irfft(np.where(m, X, 0), len(x))
    Xa = np.zeros(len(x), dtype=complex)
    Xa[: len(X)] = np.where(m, X, 0)
    Xa[1: len(X)] *= 2
    ana = np.fft.ifft(Xa)                                        # analytic band-passed signal
    env = np.abs(ana) ** 2
    E = np.abs(np.fft.rfft(env - env.mean()))
    fe = np.fft.rfftfreq(len(env), 1 / FS)
    k = int(round(RC / (fe[1] - fe[0])))
    peak = E[k - 2:k + 3].max()
    ref = np.median(E[(fe > RC - 600) & (fe < RC + 600) & (np.abs(fe - RC) > 20)])
    feats["cyclo_chip"] = float(peak / (ref + 1e-30))
    t = np.arange(len(x)) / FS
    y = ana * np.exp(-2j * np.pi * FC * t)
    feats["cyclo_carrier"] = float(np.abs(np.sum(y ** 2)) / (np.sum(np.abs(y) ** 2) + 1e-30))
    del xa
    return feats, pooled_log_spec(P)


HANDCRAFTED = ["energy_wide", "energy_band", "flatness", "kurtosis", "cyclo_chip", "cyclo_carrier"]
