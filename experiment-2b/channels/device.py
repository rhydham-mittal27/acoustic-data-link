"""Device response (laptop speaker + phone microphone) applied as a filter.

The response is measured in prompt C5 with a logarithmic sweep. Until then no
measured response exists; these functions take a response as input and are
tested with a synthetic one only.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, firwin2

FS = 48000


def fir_from_response(freqs_hz, mag_db, fs: int = FS, numtaps: int = 1025) -> np.ndarray:
    """Linear-phase FIR approximating a magnitude response given at freqs_hz (0..fs/2)."""
    f = np.asarray(freqs_hz, dtype=float)
    g = 10 ** (np.asarray(mag_db, dtype=float) / 20)
    if f[0] > 0:
        f, g = np.r_[0.0, f], np.r_[g[0], g]
    if f[-1] < fs / 2:
        f, g = np.r_[f, fs / 2], np.r_[g, g[-1]]
    return firwin2(numtaps, f / (fs / 2), g)


def apply(x: np.ndarray, fir: np.ndarray) -> np.ndarray:
    """Filter and remove the linear-phase delay, keeping len(x) samples."""
    d = (len(fir) - 1) // 2
    return fftconvolve(x, fir)[d:d + len(x)]
