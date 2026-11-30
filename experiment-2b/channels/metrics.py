"""Room acoustic metrics computed from an impulse response.

T60 uses pyroomacoustics' Schroeder-integration estimator with a 20 dB decay
range (T20, extrapolated to 60 dB). DRR uses a fixed window around the
strongest tap. Both definitions are used for every channel in the bank, so
values are comparable across channel types even if they differ from other
published definitions.
"""
from __future__ import annotations

import numpy as np
from pyroomacoustics.experimental import measure_rt60

DIRECT_HALF_WINDOW_MS = 2.5   # direct sound = strongest tap +/- 2.5 ms


def drr_db(h: np.ndarray, fs: int, half_window_ms: float = DIRECT_HALF_WINDOW_MS) -> float:
    """Direct-to-reverberant ratio in dB.

    Direct energy: samples within +/- half_window_ms of the absolute peak.
    Reverberant energy: every later sample. Samples before the window are ignored.
    """
    h = np.asarray(h, dtype=float)
    n0 = int(np.argmax(np.abs(h)))
    w = int(round(half_window_ms * 1e-3 * fs))
    direct = np.sum(h[max(0, n0 - w): n0 + w + 1] ** 2)
    reverb = np.sum(h[n0 + w + 1:] ** 2)
    return float(10 * np.log10(direct / reverb)) if reverb > 0 else float("inf")


def t60_s(h: np.ndarray, fs: int) -> float:
    """T60 in seconds from a T20 fit (decay_db=20), measured from the peak onward."""
    h = np.asarray(h, dtype=float)
    n0 = int(np.argmax(np.abs(h)))
    try:
        return float(measure_rt60(h[n0:], fs=fs, decay_db=20))
    except Exception:          # decay never reaches -25 dB (e.g. very noisy IR)
        return float("nan")
