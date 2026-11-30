"""Legacy channel: the exact ``channel()`` from SiFi ``experiment-2/run_tests.py``.

The function body below is a verbatim copy (checked by ``tests/test_channels.py``
against the read-only file in ``Desktop/projects/SiFi``, tag ``baseline-exp2``).
It is copied rather than imported, because importing ``run_tests.py`` would
create folders and bytecode caches inside the read-only SiFi tree.

Note: this channel is not linear time-invariant. It renormalises the peak,
applies slow fading and clips to [-1, 1], so the impulse-response unit test
does not apply to it. ``legacy_ir()`` returns the impulse response it uses,
for the direct-to-reverberant comparison only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

SR = 48000
SIFI_RUN_TESTS = Path(r"C:\Users\Rhydham\Desktop\projects\SiFi\experiment-2\run_tests.py")


def channel(x, room, noise, seed=0):
    t = np.arange(len(x)) / SR
    if room:   # identical to Experiment 1: T60 0.5 s, direct path 8, slow fading
        rng = np.random.default_rng(1)
        n_ir = int(0.6 * SR)
        ir = rng.standard_normal(n_ir) * np.exp(-6.9 * np.arange(n_ir) / (0.5 * SR))
        ir[0] = 8.0
        ir /= np.abs(ir).sum() / 4
        peak = np.abs(x).max()
        x = fftconvolve(x, ir)[: len(x)]
        x *= peak / np.abs(x).max()
        x *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * t)
    x = x + noise * np.random.default_rng(seed).standard_normal(len(x))
    return np.clip(x, -1, 1)


def legacy_ir() -> np.ndarray:
    """The impulse response built inside ``channel(room=True)``, same seed and scaling."""
    rng = np.random.default_rng(1)
    n_ir = int(0.6 * SR)
    ir = rng.standard_normal(n_ir) * np.exp(-6.9 * np.arange(n_ir) / (0.5 * SR))
    ir[0] = 8.0
    ir /= np.abs(ir).sum() / 4
    return ir
