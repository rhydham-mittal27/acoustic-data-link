"""Jammer waveforms for C4 (threat model A4, J1-J13; proposals T5-T8 used as defaults).

Every generator returns a jammer of unit average power, length n, at fs = 48 kHz. Scaling to a
jammer-to-signal ratio happens at Bob's receiver (J10): JSR = P_J / P_S, with P_J the jammer's
average power over its whole band and P_S the signal power in the occupied band.

kinds
  tone         single tone at the modem's carrier / band centre, random phase (J4)
  multitone    M = 4 equal-power tones evenly inside the occupied band, random phases (J5, T6)
  bandnoise    Gaussian noise band-limited to exactly the occupied band (J6)
  sweep_fast   linear sweep f_lo -> f_hi repeating every T_frame / 10 (J7, T7)
  sweep_slow   linear sweep f_lo -> f_hi repeating every T_frame (J7, T7)
  pulsed10     band noise on 10% of each symbol period, same average power (J8, T8)
  pulsed50     band noise on 50% of each symbol period, same average power (J8, T8)
  noisex       NOISEX-92-type military recordings (f16, m109, machinegun, leopard), local only (J9)
The jammer does not listen or adapt (J2) and does not know the frame timing (J1).
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment-2b"))
FS = 48000
KINDS = ["tone", "multitone", "bandnoise", "sweep_fast", "sweep_slow", "pulsed10", "pulsed50", "noisex"]
NOISEX = ["f16", "m109", "machinegun", "leopard"]


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x ** 2) + 1e-30)


def bandnoise(n: int, band, rng) -> np.ndarray:
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    X[(f < band[0]) | (f > band[1])] = 0
    return _unit(np.fft.irfft(X, n))


@lru_cache(maxsize=4)
def _noisex(name: str) -> np.ndarray:
    from channels import noise
    return noise.noisex(name)


def make(kind: str, n: int, band, fc: float, symbol_s: float, frame_s: float, rng) -> np.ndarray:
    t = np.arange(n) / FS
    lo, hi = band
    if kind == "tone":
        return _unit(np.sin(2 * np.pi * fc * t + rng.uniform(0, 2 * np.pi)))
    if kind == "multitone":
        fs_ = lo + (np.arange(4) + 0.5) * (hi - lo) / 4
        return _unit(sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in fs_))
    if kind == "bandnoise":
        return bandnoise(n, band, rng)
    if kind in ("sweep_fast", "sweep_slow"):
        T = frame_s / 10 if kind == "sweep_fast" else frame_s
        tau = np.mod(t + rng.uniform(0, T), T)
        k = (hi - lo) / T
        return _unit(np.sin(2 * np.pi * (lo * tau + 0.5 * k * tau ** 2)))
    if kind in ("pulsed10", "pulsed50"):
        d = 0.1 if kind == "pulsed10" else 0.5
        gate = (np.mod(t + rng.uniform(0, symbol_s), symbol_s) < d * symbol_s).astype(float)
        return _unit(bandnoise(n, band, rng) * gate)          # average power 1 -> peak power 1/d
    if kind == "noisex":
        x = _noisex(NOISEX[int(rng.integers(len(NOISEX)))])
        s = int(rng.integers(0, len(x) - n)) if len(x) > n else 0
        seg = np.resize(x[s:s + n], n)
        return _unit(seg)
    raise ValueError(kind)
