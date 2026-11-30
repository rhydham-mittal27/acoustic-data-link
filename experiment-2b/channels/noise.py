"""Noise sources for the channel bank.

* white(): Gaussian white noise, seeded.
* noisex(): NOISEX-92-type recordings from the SPIB mirror (copyright TNO,
  no licence text). Local only: the folder is gitignored and never redistributed.
  Files are 19.98 kHz, 16-bit (SPIB page); resampled to 48 kHz.
* recorded(): the author's own recordings (room, fan, street) as WAV files in
  data/raw/recorded/. None exist yet; the function raises until they do.

SNR here is broadband (whole signal band). The occupied-band SNR used for
results is defined once in the B4 evaluation harness.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio
import soundfile as sf
from scipy.signal import resample_poly

FS = 48000
EXP = Path(__file__).resolve().parents[1]
NOISEX_DIR = EXP / "data" / "raw" / "noisex"
NOISEX_FS = 19980            # 48000/19980 = 800/333
RECORDED_DIR = EXP / "data" / "raw" / "recorded"


def white(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


def noisex_names() -> list[str]:
    return sorted(p.stem for p in NOISEX_DIR.glob("*.mat"))


def noisex(name: str) -> np.ndarray:
    d = sio.loadmat(str(NOISEX_DIR / f"{name}.mat"))
    x = np.asarray(d[name], dtype=float).ravel() / 32768.0
    return resample_poly(x, 800, 333)


def recorded(name: str) -> np.ndarray:
    p = RECORDED_DIR / f"{name}.wav"
    if not p.exists():
        raise FileNotFoundError(f"{p} does not exist yet (author recordings are made in C5)")
    x, fs = sf.read(str(p), always_2d=True)
    x = x[:, 0]
    if fs != FS:
        from math import gcd
        g = gcd(FS, fs)
        x = resample_poly(x, FS // g, fs // g)
    return x


def segment(x: np.ndarray, n: int, seed: int) -> np.ndarray:
    """A random length-n excerpt of a long noise recording (tiled if shorter)."""
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))) + 1)
    start = np.random.default_rng(seed).integers(0, len(x) - n + 1)
    return x[start:start + n]


def scale_to_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale noise so that broadband 10*log10(P_signal/P_noise) equals snr_db."""
    ps, pn = np.mean(signal ** 2), np.mean(noise ** 2)
    return noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
