"""Shared helpers for the C5 real-hardware kit (author's own devices, author's own room).

Waveforms (prompt C5: MFSK-B3, DSSS, chirp spread spectrum):
    MFSK  the B3 96-MFSK (CC+IL_B6_30/45_pre40_hRS)
    W1    m-sequence DSSS-DBPSK, N = 63, RAKE L = 1 (C2 choice)
    W2    chirp BOK, Ts = 25 ms, RAKE L = 2 (C2 choice)
All three are in the audible band (0.87-6.93 kHz), so the near-ultrasound rules H2/H3 of A4 are
not triggered; the volume limit H1 still applies.
"""
from __future__ import annotations

import hashlib
import json
import sys
from math import gcd, log10
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent
ROOT = EXP3.parent
for p in (EXP3, ROOT, ROOT / "experiment-2b"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FS = 48000
WAVEFORMS = ["MFSK", "W1", "W2"]
PLAY = HERE / "playback"                     # generated WAVs (git-ignored, regenerate any time)
DATA = EXP3 / "data" / "c5"                  # results, log, checksums
RAW = DATA / "raw"                           # the author's phone recordings (git-ignored *.wav)
MANIFEST = DATA / "manifest.json"


def make_modem(name: str):
    import rooms
    rk = json.loads((EXP3 / "data" / "rake_choice.json").read_text())["choice"]
    return rooms.make(name, None if name == "MFSK" else rk[name]["L"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Mono float64 and its sample rate (first channel of a stereo file)."""
    import soundfile as sf
    x, fs = sf.read(str(path), dtype="float64", always_2d=True)
    return x[:, 0], int(fs)


def to_fs(x: np.ndarray, fs_in: int, fs_out: int = FS) -> np.ndarray:
    if fs_in == fs_out:
        return x
    from scipy.signal import resample_poly
    g = gcd(fs_in, fs_out)
    return resample_poly(x, fs_out // g, fs_in // g)


def band_power(x: np.ndarray, band, fs: int = FS) -> float:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    m = (f >= band[0]) & (f <= band[1])
    return float(2 * np.sum(np.abs(X[m]) ** 2) / len(x) ** 2)


def ebn0_from_snr(m, snr_db: float, airtime_s: float) -> float:
    """Inverse of experiment-3/rooms.snr_for: Eb/N0 per payload bit from occupied-band SNR."""
    B = m.band_hz[1] - m.band_hz[0]
    return snr_db + 10 * log10(B * airtime_s / m.n_bits)


def provenance() -> dict:
    from sifi_eval import meta
    return dict(git=meta.git_state(), versions=meta.versions())
