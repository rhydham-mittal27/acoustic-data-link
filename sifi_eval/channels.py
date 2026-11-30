"""Channels for the harness, all from the B1 channel bank.

A channel is named by a string:
    "bank:<channel_id>"        one IR from data/bank_index.json (e.g. bank:sim_M_a40_d3.0)
    "awgn"                     no IR (identity), noise only
    "legacy:noise" / "legacy:heavy_noise" / "legacy:room"
                               the exact Experiment 2 channel() with its own noise
                               (sigma 0.02 / 0.10 / room + 0.02); no SNR grid applies.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiment-2b"))

LEGACY = {"legacy:noise": dict(room=False, noise=0.02), "legacy:heavy_noise": dict(room=False, noise=0.10),
          "legacy:room": dict(room=True, noise=0.02)}


def is_legacy(spec: str) -> bool:
    return spec in LEGACY


def ir(spec: str) -> np.ndarray:
    if spec == "awgn":
        return np.ones(1)
    if spec.startswith("bank:"):
        from channels import bank
        return bank.load_ir(spec[5:])
    raise ValueError(f"no IR for channel {spec!r}")


def apply_ir(x: np.ndarray, spec: str) -> np.ndarray:
    """Noise-free received waveform (full convolution, reverberant tail kept)."""
    return fftconvolve(np.asarray(x, dtype=np.float64), ir(spec))


def apply_legacy(x: np.ndarray, spec: str, seed: int) -> np.ndarray:
    from channels import legacy
    c = LEGACY[spec]
    return legacy.channel(np.asarray(x, dtype=np.float64), c["room"], c["noise"], seed=seed)


def ir_delay(spec: str) -> int:
    """Strongest-tap delay (samples): where the frame's direct sound lands."""
    return 0 if is_legacy(spec) else int(np.argmax(np.abs(ir(spec))))
