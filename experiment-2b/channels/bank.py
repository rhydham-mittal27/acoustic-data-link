"""Channel bank: turn a transmit waveform into a received waveform.

    from channels import bank
    y = bank.apply(x, "sim_M_a40_d3.0", noise="white", snr_db=20, seed=1)

Every channel except ``legacy`` is linear time-invariant: received =
(x * h) [* device FIR] + noise. Each stored IR h is normalised to unit energy
(sum h^2 = 1), so the channel neither adds nor removes average power from a
white input; SNR is then set explicitly through the noise term.

Channel IDs and their metadata (type, room, distance, T60, DRR, split set) are
listed in data/bank_index.json, written by scripts/build_bank.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from . import device as dev
from . import legacy
from . import noise as nz

FS = 48000
EXP = Path(__file__).resolve().parents[1]
DERIVED = EXP / "data" / "derived"          # gitignored; rebuilt by build_bank.py
INDEX = EXP / "data" / "bank_index.json"


def normalise(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    return h / np.sqrt(np.sum(h ** 2))


def ir_path(channel_id: str) -> Path:
    return DERIVED / f"{channel_id}.npy"


def load_ir(channel_id: str) -> np.ndarray:
    return np.load(ir_path(channel_id))


def index() -> dict:
    return json.loads(INDEX.read_text())


def convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full linear convolution (length len(x)+len(h)-1); the reverberant tail is kept."""
    return fftconvolve(np.asarray(x, dtype=float), h)


def apply(x, channel_id: str, *, noise: str | None = None, snr_db: float | None = None,
          seed: int = 0, device_fir: np.ndarray | None = None, legacy_room: bool = True,
          legacy_noise: float = 0.02) -> np.ndarray:
    """Received waveform for channel_id.

    channel_id == "legacy": the exact Experiment 2 channel (room model, fading,
    clipping, noise sigma=legacy_noise); all other options are ignored.
    Otherwise: convolve with the stored unit-energy IR, optionally apply a device
    FIR, then optionally add noise ("white" or a NOISEX name) at broadband snr_db.
    """
    if channel_id == "legacy":
        return legacy.channel(np.asarray(x, dtype=float), legacy_room, legacy_noise, seed=seed)
    y = convolve(x, load_ir(channel_id))
    if device_fir is not None:
        y = dev.apply(y, device_fir)
    if noise is not None:
        if snr_db is None:
            raise ValueError("snr_db is required when noise is given")
        n = nz.white(len(y), seed) if noise == "white" else nz.segment(nz.noisex(noise), len(y), seed)
        y = y + nz.scale_to_snr(y, n, snr_db)
    return y
