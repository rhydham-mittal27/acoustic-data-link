"""Simulated shoebox rooms (pyroomacoustics, randomised image-source method).

Grid: 3 sizes x 3 absorption values x 4 source-microphone distances.
A "room" is one (size, absorption) pair; its 4 distances share one simulation
and always fall into the same split set.
"""
from __future__ import annotations

import numpy as np
import pyroomacoustics as pra

FS = 48000
SIZES = {               # length x width x height (m); every size fits a 5 m distance
    "S": (4.5, 6.0, 2.7),
    "M": (7.0, 9.0, 3.0),
    "L": (10.0, 14.0, 3.5),
}
ABSORPTION = {"a20": 0.20, "a40": 0.40, "a70": 0.70}   # uniform energy absorption
DISTANCES_M = (1.0, 2.0, 3.0, 5.0)
HEIGHT_M = 1.2
CORNER_MARGIN_M = 0.8
MAX_RAND_DISP_M = 0.08   # pyroomacoustics default for the randomised ISM
SEED = 20261128


def room_ids() -> list[str]:
    return [f"sim_{s}_{a}" for s in SIZES for a in ABSORPTION]


def sabine_t60(dims, alpha: float) -> float:
    lx, ly, lz = dims
    v, s = lx * ly * lz, 2 * (lx * ly + lx * lz + ly * lz)
    return 0.161 * v / (s * alpha)


def geometry(dims):
    """Source near one corner; microphones on the line towards the opposite corner."""
    lx, ly, _ = dims
    src = np.array([CORNER_MARGIN_M, CORNER_MARGIN_M, HEIGHT_M])
    far = np.array([lx - CORNER_MARGIN_M, ly - CORNER_MARGIN_M, HEIGHT_M])
    u = (far - src) / np.linalg.norm(far - src)
    if np.linalg.norm(far - src) < max(DISTANCES_M):
        raise ValueError(f"room {dims} too small for {max(DISTANCES_M)} m")
    mics = np.stack([src + d * u for d in DISTANCES_M], axis=1)
    return src, mics


def simulate(size: str, absorption: str, seed: int = SEED) -> dict:
    """Return {'room_id', 'dims', 'alpha', 'max_order', 'sabine_t60', 'irs': {distance: h}}."""
    dims, alpha = SIZES[size], ABSORPTION[absorption]
    t_sab = sabine_t60(dims, alpha)
    _, max_order = pra.inverse_sabine(t_sab, dims)
    src, mics = geometry(dims)
    # The randomised ISM draws from pyroomacoustics' own generator (pra.random), not
    # numpy's global one; seeding numpy alone left results non-deterministic.
    pra.random.seed(seed)
    np.random.seed(seed)
    room = pra.ShoeBox(dims, fs=FS, materials=pra.Material(alpha), max_order=int(max_order),
                       use_rand_ism=True, max_rand_disp=MAX_RAND_DISP_M)
    room.add_source(src.tolist())
    room.add_microphone_array(mics)
    room.compute_rir()
    irs = {d: np.asarray(room.rir[i][0], dtype=float) for i, d in enumerate(DISTANCES_M)}
    return dict(room_id=f"sim_{size}_{absorption}", dims=dims, alpha=alpha,
                max_order=int(max_order), sabine_t60=t_sab, irs=irs)
