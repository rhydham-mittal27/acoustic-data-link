"""Underwater physics formulas shared by D2 (Python 3.12, Bellhop) and D4 (Python 3.14, C2 modems).

Source for both: D. E. Lucani, M. Stojanovic, M. Medard, arXiv:0801.0426 (2008) -- Thorp's formula
Eq. (2); ambient noise Eqs. (4)-(8), taken there from M. Stojanovic, Proc. WUWnet'06, pp. 41-47.
Pure numpy so that both environments can import it.
"""
from __future__ import annotations

import numpy as np


def thorp_db_per_km(f_khz):
    """Eq. (2): 10 log a(f) in dB/km, f in kHz (frequencies above a few hundred Hz)."""
    f2 = np.asarray(f_khz, dtype=float) ** 2
    return 0.11 * f2 / (1 + f2) + 44 * f2 / (4100 + f2) + 2.75e-4 * f2 + 0.003


def noise_psd_db(f_khz, s, w):
    """Eqs. (4)-(8): ambient noise psd in dB re 1 uPa^2/Hz, f in kHz; s shipping activity 0..1,
    w wind speed in m/s. Returns (total, components)."""
    f = np.asarray(f_khz, dtype=float)
    lg = np.log10
    nt = 10 ** (1.7 - 3 * lg(f))
    ns = 10 ** (4 + 2 * (s - 0.5) + 2.6 * lg(f) - 6 * lg(f + 0.03))
    nw = 10 ** (5 + 0.75 * np.sqrt(w) + 2 * lg(f) - 4 * lg(f + 0.4))
    nth = 10 ** (-1.5 + 2 * lg(f))
    return 10 * lg(nt + ns + nw + nth), dict(turbulence=10 * lg(nt), shipping=10 * lg(ns), wind=10 * lg(nw),
                                             thermal=10 * lg(nth))
