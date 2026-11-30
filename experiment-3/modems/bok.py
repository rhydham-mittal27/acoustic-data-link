"""W2: chirp spread spectrum with binary orthogonal keying (BOK), for sifi_eval.

Frame: sync chirp (480 ms, band f_lo..f_hi) | 50 ms guard | data symbols back to back.
Bit 0 = up-chirp, bit 1 = down-chirp, each T_s long over the same band (2 ms raised-cosine
edges). Receiver: correlation of the real signal with the analytic (complex) up and down
templates; sync on the sync chirp; channel taps = the L strongest peaks of the sync-chirp
correlation (>= 1 ms apart); per symbol, energies |<r, up>|^2 and |<r, down>|^2 summed over
the L taps (noncoherent combining); soft value = E_down - E_up (positive = bit 0? no: see sign).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, hilbert

from . import common as cm

FS = cm.FS
SYNC_S, GUARD_S = 0.480, 0.050
SYNC_MIN_RATIO = 5.5
ACQ_WINDOW_S = 0.05


def chirp(f0: float, f1: float, dur: float, edge_s: float = 0.002) -> np.ndarray:
    t = np.arange(int(round(dur * FS))) / FS
    k = (f1 - f0) / dur
    x = np.sin(2 * np.pi * (f0 * t + 0.5 * k * t * t))
    r = int(edge_s * FS)
    e = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    x[:r] *= e
    x[-r:] *= e[::-1]
    return x


class BOK:
    def __init__(self, f_lo: float = 1600.0, f_hi: float = 6400.0, ts: float = 0.025, rake_l: int = 4,
                 coded: bool = True, n_bits: int = 66):
        self.f_lo, self.f_hi, self.ts, self.L, self.coded = f_lo, f_hi, ts, rake_l, coded
        self.fs = FS
        self.band_hz = (f_lo, f_hi)
        self.n_bits = n_bits
        self.fec = cm.FEC(n_bits) if coded else None
        self.n_sym = self.fec.n_coded if coded else n_bits
        self.sync = chirp(f_lo, f_hi, SYNC_S)
        self.up = chirp(f_lo, f_hi, ts)
        self.dn = chirp(f_hi, f_lo, ts)
        self.ns = len(self.up)
        self.up_a, self.dn_a, self.sync_a = hilbert(self.up), hilbert(self.dn), hilbert(self.sync)
        self.name = f"W2bok_Ts{ts*1000:g}ms_{f_lo/1e3:g}-{f_hi/1e3:g}k_L{rake_l}_{'coded' if coded else 'raw'}{n_bits}"

    @property
    def data_start(self) -> int:
        return len(self.sync) + int(GUARD_S * FS)

    def encode(self, bits: np.ndarray) -> np.ndarray:
        b = self.fec.encode(bits) if self.coded else np.asarray(bits, dtype=np.uint8)
        sym = np.where(b[:, None] == 0, self.up[None, :], self.dn[None, :]).ravel()
        return 0.05 * np.concatenate([self.sync, np.zeros(int(GUARD_S * FS)), sym])

    @staticmethod
    def _corr(x: np.ndarray, tpl_a: np.ndarray) -> np.ndarray:
        """c[n] = sum_i x[n+i] conj(tpl_a[i]) for every start n."""
        return fftconvolve(x, np.conj(tpl_a[::-1]))[len(tpl_a) - 1:]

    def soft_values(self, waveform: np.ndarray):
        x = np.asarray(waveform, dtype=np.float64)
        cs = np.abs(self._corr(x, self.sync_a))
        n0 = int(np.argmax(cs))
        if cs[n0] < SYNC_MIN_RATIO * (np.median(cs) + 1e-15):
            return None
        lo, hi = max(0, n0 - FS // 1000), min(len(cs), n0 + int(ACQ_WINDOW_S * FS))
        order = np.argsort(cs[lo:hi])[::-1]
        taps = []
        for i in order:
            p = lo + int(i)
            if all(abs(p - q) >= FS // 1000 for q in taps):
                taps.append(p)
                if len(taps) == self.L:
                    break
        w = cs[taps] ** 2
        w = w / w.sum()
        cu = np.abs(self._corr(x, self.up_a)) ** 2
        cd = np.abs(self._corr(x, self.dn_a)) ** 2
        k = np.arange(self.n_sym)
        eu = np.zeros(self.n_sym)
        ed = np.zeros(self.n_sym)
        for t, wt in zip(taps, w):
            idx = np.clip(t + self.data_start + k * self.ns, 0, len(cu) - 1)
            eu += wt * cu[idx]
            ed += wt * cd[idx]
        return eu - ed                      # positive -> up-chirp -> bit 0

    def decode(self, waveform: np.ndarray):
        soft = self.soft_values(waveform)
        if soft is None:
            return None
        if self.coded:
            return self.fec.decode(soft)
        return (soft < 0).astype(np.uint8)
