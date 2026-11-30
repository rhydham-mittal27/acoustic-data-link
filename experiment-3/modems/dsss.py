"""W1 (m-sequence DSSS, DBPSK) and W3 (keyed noise-like DSSS, coherent BPSK) for sifi_eval.

Frame (chip rate R_c, samples per chip sps = 48000 / R_c):
    start pilot (511 chips) | guard (G zero chips) | reference bit | data bits | end pilot (511)
Pilot: degree-9 m-sequence (W1) or keyed chips (W3). Data bit k: N chips of the data code
(W1: degree-6 m-sequence, the same every bit; W3: fresh keyed chips per bit).
W1 differentially encodes the bits (DBPSK); W3 sends them as antipodal BPSK.

Receiver
1. complex baseband + chip-matched RRC filter;
2. sync: correlation with the start pilot, peak of |c| (normalised by its median);
3. clock offset: the end pilot's position gives eps; chip sampling times and the carrier
   phase are corrected for it;
4. channel estimate from the start-pilot correlation; RAKE with the L strongest taps
   (at least one chip apart); L = 1 is a plain correlator;
5. W1: sum over fingers of Re(z_k z_{k-1}^*) (differential); W3: Re(sum h_l^* z_{l,k}) (MRC);
6. soft values -> unquantised Viterbi + CRC (coded mode) or hard decisions (uncoded mode).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from . import common as cm

FS = cm.FS
PILOT_DEGREE = 9
SYNC_MIN_RATIO = 4.0          # peak / median |corr|. Low on purpose: decoding uses the arg-max anyway; in AWGN at
                              # Eb/N0 7 dB correct peaks reached only 4.6, noise-only maxima 5.2 (C2 gate). CRC rejects false syncs.
ACQ_WINDOW_S = 0.05           # channel taps searched from -2 chips to +50 ms after the peak


class DSSS:
    def __init__(self, keyed: bool = False, n_chips: int = 63, chip_rate: int = 2400, fc: float = 4000.0,
                 beta: float = 1.0, rake_l: int = 4, coded: bool = True, n_bits: int = 66,
                 key: int = 0x5EED_0AD1, guard_chips: int = 100, end_pilot: bool = True):
        if FS % chip_rate:
            raise ValueError("chip rate must divide 48000")
        self.keyed, self.N, self.rc, self.fc, self.beta = keyed, n_chips, chip_rate, fc, beta
        self.L, self.coded, self.key, self.G = rake_l, coded, key, guard_chips
        self.end_pilot = end_pilot
        self.sps = FS // chip_rate
        self.pulse = cm.rrc(beta, self.sps)
        self.d = (len(self.pulse) - 1) // 2            # filter delay, samples
        self.fs = FS
        bw = chip_rate * (1 + beta) / 2
        self.band_hz = (fc - bw, fc + bw)
        self.n_bits = n_bits
        self.fec = cm.FEC(n_bits) if coded else None
        self.n_sym = self.fec.n_coded if coded else n_bits
        self.pilot = (cm.keyed_chips(key, 2**31 - 1, 2**PILOT_DEGREE - 1) if keyed
                      else cm.mseq(PILOT_DEGREE))
        self.code = None if keyed else cm.mseq({63: 6, 127: 7}[n_chips])
        self.det = "coherent" if keyed else "dbpsk"
        kind = "W3keyed" if keyed else "W1mseq"
        self.name = f"{kind}_N{n_chips}_Rc{chip_rate}_fc{fc:g}_L{rake_l}_{'coded' if coded else 'raw'}{n_bits}"
        self._codes = self._bit_codes()

    # --------------------------------------------------------------- frame layout
    def _bit_codes(self) -> np.ndarray:
        n = self.n_sym + 1                                   # + reference bit
        if self.keyed:
            return np.stack([cm.keyed_chips(self.key, k, self.N) for k in range(n)])
        return np.tile(self.code, (n, 1))

    @property
    def data_start_chip(self) -> int:
        return len(self.pilot) + self.G

    @property
    def end_pilot_chip(self) -> int:
        return self.data_start_chip + (self.n_sym + 1) * self.N

    def chips(self, bits: np.ndarray) -> np.ndarray:
        sym = cm_bits_to_symbols(self.fec.encode(bits) if self.coded else np.asarray(bits, dtype=np.uint8))
        if self.det == "dbpsk":
            sym = np.cumprod(np.concatenate([[1.0], sym]))      # b_k = b_{k-1} d_k, reference +1
        else:
            sym = np.concatenate([[1.0], sym])                 # reference bit +1 (unused by MRC)
        data = (sym[:, None] * self._codes).ravel()
        parts = [self.pilot, np.zeros(self.G), data]
        if self.end_pilot:
            parts.append(self.pilot[::-1])     # time-reversed: sync cannot lock onto it
        return np.concatenate(parts)

    def encode(self, bits: np.ndarray) -> np.ndarray:
        bb = cm.shape(self.chips(bits), self.sps, self.pulse)
        return 0.05 * cm.upconvert(bb, self.fc)

    # --------------------------------------------------------------- receiver
    def _pilot_corr(self, y: np.ndarray, reverse: bool = False) -> np.ndarray:
        """c[n] = sum_m p_m y[n + m sps] (pilot correlation at every start sample n)."""
        p = self.pilot[::-1] if reverse else self.pilot
        tpl = np.zeros(len(p) * self.sps)
        tpl[::self.sps] = p
        return fftconvolve(y, tpl[::-1].astype(complex))[len(tpl) - 1:]

    def _fingers(self, c: np.ndarray, n0: int) -> list[int]:
        lo = max(0, n0 - 2 * self.sps)
        hi = min(len(c), n0 + int(ACQ_WINDOW_S * FS))
        mag = np.abs(c[lo:hi])
        order = np.argsort(mag)[::-1]
        taps = []
        for i in order:
            p = lo + int(i)
            if all(abs(p - q) >= self.sps for q in taps):
                taps.append(p)
                if len(taps) == self.L:
                    break
        return sorted(taps)

    def soft_values(self, waveform: np.ndarray):
        y = cm.downconvert(np.asarray(waveform, dtype=np.float64), self.fc, self.pulse)
        # Only start positions where the whole pilot template fits inside the recording: near the
        # end, a truncated (partial) correlation with a strong tone grows like a random walk and
        # can exceed the true pilot peak (found in C4 with a carrier-tone jammer at JSR 30 dB).
        c = self._pilot_corr(y)[: max(1, len(y) - len(self.pilot) * self.sps)]
        mag = np.abs(c)
        n0 = int(np.argmax(mag))
        if mag[n0] < SYNC_MIN_RATIO * (np.median(mag) + 1e-15):
            return None
        eps = 0.0
        span = self.end_pilot_chip * self.sps
        if self.end_pilot:
            win = max(4 * self.sps, int(120e-6 * span) + 2)           # covers |eps| <= 120 ppm
            a, b = n0 + span - win, n0 + span + win
            if a > 0 and b < len(c):
                ce = np.abs(self._pilot_corr(y[a: b + len(self.pilot) * self.sps + 1], reverse=True))[: b - a]
                k1 = int(np.argmax(ce))
                if ce[k1] >= SYNC_MIN_RATIO * (np.median(mag) + 1e-15):
                    n1f = a + k1 + _parabolic(ce, k1)
                    n0f = n0 + _parabolic(mag, n0)
                    eps = (n1f - n0f) / span - 1.0
        taps = self._fingers(c, n0)
        ep = float(np.sum(self.pilot ** 2))
        h = np.array([c[t] / ep for t in taps])
        nsym = self.n_sym + 1
        m = (self.data_start_chip + np.arange(nsym)[:, None] * self.N + np.arange(self.N)[None, :]) * self.sps
        me = (self.end_pilot_chip + np.arange(len(self.pilot))) * self.sps
        z = np.empty((len(taps), nsym), dtype=complex)
        h_end = np.zeros(len(taps), dtype=complex)
        for i, t in enumerate(taps):
            z[i] = np.sum(self._sample(y, t, m, eps) * self._codes, axis=1)
            if self.end_pilot and eps:
                h_end[i] = np.sum(self._sample(y, t, me, eps) * self.pilot[::-1]) / ep
        if self.det == "dbpsk":
            soft = np.sum(np.real(z[:, 1:] * np.conj(z[:, :-1])), axis=0)
        else:
            # Coherent MRC with the finger gains interpolated between the start and end pilots:
            # tracks the residual phase left by the finite resolution of eps.
            if self.end_pilot and eps:
                f = (self.data_start_chip + (np.arange(1, nsym) + 0.5) * self.N) / self.end_pilot_chip
                hk = h[:, None] * (1 - f)[None, :] + h_end[:, None] * f[None, :]
            else:
                hk = h[:, None]
            soft = np.real(np.sum(np.conj(hk) * z[:, 1:], axis=0))
        return soft

    def _sample(self, y, t, m, eps):
        """Baseband at sample offsets m from finger start t, corrected for clock offset eps:
        positions stretched by (1+eps), linear interpolation, and carrier rotation."""
        pos = t + m * (1.0 + eps)
        idx = np.clip(pos, 0, len(y) - 2)
        i0 = np.floor(idx).astype(int)
        fr = idx - i0
        s = (1 - fr) * y[i0] + fr * y[i0 + 1]
        if eps:
            # A clip stretched by (1+eps) arrives with carrier fc/(1+eps) ~ fc(1-eps): its
            # baseband phase falls at 2*pi*fc*eps rad/s, so rotate it back up.
            s = s * np.exp(2j * np.pi * self.fc * eps * (pos - t) / FS)
        return s

    def decode(self, waveform: np.ndarray):
        soft = self.soft_values(waveform)
        if soft is None:
            return None
        if self.coded:
            return self.fec.decode(soft)
        return (soft < 0).astype(np.uint8)


def _parabolic(v: np.ndarray, k: int) -> float:
    """Sub-sample offset of a peak at k from a parabola through v[k-1], v[k], v[k+1]."""
    if k <= 0 or k >= len(v) - 1:
        return 0.0
    a, b, c = v[k - 1], v[k], v[k + 1]
    den = a - 2 * b + c
    return 0.0 if den == 0 else float(0.5 * (a - c) / den)


def cm_bits_to_symbols(bits: np.ndarray) -> np.ndarray:
    """bit 0 -> +1, bit 1 -> -1."""
    return 1.0 - 2.0 * np.asarray(bits, dtype=np.float64)
