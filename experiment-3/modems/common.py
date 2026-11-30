"""Shared pieces for the Experiment 3 modems (prompt C2). Pure numpy/scipy.

* spreading codes: m-sequences (scipy.signal.max_len_seq), Gold codes, keyed chips
* root-raised-cosine (RRC) chip shaping, carrier up/down conversion
* frame FEC: CRC-16 + rate-1/2 K=7 convolutional code + block interleaver
"""
from __future__ import annotations

from math import ceil

import numpy as np
from scipy.signal import fftconvolve, max_len_seq

FS = 48000

# ----------------------------------------------------------------- codes
# Feedback taps for scipy.signal.max_len_seq (primitive polynomials).
MSEQ_TAPS = {6: [5], 7: [6], 9: [5]}       # x^6+x+1, x^7+x+1, x^9+x^4+1


def mseq(degree: int, taps=None) -> np.ndarray:
    """+/-1 m-sequence of length 2^degree - 1."""
    t = taps if taps is not None else MSEQ_TAPS.get(degree)
    return max_len_seq(degree, taps=t)[0].astype(np.float64) * 2 - 1


def periodic_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """R[k] = sum_n a[n] b[(n+k) mod N]."""
    return np.real(np.fft.ifft(np.conj(np.fft.fft(a)) * np.fft.fft(b)))


def gold_family(degree: int = 7) -> np.ndarray:
    """Gold codes of length 2^n - 1 from a preferred pair (n = 7: x^7+x+1 and x^7+x^3+x^2+x+1).

    Returns an array (2^n + 1, 2^n - 1) of +/-1 codes."""
    if degree != 7:
        raise ValueError("only degree 7 is defined")
    u = max_len_seq(7, taps=[6])[0]
    v = max_len_seq(7, taps=[4, 5, 6])[0]
    codes = [u, v] + [u ^ np.roll(v, -k) for k in range(len(u))]
    return np.array(codes, dtype=np.float64) * 2 - 1


def keyed_chips(key: int, index: int, n: int) -> np.ndarray:
    """+/-1 chips from a keyed counter-based generator (numpy Philox).

    NOT cryptographically secure: C1 proposed ChaCha20/AES-CTR, but the C2 rule is pure
    numpy/scipy. Prompt E1 replaces this with a cryptographic generator."""
    # The index goes in the HIGHEST counter word: Philox increments the lowest word, so
    # putting the index there would make bit k's stream the stream of bit k-1 shifted by
    # one block (found by test_keyed_chips_are_uncorrelated).
    g = np.random.Generator(np.random.Philox(key=key, counter=[0, 0, 0, index]))
    return g.integers(0, 2, n).astype(np.float64) * 2 - 1


# ----------------------------------------------------------------- pulse shaping
def rrc(beta: float, sps: int, span: int = 8) -> np.ndarray:
    """Root-raised-cosine impulse response, unit energy, `span` chips each side."""
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(ti) - 1 / (4 * beta)) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / (
                np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def shape(chips: np.ndarray, sps: int, pulse: np.ndarray) -> np.ndarray:
    """Impulses every sps samples, filtered by the pulse (delay = (len(pulse)-1)/2)."""
    up = np.zeros(len(chips) * sps)
    up[::sps] = chips
    return fftconvolve(up, pulse)


def upconvert(bb: np.ndarray, fc: float) -> np.ndarray:
    t = np.arange(len(bb)) / FS
    return np.sqrt(2) * np.real(bb * np.exp(2j * np.pi * fc * t))


def downconvert(x: np.ndarray, fc: float, pulse: np.ndarray) -> np.ndarray:
    """Complex baseband after the chip-matched filter (delay = (len(pulse)-1)/2)."""
    t = np.arange(len(x)) / FS
    return fftconvolve(np.sqrt(2) * x * np.exp(-2j * np.pi * fc * t), pulse)


# ----------------------------------------------------------------- FEC
def crc16(bits: np.ndarray) -> np.ndarray:
    """CRC-16/CCITT-FALSE over a bit array (MSB first)."""
    crc = 0xFFFF
    for b in bits:
        top = ((crc >> 15) & 1) ^ int(b)
        crc = ((crc << 1) & 0xFFFF) ^ (0x1021 if top else 0)
    return np.array([(crc >> (15 - i)) & 1 for i in range(16)], dtype=np.uint8)


def interleave_perm(n: int) -> np.ndarray:
    r = max(1, int(ceil(np.sqrt(n))))
    c = int(ceil(n / r))
    idx = np.arange(r * c).reshape(r, c).T.ravel()
    return idx[idx < n]


class FEC:
    """payload -> payload + CRC-16 -> rate-1/2 K=7 conv. code (terminated) -> interleaver.

    decode() takes soft values (positive = bit 0) and runs unquantised Viterbi."""

    def __init__(self, n_payload: int):
        from commpy.channelcoding import Trellis
        self.trellis = Trellis(np.array([6]), np.array([[0o133, 0o171]]))
        self.n_payload = n_payload
        self.n_coded = 2 * (n_payload + 16 + 6)
        self.perm = interleave_perm(self.n_coded)
        self.inv = np.empty_like(self.perm)
        self.inv[self.perm] = np.arange(self.n_coded)

    def encode(self, bits: np.ndarray) -> np.ndarray:
        from commpy.channelcoding import conv_encode
        b = np.concatenate([np.asarray(bits, dtype=np.uint8), crc16(bits)])
        return conv_encode(b, self.trellis, "term").astype(np.uint8)[self.perm]

    def decode(self, soft: np.ndarray):
        from commpy.channelcoding import viterbi_decode
        s = np.asarray(soft, dtype=np.float64)[self.inv]
        s = s / (np.mean(np.abs(s)) + 1e-12)
        # commpy "unquantized" expects real values with bit 1 -> positive (checked empirically
        # and in tests/test_modems.py), so negate our "positive = bit 0" soft values.
        dec = viterbi_decode(-s, self.trellis, tb_depth=35, decoding_type="unquantized").astype(np.uint8)
        b = dec[: self.n_payload + 16]
        pay, crc = b[: self.n_payload], b[self.n_payload:]
        return pay if np.array_equal(crc16(pay), crc) else None
