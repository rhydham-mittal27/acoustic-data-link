"""A JANUS-like FH-BFSK modem (prompt D3). NOT the JANUS reference implementation and NOT certified.

Built from J. Potter, J. Alves, D. Green, G. Zappa, I. Nissen, K. McCoy, "The JANUS underwater
communications standard", IEEE UComms 2014 (postprint, NATO CMRE / Ocean Best Practices repository,
hdl:11329/1304), cited below as [P14] with its section letters. The reference code was not found
(prompt library S1), so nothing here has been compared with it.

Confirmed from [P14]
  band Fc = 11520 Hz, Bw = 4160 Hz (9440-13600 Hz)                         [P14 K]
  13 tone pairs, frequency slot width FSw = Bw/26 = 160 Hz                 [P14 G]
  chip duration Cd = 1/FSw = 6.25 ms, one chip per coded symbol            [P14 G, K]
  slot lower edges: FH index k, bit b -> 9440 + 320 k + 160 b Hz           [P14 Table III]
  packet: 64 bits = 56 bits + CRC-8, p(x) = x^8 + x^2 + x + 1, init 0      [P14 C, Table I]
  rate-1/2 convolutional code, constraint length 9,
    g1 = x^8+x^7+x^5+x^3+x^2+x+1, g2 = x^8+x^4+x^3+x^2+1, 8 flush zeros
    -> 2 x (64 + 8) = 144 coded symbols                                   [P14 D]
  interleaver "of constant depth 13" on the 144 symbols                    [P14 D]
  32-chip preamble on the first 32 hop positions, no gaps                  [P14 H]
  optional Tukey window on 2.5 % at each chip edge; optional wake-up tones [P14 I, E]
ASSUMED (not given in [P14]; reasoning in d3_report.tex)
  A1 tone frequency = centre of its 160 Hz slot (Table III gives lower edges)
  A2 hop sequence s_n = 7 n mod 13 ([P14 F] says only "Galois-field arithmetic with a primitive
     prime"; this is a GF(13) sequence that uses all 13 slots per period with large steps)
  A3 interleaver: output position of coded symbol k is 13 k mod 144
  A4 32nd preamble chip = 1 (the printed sequence has 31 digits = a period-15 m-sequence repeated;
     the next element of that period is 1)
  A5 bit order: most significant bit first; CRC computed MSB-first over the 56 bits
  A6 the 32-chip preamble is followed directly by the 144 data chips (no wake-up tones: optional,
     for sleeping receivers only [P14 E])
Bit rate: 160 chips/s x rate 1/2 = 80 bit/s of encoder input (derived, see report).
"""
from __future__ import annotations

import numpy as np

FS = 48000
FC, BW = 11520.0, 4160.0
F_LO = FC - BW / 2                          # 9440 Hz
FSW = BW / 26                               # 160 Hz
CD = 1.0 / FSW                              # 6.25 ms
SPC = int(round(CD * FS))                   # 300 samples per chip
N_SLOTS = 13
K = 9                                       # constraint length
G1 = [1, 1, 1, 1, 0, 1, 0, 1, 1]            # coefficients of x^0..x^8 of g1 [P14 D]
G2 = [1, 0, 1, 1, 1, 0, 0, 0, 1]            # coefficients of x^0..x^8 of g2 [P14 D]
CRC_POLY = 0x07                             # x^8 + x^2 + x + 1 (the x^8 term implicit), init 0 [P14 C]
PREAMBLE_31 = "0110101111000100110101111000100"      # as printed in [P14 H]
PREAMBLE = PREAMBLE_31 + "1"                          # A4
N_PAYLOAD, N_CRC, N_FLUSH = 56, 8, K - 1
N_CODED = 2 * (N_PAYLOAD + N_CRC + N_FLUSH)           # 144
INTERLEAVE_DEPTH = 13
TUKEY_EDGE = 0.025                          # 2.5 % at each end [P14 I]


def set_centre(fc: float) -> None:
    """Move the band to another centre frequency with the same Bw = 4160 Hz (so FSw, Cd and 80 bit/s are
    unchanged). JANUS scales its band as Bw ~ Fc/3 [P14 G]; Fc = 12480 Hz gives Bw = Fc/3 exactly (D5)."""
    global FC, F_LO
    FC = float(fc)
    F_LO = FC - BW / 2


# ---------------------------------------------------------------- framing
def crc8(bits) -> list[int]:
    """CRC-8, polynomial x^8+x^2+x+1, initial value 0, MSB-first (A5)."""
    reg = 0
    for b in bits:
        top = ((reg >> 7) & 1) ^ int(b)
        reg = ((reg << 1) & 0xFF) ^ (CRC_POLY if top else 0)
    return [(reg >> (7 - i)) & 1 for i in range(8)]


def conv_encode(bits) -> np.ndarray:
    u = np.concatenate([np.asarray(bits, dtype=np.int64), np.zeros(N_FLUSH, dtype=np.int64)])
    pad = np.concatenate([np.zeros(K - 1, dtype=np.int64), u])
    out = np.empty(2 * len(u), dtype=np.int64)
    for n in range(len(u)):
        window = pad[n:n + K][::-1]                       # u_n, u_{n-1}, ..., u_{n-8}
        out[2 * n] = int(np.dot(window, G1) % 2)
        out[2 * n + 1] = int(np.dot(window, G2) % 2)
    return out


def interleave_perm(n=N_CODED, depth=INTERLEAVE_DEPTH) -> np.ndarray:
    """A3: symbol k goes to position depth*k mod n (a permutation because gcd(13, 144) = 1)."""
    pos = (depth * np.arange(n)) % n
    assert len(set(pos.tolist())) == n
    return pos


def hop_sequence(n) -> np.ndarray:
    """A2: s_m = 7 m mod 13."""
    return (7 * np.arange(n)) % N_SLOTS


def tone_freq(slot, bit) -> np.ndarray:
    """A1: centre of the slot whose lower edge is F_LO + 320 slot + 160 bit [P14 Table III]."""
    return F_LO + 2 * FSW * np.asarray(slot) + FSW * np.asarray(bit) + FSW / 2


def chip_symbols(payload56) -> np.ndarray:
    """Preamble bits followed by the interleaved coded symbols: one BFSK chip each."""
    p = np.asarray(payload56, dtype=np.int64)
    assert len(p) == N_PAYLOAD
    coded = conv_encode(np.concatenate([p, crc8(p)]))
    inter = np.empty(N_CODED, dtype=np.int64)
    inter[interleave_perm()] = coded
    return np.concatenate([np.array([int(c) for c in PREAMBLE]), inter])


def tukey(n=SPC, edge=TUKEY_EDGE) -> np.ndarray:
    w = np.ones(n)
    m = int(round(edge * n))
    if m:
        r = 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m)
        w[:m], w[-m:] = r, r[::-1]
    return w


def modulate(symbols, window=True, seed=None) -> np.ndarray:
    """Time-windowed CW tones of unspecified phase [P14 II]: random phase per chip."""
    rng = np.random.default_rng(seed)
    slots = hop_sequence(len(symbols))
    t = np.arange(SPC) / FS
    w = tukey() if window else np.ones(SPC)
    out = np.empty(len(symbols) * SPC)
    for m, (s, b) in enumerate(zip(slots, symbols)):
        out[m * SPC:(m + 1) * SPC] = w * np.cos(2 * np.pi * tone_freq(s, b) * t + rng.uniform(0, 2 * np.pi))
    return out


# ---------------------------------------------------------------- receiver
def chip_energies(x, start=0, n_chips=None, window=True, hop_offset=0):
    """Square-law energy at both tones of each chip's hop slot (non-coherent BFSK detector).
    hop_offset: hop-sequence index of the first chip (the data section starts at index 32)."""
    n_chips = n_chips if n_chips is not None else (len(x) - start) // SPC
    slots = hop_sequence(hop_offset + n_chips)[hop_offset:]
    t = np.arange(SPC) / FS
    w = tukey() if window else np.ones(SPC)
    seg = x[start:start + n_chips * SPC].reshape(n_chips, SPC) * w
    e = np.empty((n_chips, 2))
    for b in (0, 1):
        f = tone_freq(slots, b)[:, None]
        e[:, b] = np.abs(np.sum(seg * np.exp(-2j * np.pi * f * t[None, :]), axis=1)) ** 2
    return e


def find_start(x, step=25):
    """Preamble sync: maximise sum over 32 chips of (energy at the preamble tone - energy at the other).
    Only starts at which the whole frame (preamble + data) fits in x are considered."""
    last = max(1, len(x) - (len(PREAMBLE) + N_CODED) * SPC + 1)
    score = preamble_scores(x, last)
    # same selection as a coarse search every `step` samples followed by a one-sample refinement
    coarse = np.arange(0, last, step)
    arg = int(coarse[np.argmax(score[coarse])])
    best = score[arg]
    for s in range(max(0, arg - step), min(arg + step, last)):
        if score[s] > best:
            best, arg = score[s], s
    return arg


def find_start_fast(x, dec=6, refine=18):
    """Same detection statistic as find_start, computed faster (D5's 11 s records):
    1. coarse: mix to complex baseband at FC, low-pass and decimate by `dec` (48 -> 8 kHz; the band is
       +-2.08 kHz), compute the windowed-tone energy of each of the 26 distinct preamble tones once at every
       offset, and form the preamble score as a shifted sum over the 32 chips;
    2. fine: evaluate the exact full-rate score (chip_energies) at every sample within +-refine of the
       coarse maximum and return the best one.
    Starts where the whole frame does not fit are excluded, as in find_start."""
    from scipy.signal import resample_poly
    from scipy import fft as sfft
    pre = np.array([int(c) for c in PREAMBLE])
    slots = hop_sequence(len(pre))
    last = max(1, len(x) - (len(PREAMBLE) + N_CODED) * SPC + 1)
    t = np.arange(len(x)) / FS
    xb = resample_poly(x * np.exp(-2j * np.pi * FC * t), 1, dec)            # complex baseband, fs/dec
    fsd, spc = FS / dec, SPC // dec
    wd = tukey(spc)
    td = np.arange(spc) / fsd
    nfft = sfft.next_fast_len(len(xb) + spc)
    X = sfft.fft(xb, nfft)
    energy = {}
    for s_m in set(slots.tolist()):
        for bit in (0, 1):
            f = tone_freq(s_m, bit) - FC
            g = np.zeros(nfft, dtype=complex)
            g[:spc] = wd * np.exp(-2j * np.pi * f * td)
            energy[(s_m, bit)] = np.abs(sfft.ifft(X * np.conj(sfft.fft(np.conj(g)))))[: len(xb)] ** 2
    nd = (last - 1) // dec + 1
    score = np.zeros(nd)
    for m, (s_m, b) in enumerate(zip(slots, pre)):
        a, e = energy[(s_m, b)], energy[(s_m, 1 - b)]
        seg = slice(m * spc, m * spc + nd)
        score += a[seg] - e[seg]
    coarse = int(np.argmax(score)) * dec
    best, arg = -np.inf, coarse
    for s in range(max(0, coarse - refine), min(last, coarse + refine + 1)):
        en = chip_energies(x, s, len(pre))
        sc = np.sum(en[np.arange(len(pre)), pre] - en[np.arange(len(pre)), 1 - pre])
        if sc > best:
            best, arg = sc, s
    return arg


def preamble_scores(x, last):
    """Preamble score at every start s < last, computed by FFT correlation (identical to evaluating
    chip_energies at each s): sum_m |<x_m, tone_pre>|^2 - |<x_m, tone_other>|^2 over the 32 chips."""
    from scipy import fft as sfft
    pre = np.array([int(c) for c in PREAMBLE])
    slots = hop_sequence(len(pre))
    t = np.arange(SPC) / FS
    w = tukey()
    seg = np.asarray(x[: last - 1 + len(pre) * SPC], dtype=float)
    nfft = sfft.next_fast_len(len(seg) + SPC)
    X = sfft.fft(seg, nfft)                                          # one FFT of the recording for all 64 templates
    score = np.zeros(last)
    for m, (s_m, b) in enumerate(zip(slots, pre)):
        for bit, sign in ((b, 1.0), (1 - b, -1.0)):
            g = np.zeros(nfft, dtype=complex)
            g[m * SPC: m * SPC + SPC] = w * np.exp(-2j * np.pi * tone_freq(s_m, bit) * t)
            c = sfft.ifft(X * np.conj(sfft.fft(np.conj(g))))[:last]   # c[s] = sum_n x[s + n] g[n]
            score += sign * np.abs(c) ** 2
    return score


def _trellis():
    """next state and output pair for each (state, input); state = last 8 inputs, newest in bit 0."""
    ns = np.zeros((256, 2), dtype=np.int64)
    out = np.zeros((256, 2, 2), dtype=np.int64)
    for s in range(256):
        hist = [(s >> i) & 1 for i in range(8)]               # u_{n-1} .. u_{n-8}
        for u in (0, 1):
            window = [u] + hist
            out[s, u, 0] = sum(a * g for a, g in zip(window, G1)) % 2
            out[s, u, 1] = sum(a * g for a, g in zip(window, G2)) % 2
            ns[s, u] = ((s << 1) | u) & 0xFF
    return ns, out


NEXT, OUT = _trellis()


def viterbi(metrics) -> np.ndarray:
    """Batch Viterbi. metrics: (B, 144) real, positive favours coded bit 1 (soft) or +-1 (hard).
    Returns (B, 64) decoded bits (flush removed). Branch metric = sum of metric * (2c-1)."""
    B, n2 = metrics.shape
    n = n2 // 2
    pm = np.full((B, 256), -np.inf)
    pm[:, 0] = 0.0
    prev_state = np.zeros((n, B, 256), dtype=np.int16)
    prev_in = np.zeros((n, B, 256), dtype=np.int8)
    sgn = 2 * OUT - 1                                          # (256, 2, 2)
    src = np.arange(256)
    for t in range(n):
        m0, m1 = metrics[:, 2 * t], metrics[:, 2 * t + 1]
        cand = np.full((B, 256), -np.inf)
        cs = np.zeros((B, 256), dtype=np.int16)
        ci = np.zeros((B, 256), dtype=np.int8)
        for u in (0, 1):
            bm = m0[:, None] * sgn[None, :, u, 0] + m1[:, None] * sgn[None, :, u, 1]
            val = pm + bm                                       # (B, 256) indexed by source state
            dst = NEXT[:, u]
            # each destination has exactly two sources (one per oldest bit); resolve by max
            for half in (0, 1):
                sel = (src >> 7) == half
                d = dst[sel]
                v = val[:, sel]
                better = v > cand[:, d]
                cand[:, d] = np.where(better, v, cand[:, d])
                cs[:, d] = np.where(better, src[sel][None, :], cs[:, d])
                ci[:, d] = np.where(better, u, ci[:, d])
        pm = cand
        prev_state[t], prev_in[t] = cs, ci
    state = np.zeros(B, dtype=np.int64)                         # flushed: end in state 0
    bits = np.zeros((B, n), dtype=np.int64)
    rows = np.arange(B)
    for t in range(n - 1, -1, -1):
        bits[:, t] = prev_in[t][rows, state]
        state = prev_state[t][rows, state]
    return bits[:, : n - N_FLUSH]


def decode_chips(e_data, soft=True):
    """e_data: (B, 144, 2) chip energies of the data section -> (payload (B,56), crc_ok (B,))."""
    metric = e_data[..., 1] - e_data[..., 0]
    if not soft:
        metric = np.sign(metric)
    deint = metric[:, interleave_perm()]                        # position 13k mod 144 holds symbol k
    dec = viterbi(deint)
    payload, crc = dec[:, :N_PAYLOAD], dec[:, N_PAYLOAD:]
    ok = np.array([crc8(p) == list(c) for p, c in zip(payload, crc)])
    return payload, ok


def decode(x, soft=True, sync=True, fast=False):
    """fast=True: find_start_fast (D5); default find_start keeps D3/D4 exactly reproducible."""
    start = (find_start_fast(x) if fast else find_start(x)) if sync else 0
    e = chip_energies(x, start + len(PREAMBLE) * SPC, N_CODED, hop_offset=len(PREAMBLE))
    p, ok = decode_chips(e[None], soft)
    return p[0], bool(ok[0]), start


def frame(payload56, window=True, seed=None) -> np.ndarray:
    return modulate(chip_symbols(payload56), window, seed)
