"""96-MFSK modem with optional error correction (prompt B3).

Frame = V7 preamble (480 ms chirp, 0.9-6.9 kHz) + pre gap + header + payload.

Header
* plain (Experiment 2): 4 tones at 60/20 ms, 95-ary step-coded
  [tone_ms, gap_ms, n_chars // 95, n_chars % 95].
* hdr_rs (ADDED factor, not in the library's list): n_chars as 8 bits + 4 zero bits,
  RS over GF(64) with 4 parity symbols (corrects 2 symbol errors), sent at 60/20 ms
  with the payload's tone mapping. tone_ms/gap_ms become fixed link parameters.

Payload modes
* "char": Experiment 2 coding. One 95-ary step-coded tone per character + 3-tone CRC-16.
* "bits": chars (7 bits each) + CRC-16 (16 bits)
      -> [RS over GF(64), nsym=8 (t=4), outer]   (reedsolo)
      -> [convolutional code r=1/2, K=7 (133,171), Viterbi, hard] (scikit-commpy)
      -> [block interleaver] (bit level if conv is on; else on tone symbols)
      -> tone symbols -> tones.

Tone mapping (the "recent-tone exclusion" factor)
* banks = 1: differential step coding as in Experiment 2, 64-ary (6 bits/tone):
  t_k = (t_{k-1} + 1 + v_k) mod 96. Never repeats the previous tone, but one wrong tone
  corrupts two symbols (the next symbol is decoded relative to it).
* banks = B > 1: the 96 tones are split into B interleaved banks {b, b+B, b+2B, ...};
  tone symbol k uses bank k mod B, value v -> tone (k mod B) + B*v. A tone cannot recur
  within B-1 symbols, and decoding has no memory (no error propagation).
  B = 3: 32 tones/bank, 5 bits/tone. B = 6: 16 tones/bank, 4 bits/tone.
  (A first design excluded the last K *data-dependent* tones; a unit test showed one wrong
  tone then corrupts up to K later symbols, so it was abandoned.)

"RS over characters" is not possible with one character per tone: a 7-bit character
needs GF(128) and a tone carries at most 96 values. RS works on 6-bit symbols of the
bit stream instead (GF(64), codeword <= 63 symbols).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, log2

import numpy as np
from commpy.channelcoding import Trellis, conv_encode, viterbi_decode
from reedsolo import ReedSolomonError, RSCodec

SR = 48000
FMIN, FMAX, NT = 900.0, 6900.0, 96
DF = (FMAX - FMIN) / (NT - 1)
HT, HG = 0.060, 0.020
AMP = 0.05
RS_NSYM = 8
RS = RSCodec(RS_NSYM, nsize=63, c_exp=6, prim=0x43)          # GF(2^6), x^6 + x + 1
RS_HDR = RSCodec(4, nsize=63, c_exp=6, prim=0x43)
TRELLIS = Trellis(np.array([6]), np.array([[0o133, 0o171]]))
BITS_PER_CHAR = log2(95)                                       # information per character
HDR_BITS = 36                                                  # 6 GF(64) symbols


@dataclass(frozen=True)
class Config:
    mode: str = "bits"          # "bits" or "char"
    rs: bool = False
    conv: bool = False
    interleave: bool = False
    banks: int = 1              # 1 = Exp. 2 step coding; 3 or 6 = bank cycling (exclusion)
    tone_ms: int = 30
    gap_ms: int = 15
    pre_ms: int = 40            # silence between preamble and header
    hdr_rs: bool = False        # ADDED factor: RS-coded header

    @property
    def name(self) -> str:
        h = "_hRS" if self.hdr_rs else ""
        if self.mode == "char":
            return f"char_{self.tone_ms}/{self.gap_ms}_pre{self.pre_ms}{h}"
        parts = [p for p, on in (("RS", self.rs), ("CC", self.conv), ("IL", self.interleave)) if on]
        return "+".join(parts or ["none"]) + f"_B{self.banks}_{self.tone_ms}/{self.gap_ms}_pre{self.pre_ms}{h}"

    @property
    def bits_per_tone(self) -> int:
        return 6 if self.banks == 1 else int(log2(NT // self.banks))

    @property
    def n_header(self) -> int:
        return ceil(HDR_BITS / self.bits_per_tone) if self.hdr_rs else 4

    def dict(self):
        return asdict(self) | {"name": self.name}


# ------------------------------------------------------------------ helpers
def crc16(vals) -> int:
    crc = 0xFFFF
    for b in vals:
        crc ^= (b & 0xFF) << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def to_values(msg: str) -> list[int]:
    return [ord(c) - 32 if 32 <= ord(c) <= 126 else ord("?") - 32 for c in msg]


def int_bits(v: int, n: int) -> list[int]:
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def bits_int(b) -> int:
    v = 0
    for x in b:
        v = (v << 1) | int(x)
    return v


def pack(bits, w: int) -> list[int]:
    bits = list(bits) + [0] * (-len(bits) % w)
    return [bits_int(bits[i:i + w]) for i in range(0, len(bits), w)]


def unpack(syms, w: int) -> list[int]:
    return [b for s in syms for b in int_bits(int(s), w)]


def perm(n: int) -> np.ndarray:
    """Square-ish block interleaver: write row-wise into R x C, read column-wise."""
    r = max(1, int(ceil(np.sqrt(n))))
    c = int(ceil(n / r))
    idx = np.arange(r * c).reshape(r, c).T.ravel()
    return idx[idx < n]


def inverse(p: np.ndarray) -> np.ndarray:
    inv = np.empty(len(p), dtype=int)
    inv[p] = np.arange(len(p))
    return inv


def chirp(dur=0.480, f0=FMIN, f1=FMAX):
    t = np.arange(int(round(dur * SR))) / SR
    k = (f1 - f0) / dur
    x = np.sin(2 * np.pi * (f0 * t + 0.5 * k * t * t))
    r = int(0.005 * SR)
    e = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    x[:r] *= e
    x[-r:] *= e[::-1]
    return x


PREAMBLE = chirp()


def candidates(k: int, prev: int, cfg: Config) -> np.ndarray:
    """Tones that tone-symbol k may use, in value order (value = index in this list)."""
    if cfg.banks == 1:
        return (prev + 1 + np.arange(64)) % NT
    b = k % cfg.banks
    return b + cfg.banks * np.arange(NT // cfg.banks)


# ------------------------------------------------------------------ encoder
def coded_bits_len(n_chars: int, cfg: Config) -> int:
    nbits = 7 * n_chars + 16
    if cfg.rs:
        nbits = 6 * (ceil(nbits / 6) + RS_NSYM)
    if cfg.conv:
        nbits = 2 * (nbits + 6)
    return nbits


def n_payload_symbols(n_chars: int, cfg: Config) -> int:
    if cfg.mode == "char":
        return n_chars + 3
    return ceil(coded_bits_len(n_chars, cfg) / cfg.bits_per_tone)


def payload_symbols(msg: str, cfg: Config) -> list[int]:
    vals = to_values(msg)
    if cfg.mode == "char":
        c = crc16([cfg.tone_ms, cfg.gap_ms, len(vals) // 95, len(vals) % 95] + vals)
        return vals + [c // 9025, (c // 95) % 95, c % 95]
    bits = [b for v in vals for b in int_bits(v, 7)] + int_bits(crc16(vals), 16)
    if cfg.rs:
        bits = unpack(list(RS.encode(bytearray(pack(bits, 6)))), 6)
    if cfg.conv:
        bits = list(conv_encode(np.array(bits), TRELLIS, "term").astype(int))
        if cfg.interleave:
            bits = list(np.array(bits)[perm(len(bits))])
    syms = pack(bits, cfg.bits_per_tone)
    if cfg.interleave and not cfg.conv:
        syms = list(np.array(syms)[perm(len(syms))])
    return syms


def header_values(n_chars: int, cfg: Config) -> list[int]:
    if cfg.hdr_rs:
        h = list(RS_HDR.encode(bytearray(pack(int_bits(n_chars, 8) + [0, 0, 0, 0], 6))))
        return pack(unpack(h, 6), cfg.bits_per_tone if cfg.mode == "bits" else 6)
    return [cfg.tone_ms, cfg.gap_ms, n_chars // 95, n_chars % 95]


def tone_sequence(msg: str, cfg: Config) -> list[int]:
    n = len(to_values(msg))
    tones, prev, k = [], 0, 0
    hcfg = cfg if cfg.mode == "bits" else Config(banks=1)
    for v in header_values(n, cfg):
        if cfg.hdr_rs:
            prev = int(candidates(k, prev, hcfg)[v])
        else:                                          # 95-ary step coding, as Exp. 2
            prev = (prev + 1 + v) % NT
        tones.append(prev)
        k += 1
    for v in payload_symbols(msg, cfg):
        if cfg.mode == "char":
            prev = (prev + 1 + v) % NT
        else:
            prev = int(candidates(k, prev, cfg)[v])
        tones.append(prev)
        k += 1
    return tones


def symbol_times(n_payload: int, cfg: Config):
    t0 = len(PREAMBLE) / SR + cfg.pre_ms / 1000
    nh = cfg.n_header
    st = [t0 + k * (HT + HG) for k in range(nh)]
    du = [HT] * nh
    T, G = cfg.tone_ms / 1000, cfg.gap_ms / 1000
    st += [t0 + nh * (HT + HG) + j * (T + G) for j in range(n_payload)]
    du += [T] * n_payload
    return st, du


def build_frame(msg: str, cfg: Config) -> np.ndarray:
    tones = tone_sequence(msg, cfg)
    st, du = symbol_times(len(tones) - cfg.n_header, cfg)
    x = np.zeros(int(round((st[-1] + du[-1] + 0.01) * SR)) + 1)
    x[: len(PREAMBLE)] = PREAMBLE
    for idx, s, d in zip(tones, st, du):
        a, n = int(round(s * SR)), int(round(d * SR))
        t = np.arange(n) / SR
        w = np.sin(2 * np.pi * (FMIN + idx * DF) * t)
        r = max(1, min(int(0.002 * SR), n // 10))
        e = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
        w[:r] *= e
        w[-r:] *= e[::-1]
        x[a:a + n] += w
    return x * AMP


def info_bits(msg: str) -> float:
    return len(to_values(msg)) * BITS_PER_CHAR


# ------------------------------------------------------------------ decoder
_DFT: dict[int, np.ndarray] = {}


def tone_powers(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n not in _DFT:
        t = np.arange(n) / SR
        _DFT[n] = np.exp(-2j * np.pi * np.outer(FMIN + np.arange(NT) * DF, t))
    return np.abs(_DFT[n] @ x) ** 2


def ignore_s(T: float) -> float:
    return min(0.2 * T, 0.006)


def decode_frame(y: np.ndarray, pos: int, cfg: Config):
    """Decode a frame whose preamble starts at sample pos. Returns (ok, text, reason, end_sample)."""
    def window(s, d):
        ign = ignore_s(d)
        a, n = pos + int(round((s + ign) * SR)), int(round((d - ign) * SR))
        if a < 0 or a + n > len(y):
            return None
        return y[a:a + n]

    st, du = symbol_times(0, cfg)
    nh = cfg.n_header
    hcfg = cfg if cfg.mode == "bits" else Config(banks=1)
    vals, prev, k = [], 0, 0
    for k in range(nh):
        w = window(st[k], du[k])
        if w is None:
            return False, "", "frame runs past end of audio", len(y)
        p = tone_powers(w)
        if cfg.hdr_rs:
            c = candidates(k, prev, hcfg)
            j = int(np.argmax(p[c]))
            prev = int(c[j])
            vals.append(j)
        else:
            t = int(np.argmax(p))
            vals.append((t - prev - 1) % NT)
            prev = t
    end_hdr = pos + int(round((st[nh - 1] + du[nh - 1]) * SR))
    if cfg.hdr_rs:
        hw = hcfg.bits_per_tone
        try:
            hb = unpack(list(RS_HDR.decode(bytearray(pack(unpack(vals, hw)[:HDR_BITS], 6)))[0]), 6)
        except ReedSolomonError:
            return False, "", "header unreadable", end_hdr
        n = bits_int(hb[:8])
        if not 1 <= n <= 200 or any(hb[8:12]):
            return False, "", "header unreadable", end_hdr
        tone_ms, gap_ms, hi, lo = cfg.tone_ms, cfg.gap_ms, n // 95, n % 95
    else:
        tone_ms, gap_ms, hi, lo = vals
        n = hi * 95 + lo
        if (tone_ms, gap_ms) != (cfg.tone_ms, cfg.gap_ms) or hi > 94 or lo > 94 or not 1 <= n <= 200:
            return False, "", "header unreadable", end_hdr
    npay = n_payload_symbols(n, cfg)
    st, du = symbol_times(npay, cfg)
    end = pos + int(round((st[-1] + du[-1]) * SR))
    syms = []
    for k in range(nh, nh + npay):
        w = window(st[k], du[k])
        if w is None:
            return False, "", "frame runs past end of audio", end
        p = tone_powers(w)
        if cfg.mode == "char":
            t = int(np.argmax(p))
            syms.append((t - prev - 1) % NT)
            prev = t
        else:
            c = candidates(k, prev, cfg)
            j = int(np.argmax(p[c]))
            prev = int(c[j])
            syms.append(j)
    if cfg.mode == "char":
        body, c = syms[:n], syms[n:]
        ok = all(v <= 94 for v in syms) and crc16([tone_ms, gap_ms, hi, lo] + body) == c[0] * 9025 + c[1] * 95 + c[2]
        text = "".join(chr(v + 32) if v <= 94 else "?" for v in body)
        return ok, text, "" if ok else "checksum failed", end
    if cfg.interleave and not cfg.conv:
        syms = list(np.array(syms)[inverse(perm(len(syms)))])
    ncoded = coded_bits_len(n, cfg)
    bits = unpack(syms, cfg.bits_per_tone)[:ncoded]
    if cfg.conv:
        b = np.array(bits, dtype=float)
        if cfg.interleave:
            b = b[inverse(perm(ncoded))]
        bits = list(viterbi_decode(b, TRELLIS, tb_depth=35, decoding_type="hard").astype(int))
    if cfg.rs:
        k_sym = ceil((7 * n + 16) / 6)
        try:
            dec = RS.decode(bytearray(pack(bits[: 6 * (k_sym + RS_NSYM)], 6)))[0]
        except ReedSolomonError:
            return False, "", "RS decoding failed", end
        bits = unpack(list(dec), 6)
    vals = [bits_int(bits[7 * i: 7 * i + 7]) for i in range(n)]
    crc = bits_int(bits[7 * n: 7 * n + 16])
    ok = all(v <= 94 for v in vals) and crc16(vals) == crc
    text = "".join(chr(v + 32) if v <= 94 else "?" for v in vals)
    return ok, text, "" if ok else "checksum failed", end
