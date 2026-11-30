"""1:1 Python port of the receiver in SiFi si-fi-receiver/mfsk.html (commit 1750fe7).

Ported: setupTemplate, detectBlock (normalised cross-correlation chirp sync),
finalizeChirp, symbolTime, detectTone (Goertzel), pump, finishFrame, and the
audio callback loop (2048-sample chunks from the AudioWorklet).

Faithfulness notes
* The JS ring buffer is Float32Array, so every read returns float32 values; the
  template is Float32Array; sums and FFTs are in double precision (JS numbers,
  Float64Array). The port does the same. numpy's FFT replaces the page's radix-2
  FFT; both are double precision, so correlation values agree to ~1e-12.
* The sliding window energy ``e`` is updated incrementally exactly as in JS.
* Goertzel runs vectorised over the 96 tones; each tone's arithmetic is the same
  sequence of double operations as in JS.
* UI code (pill, progress bar, waterfall) is not ported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

P = dict(FMIN=900, FMAX=6900, N=96, CHIRP=0.12, RAMP=0.005, PRE=0.04, HT=0.06, HG=0.02, MAXLEN=2000)
P["DF"] = (P["FMAX"] - P["FMIN"]) / (P["N"] - 1)
CHUNK = 2048          # AudioWorklet message size in mfsk.html
HOP = 8192


def crc16(vals) -> int:
    crc = 0xFFFF
    for b in vals:
        crc ^= (b & 0xFF) << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def ignore_s(T: float) -> float:
    return min(0.2 * T, 0.006)


def js_round(x: float) -> int:
    """Math.round: half-way cases round towards +infinity."""
    return int(np.floor(x + 0.5))


def template(sr: int) -> np.ndarray:
    n, r = js_round(P["CHIRP"] * sr), js_round(P["RAMP"] * sr)
    k = (P["FMAX"] - P["FMIN"]) / P["CHIRP"]
    t = np.empty(n, dtype=np.float32)
    for i in range(n):          # literal loop: same double arithmetic as JS, then float32 store
        tt = i / sr
        v = np.sin(2 * np.pi * (P["FMIN"] * tt + 0.5 * k * tt * tt))
        if i < r:
            v *= 0.5 - 0.5 * np.cos(np.pi * i / (r - 1))
        if i >= n - r:
            v *= 0.5 - 0.5 * np.cos(np.pi * (n - 1 - i) / (r - 1))
        t[i] = v
    return t


@dataclass
class Receiver:
    sr: int = 48000
    thr: float = 0.20
    trace: bool = False                 # keep every block's best NCC for plotting
    rb: np.ndarray = field(default=None, repr=False)
    total: int = 0
    det_pos: int = 0
    pending: dict | None = None
    frame: dict | None = None
    results: list = field(default_factory=list)
    blocks: list = field(default_factory=list)

    def __post_init__(self):
        self.tpl = template(self.sr)
        self.M = len(self.tpl)
        self.tplE = float(sum(float(v) * float(v) for v in self.tpl))
        nf = 1
        while nf < HOP + self.M:
            nf <<= 1
        self.NF = nf
        tp = np.zeros(nf)
        tp[: self.M] = self.tpl
        self.tplF = np.fft.fft(tp)

    # ---- buffer: the whole input as float32; total = samples "heard" so far ----
    def read(self, start: int, n: int) -> np.ndarray:
        return self.rb[start:start + n]

    # ---- detectBlock -------------------------------------------------------------
    def ncc_block(self, seg: np.ndarray) -> np.ndarray:
        """Correlation divided by sqrt(window energy * template energy), for k in [0, HOP)."""
        M = self.M
        x = np.zeros(self.NF)
        x[: len(seg)] = seg
        corr = np.fft.ifft(np.fft.fft(x) * np.conj(self.tplF)).real
        s = seg.astype(np.float64)
        e = 0.0
        for i in range(M):
            e += s[i] * s[i]
        out = np.empty(HOP)
        for k in range(HOP):
            out[k] = corr[k] / np.sqrt(e * self.tplE) if e > 1e-9 else 0.0
            e += s[k + M] * s[k + M] - s[k] * s[k]
        return out

    def detect_block(self) -> None:
        seg = self.read(self.det_pos, HOP + self.M)
        ncc = self.ncc_block(seg)
        best_k = int(np.argmax(ncc))          # JS keeps the first maximum: same as argmax
        best = float(ncc[best_k])
        pos = self.det_pos + best_k
        if self.trace:
            self.blocks.append((self.det_pos, best_k, best))
        if best > self.thr:
            if self.pending and pos - self.pending["pos"] > 0.03 * self.sr:
                self.finalize()
            if not self.pending or best > self.pending["val"]:
                self.pending = dict(pos=pos, val=best)
        self.det_pos += HOP
        if self.pending and self.det_pos > self.pending["pos"] + 0.03 * self.sr:
            self.finalize()

    def finalize(self) -> None:
        p, self.pending = self.pending, None
        self.frame = dict(s=p["pos"], sync=p["val"], k=0, tones=[], confs=[], vals=[], hdr=None, nsym=4)

    # ---- symbol decoding ---------------------------------------------------------
    def symbol_time(self, f, k):
        t0 = P["CHIRP"] + P["PRE"]
        if k < 4:
            return t0 + k * (P["HT"] + P["HG"]), P["HT"]
        tone, gap = f["hdr"]["tone"], f["hdr"]["gap"]
        return t0 + 4 * (P["HT"] + P["HG"]) + (k - 4) * (tone + gap) / 1000, tone / 1000

    def detect_tone(self, a: int, n: int):
        x = self.read(a, n).astype(np.float64)
        w = 2 * np.pi * (P["FMIN"] + np.arange(P["N"]) * P["DF"]) / self.sr
        c = 2 * np.cos(w)
        s1 = np.zeros(P["N"])
        s2 = np.zeros(P["N"])
        for v in x:
            s = v + c * s1 - s2
            s2 = s1
            s1 = s
        p = s1 * s1 + s2 * s2 - c * s1 * s2
        best, bi, second = -1.0, 0, -1.0
        for j in range(P["N"]):                 # same tie-breaking as the JS loop
            if p[j] > best:
                second, best, bi = best, p[j], j
            elif p[j] > second:
                second = p[j]
        return bi, 10 * np.log10((best + 1e-12) / (second + 1e-12))

    def pump(self) -> None:
        f = self.frame
        if not f:
            return
        while f["k"] < f["nsym"]:
            st, T = self.symbol_time(f, f["k"])
            ign = ignore_s(T)
            a, n = f["s"] + js_round((st + ign) * self.sr), js_round((T - ign) * self.sr)
            if a + n > self.total:
                break
            tone, conf = self.detect_tone(a, n)
            prev = f["tones"][f["k"] - 1] if f["k"] else 0
            v = ((tone - prev - 1) % P["N"] + P["N"]) % P["N"]
            f["tones"].append(tone); f["confs"].append(conf); f["vals"].append(v); f["k"] += 1
            if f["k"] == 4:
                tone_ms, gap_ms, hi, lo = f["vals"]
                ln = hi * 95 + lo
                if tone_ms < 10 or tone_ms > 94 or gap_ms > 94 or hi > 94 or lo > 94 or ln < 1 or ln > P["MAXLEN"]:
                    return self.finish(False, "header unreadable")
                f["hdr"] = dict(tone=tone_ms, gap=gap_ms, len=ln)
                f["nsym"] = 4 + ln + 3
        if f["hdr"] and f["k"] == f["nsym"]:
            vals, ln = f["vals"], f["hdr"]["len"]
            body, c = vals[: 4 + ln], vals[4 + ln:]
            ok = all(v <= 94 for v in c) and crc16(body) == c[0] * 9025 + c[1] * 95 + c[2] and all(v <= 94 for v in body)
            self.finish(ok, "" if ok else "checksum failed")

    def finish(self, ok: bool, reason: str) -> None:
        f, self.frame, self.pending = self.frame, None, None
        st, T = self.symbol_time(f, max(0, f["k"] - 1))
        self.det_pos = max(self.det_pos, f["s"] + js_round((st + T + 0.05) * self.sr))
        text = "".join(chr(v + 32) if v <= 94 else "¿" for v in f["vals"][4:4 + f["hdr"]["len"]]) if f["hdr"] else ""
        self.results.append(dict(ok=ok, reason=reason, text=text, sync=round(f["sync"], 3),
                                 pos=round(f["s"] / self.sr, 4),
                                 tone=f["hdr"]["tone"] if f["hdr"] else None,
                                 gap=f["hdr"]["gap"] if f["hdr"] else None))

    # ---- audio callback loop -------------------------------------------------------
    def run(self, x: np.ndarray) -> list:
        self.rb = np.asarray(x, dtype=np.float32)
        for start in range(0, len(self.rb) - CHUNK + 1, CHUNK):   # worklet posts full 2048 buffers only
            self.total = start + CHUNK
            if self.frame:
                self.pump()
            else:
                while not self.frame and self.total >= self.det_pos + HOP + self.M:
                    self.detect_block()
            if self.frame:
                self.pump()
        return self.results
