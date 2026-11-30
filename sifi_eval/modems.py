"""Modem objects for the harness.

Interface (duck-typed; see ``Modem``):
    name: str                    unique, used in JSON
    fs: int                      sample rate (48000)
    band_hz: (f_lo, f_hi)        occupied band, used by sifi_eval.snr
    n_bits: int                  payload bits per frame
    encode(bits) -> waveform     bits: uint8 array of length n_bits
    decode(waveform) -> bits | None   None = no frame accepted (erasure)
Optional, for continuous recordings: ``session(...)`` and ``decode_stream(...)``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Protocol

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiment-2b"))
sys.path.insert(0, str(ROOT / "experiment-2b" / "sync"))

FS = 48000


class Modem(Protocol):
    name: str
    fs: int
    band_hz: tuple[float, float]
    n_bits: int

    def encode(self, bits: np.ndarray) -> np.ndarray: ...
    def decode(self, waveform: np.ndarray) -> np.ndarray | None: ...


def _bits_to_text(bits: np.ndarray) -> str:
    """6 bits per character, values 0..63 -> ASCII 32..95 (all inside the 95-value alphabet)."""
    b = np.asarray(bits, dtype=np.uint8)
    assert len(b) % 6 == 0
    return "".join(chr(32 + int("".join(map(str, b[i:i + 6])), 2)) for i in range(0, len(b), 6))


def _text_to_bits(text: str) -> np.ndarray:
    return np.array([int(c) for ch in text for c in format(ord(ch) - 32, "06b")], dtype=np.uint8)


class MFSK:
    """96-MFSK from prompt B3 (fec/modem.py) with the B2 V7 sync (fec/link.py)."""

    def __init__(self, cfg=None, n_chars: int = 11):
        from fec import modem as m
        self._m = m
        self.cfg = cfg if cfg is not None else m.Config()
        self.fs = m.SR
        self.band_hz = (m.FMIN - m.DF / 2, m.FMAX + m.DF / 2)
        self.n_bits = 6 * n_chars
        self.name = f"mfsk96_{self.cfg.name}_{n_chars}ch"

    def encode(self, bits):
        return self._m.build_frame(_bits_to_text(bits), self.cfg)

    def decode(self, waveform):
        from fec import link
        for f in link.receive(np.asarray(waveform, dtype=np.float64), self.cfg):
            if f["ok"] and len(f["text"]) * 6 == self.n_bits and all(32 <= ord(c) <= 95 for c in f["text"]):
                return _text_to_bits(f["text"])
        return None


class Exp2Browser:
    """Experiment 2 as frozen at SiFi tag baseline-exp2: transmitter broadcast_mfsk.py,
    receiver = Python port of the browser page mfsk.html (sifi_eval.browser_port).

    Frame-level use: encode() builds one frame at (tone_ms, gap_ms); decode() runs the
    ported page receiver on the waveform and returns the first accepted frame's bits.
    Session use (A3 reproduction): session() rebuilds Experiment 2's continuous
    recording; decode_stream() returns every frame the page receiver reports.
    """

    def __init__(self, tone_ms: int = 30, gap_ms: int = 15, n_chars: int = 11):
        from sifi_eval import sifi_ref as ref
        self._ref = ref
        mf = ref.mf
        self.fs = 48000
        self.band_hz = (mf.FMIN - mf.DF / 2, mf.FMAX + mf.DF / 2)
        self.tone_ms, self.gap_ms = tone_ms, gap_ms
        self.n_bits = 6 * n_chars
        self.name = f"exp2_browser_{tone_ms}/{gap_ms}_{n_chars}ch"

    def encode(self, bits):
        return self._ref.mf.build_frame(_bits_to_text(bits), self.tone_ms, self.gap_ms, self.fs) * self._ref.AMP

    def decode(self, waveform):
        for r in self.decode_stream(waveform):
            if r["ok"] and len(r["text"]) * 6 == self.n_bits and all(32 <= ord(c) <= 95 for c in r["text"]):
                return _text_to_bits(r["text"])
        return None

    def session(self):
        """(waveform, plan) of the Experiment 2 recording: 8 speeds x 4 messages."""
        return self._ref.build_recording(self._ref.SPEEDS, self._ref.MESSAGES)

    def decode_stream(self, waveform):
        from sifi_eval.browser_port import Receiver
        return Receiver().run(np.asarray(waveform, dtype=np.float32))
