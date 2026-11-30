"""End-to-end link for B3: frames -> channel-bank IR -> noise -> V7 sync -> decoder.

Receiver logic (like the page): detection events in time order; an event inside a frame
that is already being decoded is skipped; each accepted event decodes one frame.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "sync"))
from fec import modem as m  # noqa: E402
import evaluate as sync_eval  # noqa: E402  (B2: statistic, events)

SR = m.SR
MESSAGES = ["HELLO WORLD", "Hello, World! 123", "AAAA bbbb LLLL ~~~~",
            "The quick brown fox jumps over the lazy dog."]          # Experiment 2 messages
PAUSE_S, LEAD_S, TAIL_S = 0.6, 0.3, 0.5
SNR_DB = 5.0                    # ~ Experiment 2 noise condition (tone amp 0.05, sigma 0.02)
SYNC_TOL_S = 0.050              # a decoded frame "belongs" to the target if it starts within 50 ms


@lru_cache(maxsize=1)
def sync_threshold() -> float:
    v = json.loads((EXP / "data" / "sync" / "variants.json").read_text())["variants"]
    return next(q for q in v if q["id"] == "V7")["threshold"]


@lru_cache(maxsize=None)
def frame(msg: str, cfg: m.Config) -> np.ndarray:
    return m.build_frame(msg, cfg)


def receive(y: np.ndarray, cfg: m.Config) -> list[dict]:
    s = sync_eval.stat(y, m.PREAMBLE, "cfar")
    busy, out = -1, []
    for pos, val in sync_eval.events(s, sync_threshold()):
        if pos < busy:
            continue
        ok, text, reason, end = m.decode_frame(y, pos, cfg)
        out.append(dict(pos=pos, ok=ok, text=text, reason=reason))
        busy = end + int(0.05 * SR)
    return out


def trial(cfg: m.Config, h: np.ndarray, i: int, snr_db: float = SNR_DB, seed: int = 0) -> dict:
    tgt, prev = MESSAGES[i % 4], MESSAGES[(i + 1) % 4]
    fp, ft = frame(prev, cfg), frame(tgt, cfg)
    lead, pause = np.zeros(int(LEAD_S * SR)), np.zeros(int(PAUSE_S * SR))
    x = np.concatenate([lead, fp, pause, ft, np.zeros(int(TAIL_S * SR))])
    t0 = len(lead) + len(fp) + len(pause)
    y = fftconvolve(x, h)
    d = int(np.argmax(np.abs(h)))
    sig = y[t0 + d: t0 + d + len(ft)]
    noise = np.random.default_rng(seed).standard_normal(len(y))
    y = y + noise * sqrt(np.mean(sig ** 2) / (np.mean(noise ** 2) * 10 ** (snr_db / 10)))
    frames = receive(y, cfg)
    near = [f for f in frames if abs(f["pos"] - (t0 + d)) <= SYNC_TOL_S * SR]
    exact = any(f["ok"] and f["text"] == tgt for f in frames)
    reason = "exact" if exact else (near[0]["reason"] if near else "not synced")
    false_accept = any(f["ok"] and f["text"] not in (tgt, prev) for f in frames)
    return dict(exact=exact, reason=reason, false_accept=false_accept,
                airtime_s=len(ft) / SR, info_bits=m.info_bits(tgt))
