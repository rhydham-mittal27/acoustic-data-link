"""Generate the C5 playback files and their manifest (deterministic: same seed, same files).

    uv run python experiment-3/c5/make_playback.py

Writes to experiment-3/c5/playback/ (git-ignored; rerun to regenerate):
  sweep.wav    3 exponential sine sweeps, 50 Hz - 22 kHz, 10 s each, 4 s silence between (step 1)
  level.wav    30 s of each waveform back to back, same RMS as the session (step 2: read dB(A))
  session.wav  one placement: start marker, 50 MFSK frames, then 50 W1, then 50 W2, end marker (step 3; played 6 times)
and experiment-3/data/c5/manifest.json: every frame's payload bits, start sample and the SHA-256
of each file. All payloads are synthetic random bits.
"""
from __future__ import annotations

import json
from math import log

import numpy as np
import soundfile as sf

from common import DATA, FS, MANIFEST, PLAY, WAVEFORMS, make_modem, sha256

SEED = 505
MARKER_SEED, MARKER_S = 909, 0.5
N_FRAMES = 50
LEAD_S, GAP_S, BLOCK_GAP_S, TAIL_S = 3.0, 1.5, 5.0, 3.0
RMS_DBFS = -18.0                     # every waveform at the same digital RMS -> same acoustic level
SWEEP = dict(f1=50.0, f2=22000.0, T=10.0, reps=3, gap_s=4.0, amp_dbfs=-6.0, fade_s=0.05)


def ess(f1, f2, T, fs=FS):
    """Exponential sine sweep (Farina) and its inverse filter."""
    t = np.arange(int(T * fs)) / fs
    R = log(f2 / f1)
    x = np.sin(2 * np.pi * f1 * T / R * (np.exp(t * R / T) - 1))
    inv = x[::-1] * np.exp(-t * R / T)                 # amplitude compensation (-6 dB/oct)
    return x, inv


def fade(x, n):
    w = np.ones(len(x))
    r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    w[:n], w[-n:] = r, r[::-1]
    return x * w


def make_sweep():
    s = SWEEP
    x, _ = ess(s["f1"], s["f2"], s["T"])
    x = fade(x, int(s["fade_s"] * FS)) * 10 ** (s["amp_dbfs"] / 20)
    gap = np.zeros(int(s["gap_s"] * FS))
    out = np.concatenate([gap] + sum([[x, gap] for _ in range(s["reps"])], []))
    starts = [len(gap) + i * (len(x) + len(gap)) for i in range(s["reps"])]
    return out, starts


def scale_to(x, rms_dbfs):
    return x * 10 ** (rms_dbfs / 20) / np.sqrt(np.mean(x ** 2))


def make_session(rng):
    # Alignment markers: frames repeat the same preamble and header every few seconds, and through a
    # reverberant room a frame-shaped template matches every frame almost equally well (found by
    # selftest.py). A fixed-seed noise burst has no look-alike anywhere in the session.
    mk = marker()
    parts, frames, t = [np.zeros(int(LEAD_S * FS)), mk, np.zeros(int(GAP_S * FS))], [], int(LEAD_S * FS)
    markers = [t]
    t += len(mk) + int(GAP_S * FS)
    gains = {}
    for bi, name in enumerate(WAVEFORMS):
        m = make_modem(name)
        bits = [rng.integers(0, 2, m.n_bits).astype(np.uint8) for _ in range(N_FRAMES)]
        waves = [np.asarray(m.encode(b), dtype=np.float64) for b in bits]
        g = 10 ** (RMS_DBFS / 20) / np.sqrt(np.mean(np.concatenate(waves) ** 2))
        gains[name] = float(g)
        for k, (b, w) in enumerate(zip(bits, waves)):
            frames.append(dict(waveform=name, index=k, start=t, length=len(w),
                               bits="".join(map(str, b.tolist()))))
            parts += [w * g, np.zeros(int(GAP_S * FS))]
            t += len(w) + int(GAP_S * FS)
        if bi < len(WAVEFORMS) - 1:
            parts.append(np.zeros(int(BLOCK_GAP_S * FS)))
            t += int(BLOCK_GAP_S * FS)
    markers.append(t)
    parts += [mk, np.zeros(int(TAIL_S * FS))]
    return np.concatenate(parts), frames, gains, markers


def marker():
    """0.5 s of band-limited (1-7 kHz) noise from a fixed seed, at the session RMS."""
    r = np.random.default_rng(MARKER_SEED)
    x = r.standard_normal(int(MARKER_S * FS))
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    X[(f < 1000) | (f > 7000)] = 0
    return fade(scale_to(np.fft.irfft(X, len(x)), RMS_DBFS), int(0.01 * FS))


def make_level(gains, rng):
    out = []
    for name in WAVEFORMS:
        m = make_modem(name)
        seg = []
        while sum(map(len, seg)) < 30 * FS:
            seg.append(np.asarray(m.encode(rng.integers(0, 2, m.n_bits).astype(np.uint8)), dtype=np.float64))
        out.append(np.concatenate(seg)[: 30 * FS] * gains[name])
        out.append(np.zeros(2 * FS))
    return np.concatenate(out)


def main():
    PLAY.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    sweep, sweep_starts = make_sweep()
    session, frames, gains, markers = make_session(rng)
    level = make_level(gains, rng)
    files = {}
    for name, x in (("sweep.wav", sweep), ("level.wav", level), ("session.wav", session)):
        peak = float(np.max(np.abs(x)))
        assert peak < 0.89, f"{name} peak {peak:.2f} would clip (> -1 dBFS)"
        p = PLAY / name
        sf.write(str(p), x.astype(np.float32), FS, subtype="PCM_24")
        files[name] = dict(sha256=sha256(p), seconds=round(len(x) / FS, 3), peak_dbfs=round(20 * np.log10(peak), 2))
    man = dict(seed=SEED, fs=FS, rms_dbfs=RMS_DBFS, gains=gains, n_frames=N_FRAMES, lead_s=LEAD_S, gap_s=GAP_S,
               block_gap_s=BLOCK_GAP_S, markers=markers, marker_s=MARKER_S,
               marker_seed=MARKER_SEED, sweep=SWEEP | dict(starts=sweep_starts), files=files, frames=frames,
               waveforms={n: make_modem(n).name if hasattr(make_modem(n), "name") else n for n in WAVEFORMS})
    MANIFEST.write_text(json.dumps(man, indent=1))
    for k, v in files.items():
        print(f"{k:12s} {v['seconds'] / 60:5.1f} min  peak {v['peak_dbfs']:6.2f} dBFS  sha256 {v['sha256'][:16]}...")
    print(f"manifest: {len(frames)} frames -> {MANIFEST}")


if __name__ == "__main__":
    main()
