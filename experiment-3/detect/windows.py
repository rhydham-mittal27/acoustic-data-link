"""Willie's observation windows for C3 (threat model A4: W1-W10, D1-D5, S1-S3).

* Rooms: BUT ReverbDB only. It is the only part of the channel bank with measured
  noise-only audio ("silence", 60 s per microphone position, 16 kHz). Tuning rooms -> training
  and thresholds; test rooms -> evaluation (the B1 split).
* H0 window: 12 s of a silence recording from a room of the set, natural level (one global gain).
* H1 window: the same kind of noise + one frame of the waveform, at a uniformly random offset
  (W3: Willie does not know the timing), passed through a DIFFERENT BUT IR of the same room
  than Bob's (Willie is elsewhere in the room). IRs are unit-energy (B1), so path loss is not
  modelled; results are also reported against SNR at Willie.
* Transmit power: Eb/N0 per payload bit relative to the room-noise floor in the modem's band,
  N0 = median over tuning silence recordings of (in-band noise power / bandwidth). Same axis
  as C2, so Bob's results from C2 line up.
* Everything is resampled to 16 kHz (the recordings' rate); all waveforms lie below 7 kHz.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent
ROOT = EXP3.parent
sys.path.insert(0, str(EXP3))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiment-2b"))

FS_W = 16000                      # Willie's processing rate
TW_S = 12.0                       # window length (>= 2 frames for every modem; proposal T2)
NW = int(TW_S * FS_W)
BUT = ROOT / "experiment-2b" / "data" / "raw" / "but" / "extracted"


@lru_cache(maxsize=1)
def split_rooms():
    s = json.loads((ROOT / "experiment-2b" / "data" / "split.json").read_text())["sets"]["but"]
    return {k: [r.replace("but_", "") for r in v] for k, v in s.items()}


@lru_cache(maxsize=2)
def silence_files(which: str) -> list[Path]:
    rooms = split_rooms()["tuning" if which == "tuning" else "test"]
    return sorted(p for r in rooms for p in (BUT / r).glob("MicID*/SpkID*/*/silence/silence_16kHz_60sec.v00.wav"))


@lru_cache(maxsize=2)
def but_irs(which: str):
    from channels import bank
    rooms = {"but_" + r for r in split_rooms()["tuning" if which == "tuning" else "test"]}
    return [e for e in bank.index()["channels"] if e["kind"] == "but" and e["room"] in rooms]


def room_of_file(p: Path) -> str:
    return p.relative_to(BUT).parts[0]


def read_noise(path: Path, start: int, n: int) -> np.ndarray:
    x, fs = sf.read(str(path), start=start, frames=n, dtype="float64", always_2d=True)
    assert fs == FS_W
    return x[:, 0]


def band_power(x, fs, band):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    m = (f >= band[0]) & (f <= band[1])
    return float(2 * np.sum(np.abs(X[m]) ** 2) / len(x) ** 2)


@lru_cache(maxsize=8)
def noise_floor(band: tuple[float, float], n_files: int = 300) -> float:
    """N0 reference: median in-band noise PSD (power / Hz) over tuning silence recordings."""
    files = silence_files("tuning")
    idx = np.random.default_rng(12345).choice(len(files), min(n_files, len(files)), replace=False)
    vals = [band_power(read_noise(files[i], 0, 20 * FS_W), FS_W, band) / (band[1] - band[0]) for i in idx]
    return float(np.median(vals))


def to16k(x48: np.ndarray) -> np.ndarray:
    return resample_poly(x48, 1, 3)


def h0_window(which: str, rng: np.random.Generator) -> dict:
    files = silence_files(which)
    p = files[rng.integers(len(files))]
    start = int(rng.integers(0, 60 * FS_W - NW))
    return dict(x=read_noise(p, start, NW), room=room_of_file(p))


def h1_window(modem, ebn0_db: float, which: str, rng: np.random.Generator) -> dict:
    """Noise from a random recording + one frame through a random same-room IR."""
    from channels import bank
    w = h0_window(which, rng)
    irs = [e for e in but_irs(which) if e["room"] == "but_" + w["room"]]
    e = irs[rng.integers(len(irs))]
    bits = rng.integers(0, 2, modem.n_bits).astype(np.uint8)
    tx = np.asarray(modem.encode(bits), dtype=np.float64)
    T = len(tx) / modem.fs
    band = tuple(modem.band_hz)
    n0 = noise_floor(band)
    p_target = 10 ** (ebn0_db / 10) * n0 * modem.n_bits / T              # Eb/N0 = P T / (n N0)
    p_tx = band_power(tx, modem.fs, band)
    y = fftconvolve(tx * np.sqrt(p_target / p_tx), bank.load_ir(e["id"]))
    y16 = to16k(y)
    off = int(rng.integers(0, NW - len(y16))) if len(y16) < NW else 0
    s = np.zeros(NW)
    s[off: off + len(y16)] = y16[: NW - off]
    seg = s[off: off + int(T * FS_W)]
    snr_w = 10 * np.log10(band_power(seg, FS_W, band) /
                          (band_power(w["x"], FS_W, band) + 1e-30))
    return dict(x=w["x"] + s, room=w["room"], ir=e["id"], snr_willie_db=float(snr_w), offset=off)
