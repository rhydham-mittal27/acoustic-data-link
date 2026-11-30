"""D5 step 1: Watermark input signals for the JANUS-like baseline and W2 (run from the repository root,
Python 3.14 env, because W2 comes from experiment-3/modems):

    uv run python experiment-4/d5_signals.py

Watermark V1.0 (readme, step 1) takes one .mat file per signal in Watermark/input/signals/ with
  x      signal time series in passband (column)
  fs_x   sampling rate (Hz)
  nBits  number of information bits
and stacks copies of that one signal into packets, so every packet of a signal carries the same bits;
they are stored next to the signal in d5_payloads.json for the receivers.
Band: both signals in 10.40-14.56 kHz (Fc = 12.48 kHz, Bw = 4160 Hz = Fc/3, JANUS's band rule), inside
the 10-18 kHz band of NOF1 and NCS1. The best C2 waveform by D4's pooled goodput is W2 (chirp BOK).
No trailing zeros (readme: keep the signal compact).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT / "experiment-3", ROOT):
    sys.path.insert(0, str(p))
FS = 48000
FC = 12480.0
BAND = (FC - 2080.0, FC + 2080.0)
SIG = HERE / "watermark" / "Watermark" / "input" / "signals"
SEED = 2016


def main():
    import janus_like as J
    from modems import W2
    rk = json.loads((ROOT / "experiment-3" / "data" / "rake_choice.json").read_text())["choice"]
    rng = np.random.default_rng(SEED)
    SIG.mkdir(parents=True, exist_ok=True)
    out = {}
    J.set_centre(FC)
    pj = rng.integers(0, 2, J.N_PAYLOAD)
    xj = J.frame(pj, seed=SEED)
    w2 = W2(f_lo=BAND[0], f_hi=BAND[1], rake_l=rk["W2"]["L"])
    pw = rng.integers(0, 2, w2.n_bits).astype(np.uint8)
    xw = np.asarray(w2.encode(pw), dtype=float)
    for name, x, bits in (("janus_like", xj, pj), ("w2_bok", xw, pw)):
        x = x / np.max(np.abs(x)) * 0.5                       # level is irrelevant: Watermark normalises
        savemat(SIG / f"{name}.mat", dict(x=x.reshape(-1, 1), fs_x=float(FS), nBits=float(len(bits))))
        X = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / FS)
        c = np.cumsum(X) / X.sum()
        out[name] = dict(bits="".join(map(str, np.asarray(bits).tolist())), n_bits=int(len(bits)),
                         duration_s=len(x) / FS, effective_bit_rate=len(bits) / (len(x) / FS),
                         band_99pct_hz=[float(f[np.searchsorted(c, 0.005)]), float(f[np.searchsorted(c, 0.995)])])
        print(name, {k: v for k, v in out[name].items() if k != "bits"})
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "d5_payloads.json").write_text(json.dumps(dict(fc_hz=FC, band_hz=BAND, fs=FS, seed=SEED,
                                                                    signals=out), indent=1))


if __name__ == "__main__":
    main()
