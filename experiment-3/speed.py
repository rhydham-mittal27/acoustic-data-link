"""C2 rule: real-time capability on this laptop. Median decode time / audio duration.

    uv run python experiment-3/speed.py   -> data/speed.json

Real-time factor < 1 means the receiver decodes faster than the audio plays. Measured with
nothing else running, single process, coded 66-bit frames with 0.3 s / 0.5 s silence around.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rooms  # noqa: E402

REPS = 20


def main():
    out = dict(machine="HP Laptop 15s-eq2xxx, AMD Ryzen 5 5500U (author's laptop)",
               processor=platform.processor(), reps=REPS, modems={})
    rk = json.loads((rooms.DATA / "rake_choice.json").read_text())["choice"] if (rooms.DATA / "rake_choice.json").exists() else {}
    for n in ("W1", "W2", "W3", "MFSK"):
        m = rooms.make(n, rk.get(n, {}).get("L"))
        enc, dec, dur = [], [], []
        for i in range(REPS):
            b = np.random.default_rng(i).integers(0, 2, m.n_bits).astype(np.uint8)
            t0 = time.perf_counter()
            x = m.encode(b)
            t1 = time.perf_counter()
            y = np.concatenate([np.zeros(int(0.3 * m.fs)), x, np.zeros(int(0.5 * m.fs))])
            y = y + 1e-4 * np.random.default_rng(100 + i).standard_normal(len(y))
            t2 = time.perf_counter()
            d = m.decode(y)
            t3 = time.perf_counter()
            assert d is not None and np.array_equal(d, b), n
            enc.append(t1 - t0)
            dec.append(t3 - t2)
            dur.append(len(y) / m.fs)
        out["modems"][n] = dict(name=m.name, audio_s=float(np.median(dur)), decode_s_median=float(np.median(dec)),
                                encode_s_median=float(np.median(enc)),
                                realtime_factor=float(np.median(np.array(dec) / np.array(dur))))
        print(n, out["modems"][n])
    (rooms.DATA / "speed.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
