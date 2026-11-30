"""D5: check find_start_fast against the original find_start on real Watermark packets (root env):

    uv run python experiment-4/d5_sync_check.py

For 8 packets of each channel at Eb/N0 = 6, 10, 14 dB (noise as in sfetch.m), both searches run on the same
record; reported: start agreement, decode-outcome agreement, run times. Output: data/d5_sync_check.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d5_decode as D  # noqa: E402
import janus_like as J  # noqa: E402


def main():
    J.set_centre(12480.0)
    bits = np.frombuffer(D.payloads()["signals"]["janus_like"]["bits"].encode(), dtype=np.uint8) - ord("0")
    rows = []
    for ch in ("NOF1", "NCS1"):
        for k in np.linspace(1, 1500, 8).astype(int):
            data, fs = sf.read(str(D.EXPORT / ch / "janus_like" / f"pkt_{k:04d}.wav"), dtype="float64")
            for e in (6.0, 10.0, 14.0):
                y, i0 = D.sfetch_noise(data, fs, 56, e, np.random.default_rng([k, int(e)]))
                t = time.time(); s_old = J.find_start(y); t_old = time.time() - t
                t = time.time(); s_new = J.find_start_fast(y); t_new = time.time() - t
                out = []
                for s in (s_old, s_new):
                    en = J.chip_energies(y, s + 32 * J.SPC, 144, hop_offset=32)
                    p, ok = J.decode_chips(en[None])
                    out.append(bool(ok[0]) and bool(np.array_equal(p[0], bits)))
                rows.append(dict(channel=ch, packet=int(k), ebn0_db=e, true_start=int(i0), start_old=int(s_old),
                                 start_new=int(s_new), exact_old=out[0], exact_new=out[1], t_old=t_old, t_new=t_new))
                print(ch, k, e, s_old - i0, s_new - i0, out, f"{t_old:.1f}s vs {t_new:.2f}s", flush=True)
    summ = dict(cases=len(rows), same_start=sum(r["start_old"] == r["start_new"] for r in rows),
                same_outcome=sum(r["exact_old"] == r["exact_new"] for r in rows),
                exact_old=sum(r["exact_old"] for r in rows), exact_new=sum(r["exact_new"] for r in rows),
                median_time_old_s=float(np.median([r["t_old"] for r in rows])),
                median_time_new_s=float(np.median([r["t_new"] for r in rows])))
    (HERE / "data" / "d5_sync_check.json").write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    print(summ)


if __name__ == "__main__":
    main()
