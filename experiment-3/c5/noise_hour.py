"""C5 step 4: detector false alarms on one hour of noise recorded in the author's room.

    uv run python experiment-3/c5/noise_hour.py                 # data/c5/raw/noise_hour.wav

Runs the seven C3 detectors (energy wide/band, flatness, kurtosis, cyclostationary chip/carrier,
CNN) with the thresholds frozen in C3 (data/c3/thresholds.json, P_FA target 0.01 on tuning
noise) on consecutive 12 s windows (C3's window length T_W). Reports the realised false-alarm
rate per waveform and detector with Wilson 95% intervals: does a room never seen before raise
more false alarms than C3's test rooms did?
Output: data/c5/noise_hour.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from common import DATA, EXP3, RAW, provenance, read_wav, sha256, to_fs

sys.path.insert(0, str(EXP3 / "detect"))


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW / "noise_hour.wav"
    if not path.exists():
        print(f"no noise recording at {path}")
        return
    import cnn
    import features as F
    import run_c3
    import windows as W
    from sifi_eval.harness import wilson
    thr = json.loads((EXP3 / "data" / "c3" / "thresholds.json").read_text())["thresholds"]
    bands = run_c3.bands()
    models = run_c3._models()
    x, fs = read_wav(path)
    x16 = W.to16k(to_fs(x, fs))
    n = int(W.TW_S * W.FS_W)
    nwin = len(x16) // n
    hits = {m: {d: 0 for d in thr[m]} for m in run_c3.MODEMS}
    for i in range(nwin):
        seg = x16[i * n:(i + 1) * n]
        for m in run_c3.MODEMS:
            f, spec = F.handcrafted(seg, bands[m])
            f = f | {"cnn": float(cnn.score(models[m], spec[None])[0])}
            for d, t in thr[m].items():
                hits[m][d] += int(f[d] > t)          # NaN threshold (kurtosis) never fires, as in C3
    res = {m: {d: dict(k=k, n=nwin, pfa=k / nwin, ci95=wilson(k, nwin)) for d, k in hm.items()}
           for m, hm in hits.items()}
    out = dict(recording=path.name, recording_sha256=sha256(path), fs_recording=fs, minutes=len(x) / fs / 60,
               window_s=W.TW_S, windows=nwin, target_pfa=0.01, realised=res, provenance=provenance())
    (DATA / "noise_hour.json").write_text(json.dumps(out, indent=1))
    print(f"{nwin} windows of {W.TW_S:.0f} s ({out['minutes']:.1f} min)")
    for m, r in res.items():
        print(f"  {m}: " + ", ".join(f"{d} {100 * v['pfa']:.1f}%" for d, v in r.items()))


if __name__ == "__main__":
    main()
