"""D4 step 1: channels to a second hydrophone (Willie) for the detectability test (Bellhop, Python 3.12).

    uv run python d4_willie.py          # from experiment-4/

Same environments, seabeds and ranges as the D2 JANUS-band scenarios; Bob is at mid-depth (D2),
Willie at 80 % of the water depth (design choice: a second, deeper position at the same range).
Thorp absorption per path and frequency as in D2. Output: data/d4_willie.npz (keys '<id>|H', '<id>|f').
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

import bh
import d2_scenarios as D

HERE = pathlib.Path(__file__).resolve().parent
WILLIE_DEPTH_FRACTION = 0.8


def main():
    sc = json.loads((HERE / "data" / "d2_scenarios.json").read_text())
    prof = D.woa_profile()
    z, c = D.sound_speed(prof)
    cmean = sc["profile"]["mean_sound_speed_ms"]
    ssp = {"iso": cmean, "summer": np.column_stack([z, c])}
    out, rows = {}, []
    f1, f2 = D.BANDS["janus"]
    fc = (f1 + f2) / 2
    for s in sc["scenarios"]:
        if s["band"] != "janus":
            continue
        env = D.bellhop_env(s["depth_m"], ssp[s["ssp"]], s["bottom"], s["range_km"], fc)
        env["receiver_depth"] = WILLIE_DEPTH_FRACTION * s["depth_m"]
        arr = bh.aubellhop.compute_arrivals(env, fname_base="work/d4w", overwrite=True, debug=True)
        D.check_env_file(HERE / "work" / "d4w.env", s["bottom"])
        tau = np.real(arr["time_of_arrival"].to_numpy()).astype(float)
        amp = arr["arrival_amplitude"].to_numpy().astype(complex)
        L = tau * cmean
        span = float(tau.max() - tau.min())
        nf = int(2 ** np.ceil(np.log2(max(D.NF, 1.25 * (span + 0.02) * (f2 - f1)))))
        f = np.linspace(f1, f2, nf)
        absorb = 10 ** (-D.thorp_db_per_km(f[None, :] / 1000) * (L[:, None] / 1000) / 20)
        H = np.sum(amp[:, None] * absorb * np.exp(-2j * np.pi * f[None, :] * (tau[:, None] - tau.min())), axis=0)
        out[f"{s['id']}|H"], out[f"{s['id']}|f"] = H, f
        tl = float(-10 * np.log10(np.mean(np.abs(H) ** 2)))
        rows.append(dict(id=s["id"], willie_depth_m=WILLIE_DEPTH_FRACTION * s["depth_m"], n_arrivals=len(tau), tl_db=tl))
        print(f"{s['id']:30s} Willie at {WILLIE_DEPTH_FRACTION * s['depth_m']:5.1f} m: {len(tau):4d} arrivals, TL {tl:6.1f} dB")
    np.savez_compressed(HERE / "data" / "d4_willie.npz", **out)
    (HERE / "data" / "d4_willie.json").write_text(json.dumps(dict(willie_depth_fraction=WILLIE_DEPTH_FRACTION,
                                                                  channels=rows), indent=1))


if __name__ == "__main__":
    main()
