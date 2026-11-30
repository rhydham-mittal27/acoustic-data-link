"""Why do ~25% of BUT tuning trials miss for every variant, independent of SNR?

    uv run python experiment-2b/sync/miss_analysis.py

For one variant (V1 by default) at 5 dB, record for every tuning trial: the nearest
detection event relative to the ground-truth start (strongest IR tap), the IR's first
arrival (first sample within 20 dB of the peak), and the gap between the two.
Writes data/sync/miss_analysis.json.
"""
from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402

SR = ev.SR


def main(vid: str = "V1", snr: float = 5.0) -> None:
    vv = {v["id"]: v for v in json.loads((ev.OUT / "variants.json").read_text())["variants"]}[vid]
    pre = ev.PREAMBLES[vv["preamble"]]()
    tpl = pre.astype(np.float64)
    x, t0, ntgt = ev.trial_audio(pre)
    split = json.loads((ev.EXP / "data" / "split.json").read_text())
    idx = ev.bank.index()["channels"]
    rows = []
    for kind in ("sim", "mit", "but"):
        ents = [e for e in idx if e["kind"] == kind and e.get("set") == "tuning"]
        for i, e in enumerate(ents):
            h = ev.bank.load_ir(e["id"])
            y = fftconvolve(x, h)
            d_peak = int(np.argmax(np.abs(h)))
            a = np.abs(h)
            d_first = int(np.argmax(a >= a.max() * 10 ** (-20 / 20)))
            sig = y[t0 + d_peak: t0 + d_peak + ntgt]
            noise = np.random.default_rng(1000 + i).standard_normal(len(y))
            noise *= sqrt(np.mean(sig ** 2) / (np.mean(noise ** 2) * 10 ** (snr / 10)))
            evs = ev.events(ev.stat(y + noise, tpl, vv["statistic"]), vv["threshold"])
            true = t0 + d_peak
            near = min(evs, key=lambda q: abs(q[0] - true)) if evs else None
            rows.append(dict(id=e["id"], kind=kind, distance_m=e["distance_m"],
                             hit=bool(near and abs(near[0] - true) <= ev.HIT_TOL),
                             nearest_event_ms=None if near is None else (near[0] - true) / SR * 1000,
                             nearest_to_first_arrival_ms=None if near is None else (near[0] - (t0 + d_first)) / SR * 1000,
                             peak_minus_first_arrival_ms=(d_peak - d_first) / SR * 1000))
    out = dict(variant=vid, snr_db=snr, rows=rows, summary={})
    for kind in ("sim", "mit", "but"):
        r = [q for q in rows if q["kind"] == kind]
        miss = [q for q in r if not q["hit"]]
        no_event = sum(q["nearest_event_ms"] is None for q in miss)
        early_peak = [q for q in miss if q["peak_minus_first_arrival_ms"] > ev.HIT_TOL / SR * 1000]
        at_first = [q for q in miss if q["nearest_to_first_arrival_ms"] is not None
                    and abs(q["nearest_to_first_arrival_ms"]) <= ev.HIT_TOL / SR * 1000]
        out["summary"][kind] = dict(n=len(r), misses=len(miss), misses_without_any_event=no_event,
                                    misses_where_strongest_tap_is_after_first_arrival=len(early_peak),
                                    misses_with_event_at_first_arrival=len(at_first),
                                    hits_if_scored_at_first_arrival=sum(
                                        q["nearest_to_first_arrival_ms"] is not None and
                                        abs(q["nearest_to_first_arrival_ms"]) <= ev.HIT_TOL / SR * 1000 for q in r),
                                    hits_if_tolerance_20ms=sum(q["nearest_event_ms"] is not None and
                                                               abs(q["nearest_event_ms"]) <= 20 for q in r))
    (ev.OUT / f"miss_analysis_{vid}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
