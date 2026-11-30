"""B3 ablation on the TUNING rooms, then the pre-declared choice of one configuration.

    uv run python experiment-2b/fec/ablate.py

Trials per configuration (deterministic subset of the tuning set): every simulated and MIT
tuning IR, and every 3rd BUT tuning IR (sorted by id). Each trial: previous frame, 0.6 s
pause, target frame, white noise at 5 dB broadband SNR (relative to the received target
frame), V7 sync, decoding. Plus a legacy-room run: 32 frames (4 messages x 8) through the
exact Experiment 2 channel().

Selection rule (fixed before any ablation result existed):
  maximise the 95% Wilson LOWER bound of the exact-frame rate on MEASURED tuning IRs
  (MIT + BUT subset) at 1-5 m; break ties (within 0.005) by goodput on the same IRs.
  The diagnostic "pre250" configuration is not eligible.

Writes data/fec/ablation.json and data/fec/choice.json.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
OUT = EXP / "data" / "fec"
WORKERS = 8


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def configs():
    from fec.modem import Config
    out = [Config(mode="char"), Config(mode="char", gap_ms=45), Config(mode="char", hdr_rs=True),
           Config(pre_ms=250)]                                     # last one: diagnostic only
    for rs, inner, banks, gap, hdr in itertools.product([False, True], ["none", "CC", "CC+IL"], [1, 3, 6],
                                                        [15, 45], [False, True]):
        out.append(Config(rs=rs, conv=inner != "none", interleave=inner == "CC+IL", banks=banks,
                          gap_ms=gap, hdr_rs=hdr))
    return out


def trial_set(which: str = "tuning", but_every: int = 3):
    from channels import bank
    split = json.loads((EXP / "data" / "split.json").read_text())
    idx = [e for e in bank.index()["channels"] if e["kind"] in split["sets"] and e.get("set") == which]
    sim = sorted((e for e in idx if e["kind"] == "sim"), key=lambda e: e["id"])
    mit = sorted((e for e in idx if e["kind"] == "mit"), key=lambda e: e["id"])
    but = sorted((e for e in idx if e["kind"] == "but"), key=lambda e: e["id"])[::but_every]
    return sim + mit + but


def legacy_run(cfg) -> dict:
    from fec import link
    from fec import modem as m
    sys.path.insert(0, str(EXP / "sync"))
    import sifi_ref as ref
    parts, starts, t = [np.zeros(m.SR)], [], m.SR
    msgs = link.MESSAGES * 8
    for msg in msgs:
        f = link.frame(msg, cfg)
        starts.append(t)
        parts += [f, np.zeros(int(0.6 * m.SR))]
        t += len(f) + int(0.6 * m.SR)
    y = ref.channel(np.concatenate(parts + [np.zeros(m.SR)]), True, 0.02, seed=0)
    frames = link.receive(y, cfg)
    exact = sum(any(f["ok"] and f["text"] == msg and abs(f["pos"] - s) <= 0.05 * m.SR for f in frames)
                for msg, s in zip(msgs, starts))
    fa = sum(f["ok"] and f["text"] not in link.MESSAGES for f in frames)
    return dict(exact=exact, n=len(msgs), ci95=wilson(exact, len(msgs)), false_accepts=fa)


def run_config(cfg, entries) -> dict:
    from channels import bank
    from fec import link
    t0 = time.time()
    rows = []
    for i, e in enumerate(entries):
        r = link.trial(cfg, bank.load_ir(e["id"]), i, seed=10_000 + i)
        rows.append(dict(id=e["id"], kind=e["kind"], distance_m=e["distance_m"], exact=r["exact"],
                         reason=r["reason"], false_accept=r["false_accept"],
                         airtime_s=r["airtime_s"], info_bits=r["info_bits"]))
    return dict(config=cfg.dict(), rows=rows, legacy=legacy_run(cfg), seconds=round(time.time() - t0, 1))


def summarise(rows, sel):
    r = [q for q in rows if sel(q)]
    k, n = sum(q["exact"] for q in r), len(r)
    air = sum(q["airtime_s"] for q in r)
    info = sum(q["info_bits"] for q in r if q["exact"])
    rate = (sum(q["info_bits"] for q in r) / air) if air else float("nan")   # bits/s if all exact
    ci = wilson(k, n)
    return dict(exact=k, n=n, p=k / n if n else float("nan"), ci95=ci,
                goodput_bps=info / air if air else float("nan"),
                goodput_ci95=[ci[0] * rate, ci[1] * rate],
                false_accepts=sum(q["false_accept"] for q in r))


GROUPS = {
    "measured_1to5m": lambda q: q["kind"] in ("mit", "but") and 1.0 <= q["distance_m"] <= 5.0,
    "sim_1to5m": lambda q: q["kind"] == "sim" and 1.0 <= q["distance_m"] <= 5.0,
    "mit": lambda q: q["kind"] == "mit",
    "but_all": lambda q: q["kind"] == "but",
    "all": lambda q: True,
}


def choose(results):
    elig = [r for r in results if r["config"]["pre_ms"] == 40]
    best = max(elig, key=lambda r: r["summary"]["measured_1to5m"]["ci95"][0])
    lb = best["summary"]["measured_1to5m"]["ci95"][0]
    tied = [r for r in elig if r["summary"]["measured_1to5m"]["ci95"][0] >= lb - 0.005]
    win = max(tied, key=lambda r: r["summary"]["measured_1to5m"]["goodput_bps"])
    return win, [r["config"]["name"] for r in tied]


def main() -> None:
    entries = trial_set()
    cfgs = configs()
    print(f"{len(cfgs)} configs x {len(entries)} trials", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(run_config, c, entries) for c in cfgs]
        for f in futs:
            r = f.result()
            r["summary"] = {g: summarise(r["rows"], sel) for g, sel in GROUPS.items()}
            results.append(r)
            s = r["summary"]["measured_1to5m"]
            print(f"{r['config']['name']:34s} meas1-5m {s['exact']}/{s['n']} lb {s['ci95'][0]:.3f} "
                  f"gp {s['goodput_bps']:.1f} b/s  legacy {r['legacy']['exact']}/32  {r['seconds']}s", flush=True)
    meta = dict(snr_db=5.0, but_every=3, n_trials=len(entries),
                trial_ids=[e["id"] for e in entries],
                split_sha256=json.loads((EXP / "data" / "bank_index.json").read_text()).get("split_sha256"))
    (OUT / "ablation.json").write_text(json.dumps(dict(meta=meta, results=results), indent=1))
    win, tied = choose(results)
    (OUT / "choice.json").write_text(json.dumps(dict(
        rule="max Wilson lower bound of exact frames, measured tuning IRs 1-5 m; ties within 0.005 by goodput",
        chosen=win["config"], summary=win["summary"], tied_with=tied), indent=1))
    print("CHOSEN:", win["config"]["name"], "tied:", tied)


if __name__ == "__main__":
    main()
