"""D5 step 3: decode every Watermark packet at a grid of Eb/N0 (run from the repository root, Python 3.14):

    uv run python experiment-4/d5_decode.py

Input: noise-free packets exported by d5_watermark.m with Watermark's own sfetch (Doppler re-instated),
watermark/export/<channel>/<signal>/pkt_NNNN.wav, and run_<signal>.json (Watermark's packet count and
effective bit rate).
Noise, exactly as sfetch.m does it when an SNR is given:
  Eb = sum(data^2) / nBits;  the packet is placed at a random offset of 4-6 s in a record 10 s longer
  than the packet;  white Gaussian noise with N0 = 2 sigma^2 scaled so that Eb/N0 equals the requested SNR.
The only difference: the random numbers come from numpy (seeded per packet and SNR), not MATLAB's rng.
Receivers are blind: no knowledge of the start time; no Doppler estimation in either receiver.
Packet error = one or more payload bits wrong, or no packet decoded (CRC fail / no sync) -- Watermark
manual, Sec. 7. All packets of each channel are used (manual: average over the full play time).
Outputs: experiment-4/data/d5_results.json, figures/d5_per.pdf, tables/d5_*.tex. Checkpoints: work/d5cache.
"""
from __future__ import annotations

import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT / "experiment-3", ROOT):
    sys.path.insert(0, str(p))
EXPORT = HERE / "watermark" / "export"
CACHE = HERE / "work" / "d5cache"
EBN0_GRID = [6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0]
SIGNALS = ["janus_like", "w2_bok"]
CHANNELS = ["NOF1", "NCS1"]
WORKERS = int(__import__("os").environ.get("D5_WORKERS", "8"))
CHUNK = 60


def payloads():
    return json.loads((HERE / "data" / "d5_payloads.json").read_text())


def make(signal):
    pl = payloads()
    if signal == "janus_like":
        import janus_like as J
        J.set_centre(pl["fc_hz"])
        return J
    from modems import W2
    rk = json.loads((ROOT / "experiment-3" / "data" / "rake_choice.json").read_text())["choice"]
    return W2(f_lo=pl["band_hz"][0], f_hi=pl["band_hz"][1], rake_l=rk["W2"]["L"])


def sfetch_noise(data, fs, n_bits, ebn0_db, rng):
    """sfetch.m with an SNR argument, reproduced: zero-padded record, random 4-6 s offset, AWGN at Eb/N0."""
    eb = np.sum(data ** 2) / n_bits
    i_start = int(round((4 + 2 * rng.random()) * fs))
    y = np.zeros(len(data) + int(round(10 * fs)))
    y[i_start:i_start + len(data)] = data
    scale_db = 10 * np.log10(eb / 2) - ebn0_db                    # N0 = 2 for unit-variance randn
    return y + rng.standard_normal(len(y)) * 10 ** (scale_db / 20), i_start


def decode(signal, m, y, bits):
    if signal == "janus_like":
        p, ok, _ = m.decode(y, fast=True)            # find_start_fast: same statistic, checked in d5_sync_check
        if not ok:
            return False, True, len(bits)
        e = int(np.sum(np.asarray(p) != bits))
        return e == 0, False, e
    d = m.decode(y)
    if d is None:
        return False, True, len(bits)
    e = int(np.sum(np.asarray(d) != bits))
    return e == 0, False, e


def task(signal, channel, ebn0, k0, k1):
    import soundfile as sf
    m = make(signal)
    info = payloads()["signals"][signal]
    bits = np.frombuffer(info["bits"].encode(), dtype=np.uint8) - ord("0")
    rows = []
    for k in range(k0, k1):
        data, fs = sf.read(str(EXPORT / channel / signal / f"pkt_{k:04d}.wav"), dtype="float64")
        rng = np.random.default_rng(zlib.crc32(f"{signal}|{channel}|{ebn0}|{k}".encode()))
        y, _ = sfetch_noise(data, fs, info["n_bits"], ebn0, rng)
        exact, erased, be = decode(signal, m, y, bits)
        rows.append([k, int(exact), int(erased), be])
    return rows


def wilson(k, n):
    from sifi_eval.harness import wilson as w
    return w(k, n)


def main():
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else SIGNALS
    runs = {s: json.loads((EXPORT / f"run_{s}_NOF1_NCS1.json").read_text()) for s in only}
    tasks = []
    for s in only:
        for c in CHANNELS:
            n = int(runs[s]["channels"][c]["nPackets"])
            for e in EBN0_GRID:
                for k0 in range(1, n + 1, CHUNK):
                    tasks.append((f"{s}_{c}_{e:g}_{k0}", (s, c, e, k0, min(n + 1, k0 + CHUNK))))
    CACHE.mkdir(parents=True, exist_ok=True)
    res, todo = {}, []
    for key, args in tasks:
        p = CACHE / f"{key}.json"
        if p.exists():
            res[key] = (args, json.loads(p.read_text()))
        else:
            todo.append((key, args))
    print(f"{len(tasks) - len(todo)}/{len(tasks)} chunks cached; decoding {len(todo)} on {WORKERS} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(task, *args): (key, args) for key, args in todo}
        for i, f in enumerate(as_completed(futs), 1):
            key, args = futs[f]
            rows = f.result()
            (CACHE / f"{key}.json").write_text(json.dumps(rows))
            res[key] = (args, rows)
            if i % 5 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} chunks, {el / 60:.1f} min, ETA {el / i * (len(todo) - i) / 60:.1f} min", flush=True)
    if set(only) != set(SIGNALS):
        print("partial run (--only): decoded chunks cached; run without --only for the analysis")
        return
    out = dict(watermark_version="1.0", ebn0_grid_db=EBN0_GRID, runs=runs, per={})
    for s in SIGNALS:
        for c in CHANNELS:
            for e in EBN0_GRID:
                rows = [r for (args, rr) in res.values() if args[:3] == (s, c, e) for r in rr]
                n = len(rows)
                nb = runs[s]["channels"][c]["nBits"]
                k_err = sum(1 - r[1] for r in rows)
                be = sum(r[3] for r in rows)
                out["per"].setdefault(s, {}).setdefault(c, {})[f"{e:g}"] = dict(
                    packets=n, packet_errors=k_err, per=k_err / n, per_ci95=wilson(k_err, n),
                    not_decoded=sum(r[2] for r in rows), ber=be / (n * nb), ber_ci95=wilson(be, n * nb),
                    goodput_bps=(n - k_err) / n * runs[s]["channels"][c]["effectiveBitRate"])
    from sifi_eval import meta
    out["provenance"] = dict(git=meta.git_state(), versions=meta.versions())
    (HERE / "data" / "d5_results.json").write_text(json.dumps(out, indent=1))
    import d5_figures
    d5_figures.make(out)
    for s in SIGNALS:
        for c in CHANNELS:
            print(s, c, " ".join(f"{e}:{100 * v['per']:.1f}%" for e, v in out["per"][s][c].items()))


if __name__ == "__main__":
    main()
