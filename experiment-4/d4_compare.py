"""D4: C2 waveforms in the JANUS band against the JANUS-like baseline on the D2 channels (simulation only).

    uv run python experiment-4/d4_compare.py          # from the repository root (Python 3.14 env:
                                                      # needs experiment-3/modems and scikit-commpy)

Inputs: experiment-4/data/d2_channels.npz (JANUS-band channels: frequency response H(f), Thorp included),
d2_scenarios.json, d4_willie.npz (second hydrophone, d4_willie.py), uwphys.py (noise model of D2).
Modems, all in the JANUS band 9.44-13.6 kHz:
  JANUS-like (D3): FH-BFSK, 56-bit payload, 1.1 s frame.
  W1, W3 (C2): DSSS, N = 63, chip rate 2000/s, fc 11.52 kHz, RRC beta = 1 -> 9.52-13.52 kHz (4.00 kHz;
         the chip rate must divide 48 kHz), RAKE L = 1 (W1) and 8 (W3) as chosen in C2; 66-bit payload.
  W2 (C2): chirp BOK over 9.44-13.6 kHz, Ts = 25 ms, RAKE L = 2; 66-bit payload.
Equal transmit energy per payload bit: every frame is scaled so that its energy at 1 m divided by its
payload bits equals EB_TX (dB re 1 uPa^2 s). Equal bandwidth: the JANUS band for all (W1/W3 3.8 % narrower).
Noise: D2's Wenz-type model (s = 0.5, w = 0 m/s), coloured, at its absolute level.
Runs
  range: every channel at two fixed transmit levels (design choices), FRAMES frames per modem;
  snr:   channels at 1 km and 5 km, noise rescaled to set the received Eb/N0 (Eb = received energy per
         payload bit, N0 = noise psd at 11.52 kHz);
  willie: energy detectors of C3 (energy_wide = mean power; energy_band = in-band / out-of-band psd) on
         12 s windows at the second hydrophone, threshold = 0.99 quantile of N_H0 noise-only windows.
Frames whose sync or CRC fails count all their payload bits as errors (as in C4). Static channels.
Outputs: experiment-4/data/d4_results.json, figures/d4_*.pdf, tables/d4_*.tex. Checkpoints in work/d4cache.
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
FS = 48000
LEVELS = [95.0, 105.0]                  # EB_TX, dB re 1 uPa^2 s per payload bit at 1 m (design choices)
SNR_GRID = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0]
SNR_RANGES = [1.0, 5.0]
FRAMES = 20
TW_S, N_H0, N_H1 = 12.0, 2000, 20
LEAD_S, TAIL_S = 0.3, 0.6
NOISE_S, NOISE_W = 0.5, 0.0
MODEMS = ["JANUS-like", "W1", "W2", "W3"]
WORKERS = 8
CACHE = HERE / "work" / "d4cache"


# ---------------------------------------------------------------- modems
def make(name):
    if name == "JANUS-like":
        import janus_like as J
        return J
    from modems import W1, W2, W3
    rk = json.loads((ROOT / "experiment-3" / "data" / "rake_choice.json").read_text())["choice"]
    if name == "W2":
        return W2(f_lo=9440.0, f_hi=13600.0, rake_l=rk["W2"]["L"])
    return {"W1": W1, "W3": W3}[name](chip_rate=2000, fc=11520.0, beta=1.0, rake_l=rk[name]["L"])


def n_bits(name):
    return 56 if name == "JANUS-like" else 66


def tx_frame(name, m, rng):
    b = rng.integers(0, 2, n_bits(name)).astype(np.uint8)
    if name == "JANUS-like":
        x = m.frame(b.astype(int), seed=int(rng.integers(1 << 31)))
    else:
        x = np.asarray(m.encode(b), dtype=float)
    return b, x


def decode(name, m, r, b):
    """-> (exact, erased, bit_errors counting erased frames as all wrong)"""
    if name == "JANUS-like":
        p, ok, _ = m.decode(r)
        if not ok:
            return False, True, len(b)
        e = int(np.sum(np.asarray(p) != b))
        return e == 0, False, e
    d = m.decode(r)
    if d is None:
        return False, True, len(b)
    e = int(np.sum(np.asarray(d) != b))
    return e == 0, False, e


# ---------------------------------------------------------------- channel and noise
def apply_channel(x, H, fH, n):
    X = np.fft.rfft(x, n)
    f = np.fft.rfftfreq(n, 1 / FS)
    m = (f >= fH[0]) & (f <= fH[-1])
    Hi = np.zeros(len(f), dtype=complex)
    Hi[m] = np.interp(f[m], fH, H.real) + 1j * np.interp(f[m], fH, H.imag)
    return np.fft.irfft(X * Hi, n)


def noise(n, rng, scale=1.0):
    """Coloured noise with the D2 psd (uPa^2/Hz, one-sided): white of one-sided psd 1, shaped by sqrt(N(f))."""
    import uwphys
    w = rng.standard_normal(n) * np.sqrt(FS / 2)
    f = np.fft.rfftfreq(n, 1 / FS)
    nf = 10 ** (uwphys.noise_psd_db(np.maximum(f, 100.0) / 1000, NOISE_S, NOISE_W)[0] / 10)
    return scale * np.fft.irfft(np.fft.rfft(w) * np.sqrt(nf), n)


def n0_at_fc():
    import uwphys
    return 10 ** (uwphys.noise_psd_db(11.52, NOISE_S, NOISE_W)[0] / 10)


def received(name, m, ch, eb_tx_db, rng):
    """One frame through one channel at the given transmit Eb: (bits, signal-only record, Eb_rx)."""
    b, x = tx_frame(name, m, rng)
    e = np.sum(x ** 2) / FS
    x = x * np.sqrt(10 ** (eb_tx_db / 10) * len(b) / e)
    span = ch["span_s"]
    n = int((LEAD_S + len(x) / FS + span + TAIL_S) * FS)
    rec = np.zeros(n)
    rec[int(LEAD_S * FS): int(LEAD_S * FS) + len(x)] = x
    y = apply_channel(rec, ch["H"], ch["f"], n)
    eb_rx = np.sum(y ** 2) / FS / len(b)
    return b, y, eb_rx


# ---------------------------------------------------------------- tasks
_CH = {}


def channels():
    if not _CH:
        d = np.load(HERE / "data" / "d2_channels.npz")
        w = np.load(HERE / "data" / "d4_willie.npz")
        sc = json.loads((HERE / "data" / "d2_scenarios.json").read_text())
        for s in sc["scenarios"]:
            if s["band"] != "janus":
                continue
            i = s["id"]
            _CH[i] = dict(H=d[f"{i}|H"], f=d[f"{i}|f"], span_s=float(np.ptp(d[f"{i}|tau"])), meta=s,
                          wH=w[f"{i}|H"], wf=w[f"{i}|f"])
    return _CH


def task_link(kind, name, cid, x, seed):
    """kind 'range': x = transmit Eb (dB); kind 'snr': x = target received Eb/N0 (dB)."""
    ch = channels()[cid]
    m = make(name)
    rng = np.random.default_rng(seed)
    rows = []
    n0 = n0_at_fc()
    for _ in range(FRAMES):
        if kind == "range":
            b, y, eb_rx = received(name, m, ch, x, rng)
            scale = 1.0
        else:
            b, y, eb_rx = received(name, m, ch, 100.0, rng)
            scale = np.sqrt(eb_rx / (n0 * 10 ** (x / 10)))       # noise rescaled to hit the target Eb/N0
        r = y + noise(len(y), rng, scale)
        exact, erased, be = decode(name, m, r, b)
        rows.append(dict(exact=bool(exact), erased=bool(erased), bit_errors=int(be),
                         ebn0_rx_db=float(10 * np.log10(eb_rx / (n0 * scale ** 2)))))
    return dict(kind=kind, modem=name, channel=cid, x=x, n_bits=n_bits(name), rows=rows)


def features(r):
    from scipy.signal import welch
    f, P = welch(r, FS, nperseg=2048)
    inb = (f >= 9440) & (f <= 13600)
    outb = (f >= 100) & (f <= 23900) & ((f < 9000) | (f > 14000))
    return dict(energy_wide=float(np.mean(r ** 2)), energy_band=float(P[inb].mean() / P[outb].mean()))


def task_h0(seed, n):
    rng = np.random.default_rng(seed)
    return [features(noise(int(TW_S * FS), rng)) for _ in range(n)]


def task_willie(name, cid, level, seed):
    ch = channels()[cid]
    m = make(name)
    rng = np.random.default_rng(seed)
    wch = dict(H=ch["wH"], f=ch["wf"], span_s=ch["span_s"])
    out = []
    nw = int(TW_S * FS)
    for _ in range(N_H1):
        b, y, eb = received(name, m, wch, level, rng)
        win = np.zeros(nw)
        off = int(rng.integers(0, max(1, nw - len(y))))
        k = min(len(y), nw - off)
        win[off:off + k] = y[:k]
        out.append(features(win + noise(nw, rng)) | dict(ebn0_rx_db=float(10 * np.log10(eb / n0_at_fc()))))
    return dict(kind="willie", modem=name, channel=cid, x=level, windows=out)


# ---------------------------------------------------------------- run
def run_tasks(tasks):
    CACHE.mkdir(parents=True, exist_ok=True)
    res, todo = {}, []
    for key, fn, args in tasks:
        p = CACHE / f"{key}.json"
        if p.exists():
            res[key] = json.loads(p.read_text())
        else:
            todo.append((key, fn, args))
    print(f"{len(tasks) - len(todo)}/{len(tasks)} tasks cached; running {len(todo)} on {WORKERS} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fn, *args): key for key, fn, args in todo}
        for i, f in enumerate(as_completed(futs), 1):
            key = futs[f]
            res[key] = f.result()
            (CACHE / f"{key}.json").write_text(json.dumps(res[key]))
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} done, {el / 60:.1f} min, ETA {el / i * (len(todo) - i) / 60:.1f} min", flush=True)
    return res


def seed_of(*parts) -> int:
    """Deterministic seed (Python's hash() of strings changes between processes)."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def wilson(k, n):
    from sifi_eval.harness import wilson as w
    return w(k, n)


def summarise(rows, nb, airtime):
    n = len(rows)
    k = sum(r["exact"] for r in rows)
    errs = sum(r["bit_errors"] for r in rows)
    return dict(n=n, exact=k, fer=1 - k / n, fer_ci95=wilson(n - k, n), ber=errs / (n * nb),
                ber_ci95=wilson(errs, n * nb), erasures=sum(r["erased"] for r in rows),
                goodput_bps=k * nb / (n * airtime), goodput_ci95_bps=[c * nb / airtime for c in wilson(k, n)],
                ebn0_rx_db_mean=float(np.mean([r["ebn0_rx_db"] for r in rows])))


def main():
    chs = channels()
    tasks = []
    for name in MODEMS:
        for cid in chs:
            for lv in LEVELS:
                tasks.append((f"range_{name}_{cid}_{lv:g}", task_link, ("range", name, cid, lv,
                                                                        seed_of(1, name, cid, lv))))
                tasks.append((f"willie_{name}_{cid}_{lv:g}", task_willie, (name, cid, lv,
                                                                          seed_of(3, name, cid, lv))))
            if chs[cid]["meta"]["range_km"] in SNR_RANGES:
                for e in SNR_GRID:
                    tasks.append((f"snr_{name}_{cid}_{e:g}", task_link, ("snr", name, cid, e,
                                                                        seed_of(2, name, cid, e))))
    for i in range(N_H0 // 100):
        tasks.append((f"h0_{i}", task_h0, (1000 + i, 100)))
    res = run_tasks(tasks)
    analyse(res, chs)


def analyse(res, chs):
    air = {}
    for name in MODEMS:
        m = make(name)
        _, x = tx_frame(name, m, np.random.default_rng(0))
        air[name] = len(x) / FS
    h0 = [w for k, v in res.items() if k.startswith("h0_") for w in v]
    thr = {d: float(np.quantile([w[d] for w in h0], 0.99)) for d in ("energy_wide", "energy_band")}
    out = dict(modems={n: dict(airtime_s=air[n], payload_bits=n_bits(n), max_goodput_bps=n_bits(n) / air[n])
                       for n in MODEMS},
               levels_eb_tx_db=LEVELS, snr_grid_db=SNR_GRID, frames=FRAMES, noise=dict(s=NOISE_S, w=NOISE_W),
               willie=dict(window_s=TW_S, n_h0=len(h0), thresholds=thr,
                           realised_pfa={d: float(np.mean([w[d] > thr[d] for w in h0])) for d in thr}),
               range={}, snr={}, detect={})
    for v in res.values():
        if not isinstance(v, dict):
            continue
        name, cid = v["modem"], v["channel"]
        meta = chs[cid]["meta"]
        env = f"D{meta['depth_m']:g}-{meta['ssp']}-{meta['bottom']}"
        if v["kind"] == "range":
            out["range"].setdefault(name, {}).setdefault(f"{v['x']:g}", {}).setdefault(env, {})[f"{meta['range_km']:g}"] = \
                summarise(v["rows"], v["n_bits"], air[name])
        elif v["kind"] == "snr":
            out["snr"].setdefault(name, {}).setdefault(f"{meta['range_km']:g}", {}).setdefault(f"{v['x']:g}", []).extend(v["rows"])
        elif v["kind"] == "willie":
            for d in thr:
                k = sum(w[d] > thr[d] for w in v["windows"])
                out["detect"].setdefault(name, {}).setdefault(f"{v['x']:g}", {}).setdefault(d, {}).setdefault(
                    f"{meta['range_km']:g}", [0, 0])
                acc = out["detect"][name][f"{v['x']:g}"][d][f"{meta['range_km']:g}"]
                acc[0] += int(k)
                acc[1] += len(v["windows"])
    for name in out["snr"]:
        for r in out["snr"][name]:
            for e in out["snr"][name][r]:
                out["snr"][name][r][e] = summarise(out["snr"][name][r][e], n_bits(name), air[name])
    for name in out["detect"]:
        for lv in out["detect"][name]:
            for d in out["detect"][name][lv]:
                for r, (k, n) in out["detect"][name][lv][d].items():
                    out["detect"][name][lv][d][r] = dict(k=k, n=n, pd=k / n, ci95=wilson(k, n))
    # pooled goodput per level over all 24 channels
    out["pooled"] = {}
    for name in MODEMS:
        for lv in out["range"].get(name, {}):
            cells = [c for env in out["range"][name][lv].values() for c in env.values()]
            k = sum(c["exact"] for c in cells)
            n = sum(c["n"] for c in cells)
            out["pooled"].setdefault(name, {})[lv] = dict(
                frames=n, exact=k, fer=1 - k / n, fer_ci95=wilson(n - k, n),
                goodput_bps=k * n_bits(name) / (n * air[name]),
                goodput_ci95_bps=[c * n_bits(name) / air[name] for c in wilson(k, n)])
    from sifi_eval import meta
    out["provenance"] = dict(git=meta.git_state(), versions=meta.versions())
    (HERE / "data" / "d4_results.json").write_text(json.dumps(out, indent=1))
    import d4_figures
    d4_figures.make(out)
    for name in MODEMS:
        print(name, {lv: f"FER {100 * v['fer']:.1f}%  goodput {v['goodput_bps']:.2f} bit/s" for lv, v in out["pooled"][name].items()})
    print("Willie thresholds", thr, "realised P_FA", out["willie"]["realised_pfa"])


if __name__ == "__main__":
    main()
