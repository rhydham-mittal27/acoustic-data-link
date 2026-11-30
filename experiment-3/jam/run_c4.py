"""C4: BER against jammer-to-signal ratio.

    uv run python experiment-3/jam/run_c4.py awgn    # part A: theory check (uncoded, no multipath)
    uv run python experiment-3/jam/run_c4.py rooms   # part B: coded frames in measured tuning rooms

Part A (single correlator, L = 1, uncoded 500-bit frames, no room, background Eb/N0 = 30 dB per
data bit so noise is negligible): W1 and W3 under the carrier tone and under band noise, W2
under band noise; JSR 0..34 dB in 2 dB steps; >= 100 errors or 200 000 bits per point.
Part B (coded 66-bit frames, all four modems, every jammer kind): 100 measured tuning IRs at
1-5 m (fixed list), JSR -10..30 dB in 4 dB steps, background white noise at Eb/N0 = 32 dB per
payload bit (C2's highest grid point). The jammer passes through the same room response as the
signal (co-located with Alice). No parameter is chosen here, so the test rooms stay reserved.
Checkpointed per task under data/c4/cache.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import log10, sqrt
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent
ROOT = EXP3.parent
for p in (HERE, EXP3, ROOT, ROOT / "experiment-2b"):
    sys.path.insert(0, str(p))
OUT = EXP3 / "data" / "c4"
WORKERS = 10
FS = 48000


def band_power(x, band):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    m = (f >= band[0]) & (f <= band[1])
    return float(2 * np.sum(np.abs(X[m]) ** 2) / len(x) ** 2)


def params(m):
    """carrier / centre, symbol period, frame duration for jammer timing."""
    name = m.name
    if name.startswith("mfsk"):
        fc = sum(m.band_hz) / 2
        sym = (m.cfg.tone_ms + m.cfg.gap_ms) / 1000
    elif name.startswith("W2"):
        fc, sym = 4000.0, m.ts
    else:
        fc, sym = m.fc, m.N / m.rc
    return fc, sym


# ------------------------------------------------------------------ part A
def awgn_point(wname, kind, jsr_db, seed=1):
    import jammers as J
    from modems import W1, W2, W3
    m = {"W1": W1, "W2": W2, "W3": W3}[wname](coded=False, n_bits=500, rake_l=1)
    fc, sym = params(m)
    bits = errs = frames = erased = 0
    s_bits = s_errs = 0                                   # synced frames only (demodulator check)
    while errs < 100 and bits < 200_000:
        rng = np.random.default_rng([seed, int(round(jsr_db * 10)), frames, ["tone", "bandnoise"].index(kind)])
        b = rng.integers(0, 2, m.n_bits).astype(np.uint8)
        tx = m.encode(b)
        x = np.concatenate([np.zeros(14400), tx, np.zeros(24000)])
        ps = band_power(tx, m.band_hz)
        jam = J.make(kind, len(x), m.band_hz, fc, sym, len(tx) / FS, rng) * sqrt(ps * 10 ** (jsr_db / 10))
        # negligible background noise: Eb/N0 = 30 dB per data bit (Eb from the whole frame power)
        eb = ps * len(tx) / FS / m.n_bits * FS            # sample-unit energy per bit (approx.)
        sigma = sqrt(eb / (2 * 10 ** 3.0))
        y = x + jam + sigma * rng.standard_normal(len(x))
        d = m.decode(y)
        if d is None:
            erased += 1
            errs += m.n_bits
        else:
            e = int(np.sum(d != b))
            errs += e
            s_errs += e
            s_bits += m.n_bits
        bits += m.n_bits
        frames += 1
        if erased >= 20 and s_bits == 0:                  # sync jammed: stop wasting frames
            break
    return dict(modem=wname, jammer=kind, jsr_db=jsr_db, bits=bits, errors=errs, erased_frames=erased,
                frames=frames, ber=errs / bits, synced_bits=s_bits, synced_errors=s_errs,
                ber_synced=(s_errs / s_bits) if s_bits else None)


# ------------------------------------------------------------------ part B
def make_modem(name):
    import rooms
    rk = json.loads((EXP3 / "data" / "rake_choice.json").read_text())["choice"]
    return rooms.make(name, None if name == "MFSK" else rk[name]["L"])


def room_task(name, kind, jsr_db, ids):
    import jammers as J
    from channels import bank
    m = make_modem(name)
    fc, sym = params(m)
    B = m.band_hz[1] - m.band_hz[0]
    rows = []
    for t, cid in enumerate(ids):
        rng = np.random.default_rng([5, ["MFSK", "W1", "W2", "W3"].index(name), J.KINDS.index(kind),
                                     int(round(jsr_db + 100)), t])
        b = rng.integers(0, 2, m.n_bits).astype(np.uint8)
        tx = np.asarray(m.encode(b), dtype=np.float64)
        T = len(tx) / m.fs
        x = np.concatenate([np.zeros(int(0.3 * FS)), tx, np.zeros(int(0.5 * FS))])
        h = bank.load_ir(cid)
        y = fftconvolve(x, h)
        d0 = int(0.3 * FS) + int(np.argmax(np.abs(h)))
        seg = y[d0:d0 + len(tx)]
        ps = band_power(seg, m.band_hz)
        jam = fftconvolve(J.make(kind, len(x), m.band_hz, fc, sym, T, rng), h)[: len(y)]
        jam *= sqrt(ps * 10 ** (jsr_db / 10) / np.mean(jam ** 2))
        # background noise: Eb/N0 = 32 dB per payload bit (C2 definition)
        snr = 32.0 - 10 * log10(B * T / m.n_bits)
        p_n = ps / 10 ** (snr / 10)
        sigma = sqrt(p_n * FS / (2 * B))
        r = y + jam + sigma * rng.standard_normal(len(y))
        dec = m.decode(r)
        err = None if dec is None else int(np.sum(np.asarray(dec) != b))
        rows.append(dict(id=cid, exact=err == 0, erased=dec is None, bit_errors=err))
    return dict(modem=name, jammer=kind, jsr_db=jsr_db, rows=rows)


def cached_map(fn, tasks, cache):
    cdir = OUT / "cache" / cache
    cdir.mkdir(parents=True, exist_ok=True)
    out = [None] * len(tasks)
    todo = []
    for i in range(len(tasks)):
        p = cdir / f"{i}.json"
        if p.exists():
            out[i] = json.loads(p.read_text())
        else:
            todo.append(i)
    print(f"[{cache}] {len(tasks) - len(todo)}/{len(tasks)} cached", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fn, *tasks[i]): i for i in todo}
        for f in as_completed(futs):
            i = futs[f]
            out[i] = f.result()
            (cdir / f"{i}.json").write_text(json.dumps(out[i]))
    return out


def provenance():
    from sifi_eval import meta
    return dict(git=meta.git_state(), versions=meta.versions())


def main(stage):
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "awgn":
        grid = [float(v) for v in range(0, 35, 2)]
        tasks = [(w, k, j) for w, k in (("W1", "tone"), ("W3", "tone"), ("W1", "bandnoise"), ("W3", "bandnoise"),
                                        ("W2", "bandnoise")) for j in grid]
        res = cached_map(awgn_point, tasks, "awgn")
        (OUT / "awgn.json").write_text(json.dumps(dict(grid=grid, points=res, provenance=provenance()), indent=1))
        return
    if stage == "rooms":
        import jammers as J
        sys.path.insert(0, str(ROOT / "experiment-2b" / "fec"))
        from fec import ablate
        ent = [e for e in ablate.trial_set("tuning") if e["kind"] in ("mit", "but") and 1.0 <= e["distance_m"] <= 5.0]
        ids = [e["id"] for e in ent][:: max(1, len(ent) // 100)][:100]
        grid = [float(v) for v in range(-10, 31, 4)]
        tasks = [(n, k, j, ids) for n in ("MFSK", "W1", "W2", "W3") for k in J.KINDS for j in grid]
        res = cached_map(room_task, tasks, "rooms")
        (OUT / "rooms.json").write_text(json.dumps(dict(grid=grid, ids=ids, background_ebn0_db=32.0,
                                                        results=res, provenance=provenance()), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
