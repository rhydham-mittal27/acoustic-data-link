"""C2 gate: uncoded AWGN BER of W1/W2/W3 against theory (single correlator, L = 1).

    uv run python experiment-3/awgn_ber.py   -> data/awgn_ber.json, figures/awgn_ber.pdf

Eb/N0 is per DATA bit. In sample units: Eb = sum of x^2 over the data portion / number of data
bits (pilots and sync excluded), and real white noise of variance sigma^2 has one-sided density
N0 = 2 sigma^2 in the same units (both are the continuous-time quantities times fs), so
sigma^2 = Eb / (2 Eb/N0).
Per point: frames of 500 raw bits until >= 100 bit errors or >= 400 000 bits.
Check: Eb/N0 at BER 1e-3 (log-linear interpolation) within 0.5 dB of the theory curve of the
same detector: W3 coherent BPSK, W1 differential BPSK, W2 noncoherent binary orthogonal
(formulas derived in experiment-3/design.tex, Section 7).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import erfc, exp, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

FS = 48000
NBITS = 500
MIN_ERR, MAX_BITS = 100, 400_000
GRID = {"W1": np.arange(0, 12.1, 1.0), "W2": np.arange(2, 15.1, 1.0), "W3": np.arange(0, 11.1, 1.0)}
THEORY = {"W3": "bpsk", "W1": "dbpsk", "W2": "ncorth"}


def theory(kind, ebn0_db):
    g = 10 ** (np.asarray(ebn0_db) / 10)
    if kind == "bpsk":
        return 0.5 * np.vectorize(erfc)(np.sqrt(g))
    if kind == "dbpsk":
        return 0.5 * np.exp(-g)
    return 0.5 * np.exp(-g / 2)


def make(name):
    from modems import W1, W2, W3
    return {"W1": W1, "W2": W2, "W3": W3}[name](coded=False, n_bits=NBITS, rake_l=1)


def data_energy_per_bit(m, tx):
    if name_of(m) == "W2":
        return float(np.sum(tx[m.data_start:] ** 2)) / m.n_sym
    d = (len(m.pulse) - 1) // 2
    a, b = m.data_start_chip * m.sps + d, m.end_pilot_chip * m.sps + d
    return float(np.sum(tx[a:b] ** 2)) / (m.n_sym + 1)


def name_of(m):
    return "W2" if m.name.startswith("W2") else ("W3" if m.name.startswith("W3") else "W1")


def point(name, ebn0_db, seed=0):
    m = make(name)
    bits = errs = frames = 0
    while errs < MIN_ERR and bits < MAX_BITS:
        rng = np.random.default_rng([seed, int(round(ebn0_db * 10)), frames])
        b = rng.integers(0, 2, NBITS).astype(np.uint8)
        tx = m.encode(b)
        eb = data_energy_per_bit(m, tx)
        sigma = sqrt(eb / (2 * 10 ** (ebn0_db / 10)))
        x = np.concatenate([np.zeros(14400), tx, np.zeros(24000)])
        y = x + sigma * rng.standard_normal(len(x))
        d = m.decode(y)
        errs += NBITS if d is None else int(np.sum(d != b))
        bits += NBITS
        frames += 1
    return dict(modem=name, ebn0_db=float(ebn0_db), bits=bits, errors=errs, frames=frames, ber=errs / bits)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def at_ber(points, target=1e-3):
    """Eb/N0 where BER crosses target, by linear interpolation of log10(BER) in dB."""
    pts = sorted((p["ebn0_db"], p["ber"]) for p in points if p["ber"] > 0)
    for (e0, b0), (e1, b1) in zip(pts, pts[1:]):
        if b0 >= target >= b1:
            f = (np.log10(target) - np.log10(b0)) / (np.log10(b1) - np.log10(b0))
            return e0 + f * (e1 - e0)
    return None


def theory_at(kind, target=1e-3):
    from scipy.optimize import brentq
    return brentq(lambda e: theory(kind, e) - target, -5, 20)


def main():
    tasks = [(n, e) for n, g in GRID.items() for e in g]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(point, *zip(*tasks)))
    out = dict(nbits_per_frame=NBITS, min_errors=MIN_ERR, max_bits=MAX_BITS, modems={})
    for n in GRID:
        pts = [p | {"ci95": wilson(p["errors"], p["bits"]), "theory": float(theory(THEORY[n], p["ebn0_db"]))}
               for p in res if p["modem"] == n]
        meas, th = at_ber(pts), theory_at(THEORY[n])
        out["modems"][n] = dict(name=make(n).name, theory=THEORY[n], points=pts,
                                ebn0_at_ber1e3_measured=meas, ebn0_at_ber1e3_theory=th,
                                gap_db=None if meas is None else meas - th,
                                within_0p5_db=bool(meas is not None and abs(meas - th) <= 0.5))
        print(n, f"measured {meas}", f"theory {th:.2f}", "gap", out["modems"][n]["gap_db"])
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "awgn_ber.json").write_text(json.dumps(out, indent=1))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (HERE / "figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    e = np.linspace(0, 15, 200)
    for kind, lab, ls in [("bpsk", "theory: coherent BPSK", "-"), ("dbpsk", "theory: DBPSK", "--"),
                          ("ncorth", "theory: noncoherent orthogonal", ":")]:
        ax.semilogy(e, theory(kind, e), "k", ls=ls, lw=0.9, label=lab)
    cols = {"W1": "#3E6D8E", "W2": "#B35900", "W3": "#2E7D32"}
    for n, d in out["modems"].items():
        p = [q for q in d["points"] if q["errors"] > 0]
        x = [q["ebn0_db"] for q in p]
        y = [q["ber"] for q in p]
        lo = [q["ber"] - q["ci95"][0] for q in p]
        hi = [q["ci95"][1] - q["ber"] for q in p]
        ax.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=3.5, color=cols[n], capsize=2,
                    label=f"{n} measured ({d['theory']})")
    ax.axhline(1e-3, color="grey", lw=0.6)
    ax.set_ylim(1e-5, 0.6)
    ax.set_xlim(0, 15)
    ax.set_xlabel("$E_b/N_0$ per data bit (dB)")
    ax.set_ylabel("BER (uncoded)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "awgn_ber.pdf")


if __name__ == "__main__":
    main()
