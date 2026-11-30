"""Figures and LaTeX tables for D4 (called by d4_compare.py; rerun alone with
    uv run python experiment-4/d4_figures.py )."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG, TAB = HERE / "figures", HERE / "tables"
COL = {"JANUS-like": "#7A7A7A", "W1": "#3E6D8E", "W2": "#B35900", "W3": "#2E7D32"}
LS = {0: "-", 1: "--"}
ENVS = ["D20-iso-sand", "D20-iso-mud", "D100-iso-sand", "D100-iso-mud", "D100-summer-sand", "D100-summer-mud"]


def eb(ax, x, v, key, col, ls, lab, floor=None):
    y = np.array([q[key] for q in v])
    lo = np.array([q[key + "_ci95"][0] for q in v])
    hi = np.array([q[key + "_ci95"][1] for q in v])
    if floor is not None:
        y, lo, hi = np.maximum(y, floor), np.maximum(lo, floor), np.maximum(hi, floor)
    ax.errorbar(x, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], color=col, ls=ls, marker="o", ms=3,
                capsize=2, lw=1, label=lab)


def make(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    mods = list(out["modems"])
    levels = [f"{v:g}" for v in out["levels_eb_tx_db"]]
    # ---- FER and BER against range, per environment
    fig, axes = plt.subplots(len(ENVS), 2, figsize=(11, 15), sharex=True)
    for i, env in enumerate(ENVS):
        for j, (key, title) in enumerate((("fer", "frame error rate"), ("ber", "bit error rate"))):
            a = axes[i][j]
            for m in mods:
                for li, lv in enumerate(levels):
                    cells = out["range"][m][lv][env]
                    rk = sorted(cells, key=float)
                    eb(a, [float(r) for r in rk], [cells[r] for r in rk], key, COL[m], LS[li],
                       f"{m}, Eb {lv} dB" if (i == 0 and j == 0) else None, floor=1e-4 if key == "ber" else None)
            if key == "ber":
                a.set_yscale("log")
                a.set_ylim(1e-4, 1)
            else:
                a.set_ylim(-0.03, 1.03)
            a.set_xscale("log")
            a.set_xticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            a.grid(alpha=0.3, which="both")
            a.set_title(f"{env}: {title}", fontsize=8)
            if i == len(ENVS) - 1:
                a.set_xlabel("range (km)")
    axes[0][0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "d4_range.pdf")
    plt.close(fig)
    # ---- against received Eb/N0, pooled over the six environments, at 1 and 5 km
    rngs = sorted(out["snr"][mods[0]], key=float)
    fig, axes = plt.subplots(2, len(rngs), figsize=(11, 7))
    for j, r in enumerate(rngs):
        for i, (key, title) in enumerate((("fer", "frame error rate"), ("ber", "bit error rate"))):
            a = axes[i][j]
            for m in mods:
                pts = out["snr"][m][r]
                ek = sorted(pts, key=float)
                eb(a, [pts[e]["ebn0_rx_db_mean"] for e in ek], [pts[e] for e in ek], key, COL[m], "-", m,
                   floor=1e-4 if key == "ber" else None)
            if key == "ber":
                a.set_yscale("log")
                a.set_ylim(1e-4, 1)
            else:
                a.set_ylim(-0.03, 1.03)
            a.grid(alpha=0.3, which="both")
            a.set_title(f"{r} km, all six environments: {title}", fontsize=9)
            a.set_xlabel("received Eb/N0 per payload bit (dB)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "d4_snr.pdf")
    plt.close(fig)
    # ---- goodput against range (pooled over environments)
    fig, axes = plt.subplots(1, len(levels), figsize=(11, 3.8), sharey=True)
    for li, lv in enumerate(levels):
        a = axes[li]
        for m in mods:
            rk = sorted(out["range"][m][lv][ENVS[0]], key=float)
            gp, lo, hi = [], [], []
            for r in rk:
                cells = [out["range"][m][lv][env][r] for env in ENVS]
                k = sum(c["exact"] for c in cells)
                n = sum(c["n"] for c in cells)
                nb, air = out["modems"][m]["payload_bits"], out["modems"][m]["airtime_s"]
                from sifi_eval.harness import wilson
                w = wilson(k, n)
                gp.append(k * nb / (n * air))
                lo.append(w[0] * nb / air)
                hi.append(w[1] * nb / air)
            gp, lo, hi = map(np.array, (gp, lo, hi))
            a.errorbar([float(r) for r in rk], gp, yerr=[gp - lo, hi - gp], color=COL[m], marker="o", ms=3,
                       capsize=2, label=m)
        a.set_xscale("log")
        a.set_xticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlabel("range (km)")
        a.set_title(f"goodput, transmit Eb {lv} dB re 1 uPa^2 s (all environments)", fontsize=8)
        a.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("goodput (bit/s)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "d4_goodput.pdf")
    plt.close(fig)
    # ---- detectability at the second hydrophone
    dets = ["energy_band", "energy_wide"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, d in zip(axes, dets):
        for m in mods:
            for li, lv in enumerate(levels):
                cells = out["detect"][m][lv][d]
                rk = sorted(cells, key=float)
                y = np.array([cells[r]["pd"] for r in rk])
                lo = np.array([cells[r]["ci95"][0] for r in rk])
                hi = np.array([cells[r]["ci95"][1] for r in rk])
                a.errorbar([float(r) for r in rk], y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], color=COL[m],
                           ls=LS[li], marker="o", ms=3, capsize=2, label=f"{m}, Eb {lv} dB" if d == dets[0] else None)
        a.axhline(0.01, color="grey", lw=0.6, ls=":")
        a.set_xscale("log")
        a.set_xticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_ylim(-0.03, 1.03)
        a.set_xlabel("range (km)")
        a.set_title(f"Willie (second hydrophone): {d}, P_FA = 0.01", fontsize=8)
        a.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("detection probability")
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "d4_detect.pdf")
    plt.close(fig)
    tables(out)


def tables(out):
    mods = list(out["modems"])
    levels = [f"{v:g}" for v in out["levels_eb_tx_db"]]
    rows = [r"\begin{tabular}{lrrrllll}", r"\toprule",
            r"Modem & airtime (s) & payload & max goodput & "
            + " & ".join(f"FER, Eb {lv} dB & goodput, Eb {lv} dB" for lv in levels) + r"\\",
            r" & & bits & (bit/s) & " + " & ".join(r"(\%) & (bit/s)" for _ in levels) + r"\\", r"\midrule"]
    for m in mods:
        mm = out["modems"][m]
        cells = []
        for lv in levels:
            p = out["pooled"][m][lv]
            cells.append(f"{100 * p['fer']:.1f} [{100 * p['fer_ci95'][0]:.1f}, {100 * p['fer_ci95'][1]:.1f}] & "
                         f"{p['goodput_bps']:.2f} [{p['goodput_ci95_bps'][0]:.2f}, {p['goodput_ci95_bps'][1]:.2f}]")
        rows.append(f"{m} & {mm['airtime_s']:.2f} & {mm['payload_bits']} & {mm['max_goodput_bps']:.1f} & " + " & ".join(cells) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "d4_pooled.tex").write_text("\n".join(rows) + "\n")
    import math
    w = out["willie"]
    mac = dict(dFourFrames=out["frames"], dFourHzero=w["n_h0"], dFourWin=f"{w['window_s']:g}",
               dFourPfaBand=f"{100 * w['realised_pfa']['energy_band']:.1f}",
               dFourPfaWide=f"{100 * w['realised_pfa']['energy_wide']:.1f}",
               dFourLvA=levels[0], dFourLvB=levels[1])
    for m, key in (("JANUS-like", "J"), ("W1", "Wone"), ("W2", "Wtwo"), ("W3", "Wthree")):
        mm = out["modems"][m]
        for i, lv in enumerate(out["levels_eb_tx_db"]):
            sl = lv + 10 * math.log10(mm["payload_bits"] / mm["airtime_s"])
            mac[f"dFourSL{key}{'AB'[i]}"] = f"{sl:.1f}"
    (TAB / "d4_values.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE.parent))
    make(json.loads((HERE / "data" / "d4_results.json").read_text()))
