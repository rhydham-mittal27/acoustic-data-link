"""Figure and tables for D5 (called by d5_decode.py; rerun alone with  uv run python experiment-4/d5_figures.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG, TAB = HERE / "figures", HERE / "tables"
COL = {"janus_like": "#7A7A7A", "w2_bok": "#B35900"}
LAB = {"janus_like": "JANUS-like", "w2_bok": "W2 chirp BOK"}


def make(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    chans = list(next(iter(out["per"].values())))
    fig, axes = plt.subplots(2, len(chans), figsize=(11, 7))
    for j, c in enumerate(chans):
        for s, d in out["per"].items():
            e = sorted(d[c], key=float)
            x = [float(v) for v in e]
            for i, (key, ylab) in enumerate((("per", "packet error ratio"), ("goodput_bps", "goodput (bit/s)"))):
                a = axes[i][j]
                y = np.array([d[c][v][key] for v in e])
                if key == "per":
                    lo = np.array([d[c][v]["per_ci95"][0] for v in e])
                    hi = np.array([d[c][v]["per_ci95"][1] for v in e])
                else:
                    r = out["runs"][s]["channels"][c]["effectiveBitRate"]
                    lo = np.array([(1 - d[c][v]["per_ci95"][1]) * r for v in e])
                    hi = np.array([(1 - d[c][v]["per_ci95"][0]) * r for v in e])
                a.errorbar(x, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], color=COL[s], marker="o", ms=4,
                           capsize=2, label=f"{LAB[s]} ({d[c][e[0]]['packets']} packets)")
                a.set_ylabel(ylab)
                a.grid(alpha=0.3, which="both")
                if key == "per":
                    a.set_yscale("log")
                    a.set_ylim(1e-3, 1.2)
                a.set_xlabel("Eb/N0 (dB), AWGN as defined by Watermark's sfetch")
                a.set_title(f"Watermark {c}", fontsize=9)
                a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "d5_per.pdf")
    plt.close(fig)
    rows = [r"\begin{tabular}{llrrrr" + "r" * len(out["ebn0_grid_db"]) + "}", r"\toprule",
            r"Signal & channel & bits & packets & eff.\ bit rate & band & "
            + " & ".join(f"{e:g}\\,dB" for e in out["ebn0_grid_db"]) + r"\\", r"\midrule"]
    for s, d in out["per"].items():
        for c in chans:
            run = out["runs"][s]["channels"][c]
            cells = " & ".join(f"{100 * d[c][f'{e:g}']['per']:.1f}" for e in out["ebn0_grid_db"])
            rows.append(f"{LAB[s]} & {c} & {run['nBits']:.0f} & {run['nPackets']:.0f} & {run['effectiveBitRate']:.2f} & "
                        f"10.40--14.56\\,kHz & {cells}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "d5_per.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    make(json.loads((HERE / "data" / "d5_results.json").read_text()))
