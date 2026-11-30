"""Analyse C3: P_D, realised P_FA, ROC/AUC, Rustle-style error, key figure, tables.

    uv run python experiment-3/detect/analyze_c3.py   -> data/c3/summary.json, figures, tables
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent
ROOT = EXP3.parent
sys.path.insert(0, str(ROOT))
D = EXP3 / "data" / "c3"
FIG, TAB = EXP3 / "figures", EXP3 / "tables"
DET = ["energy_wide", "energy_band", "flatness", "kurtosis", "cyclo_chip", "cyclo_carrier", "cnn"]
DLAB = {"energy_wide": "energy (wide)", "energy_band": "energy (band ratio)", "flatness": "spectral flatness",
        "kurtosis": "spectrogram kurtosis", "cyclo_chip": "cyclo. chip rate", "cyclo_carrier": "cyclo. carrier",
        "cnn": "CNN"}
MODEMS = ["MFSK", "W1", "W2", "W3"]
MLAB = {"MFSK": "96-MFSK (B3)", "W1": "W1 DSSS", "W2": "W2 chirp BOK", "W3": "W3 keyed DSSS"}


def wilson(k, n, z=1.96):
    from sifi_eval.harness import wilson as w
    return w(k, n, z)


def roc(h1, h0):
    t = np.sort(np.unique(np.concatenate([h1, h0])))[::-1]
    pd = np.array([np.mean(h1 > x) for x in t])
    pf = np.array([np.mean(h0 > x) for x in t])
    pd = np.concatenate([[0], pd, [1]])
    pf = np.concatenate([[0], pf, [1]])
    auc = float(np.trapezoid(pd, pf))
    err = float(np.min((1 - pd) + pf))
    return pf, pd, auc, err


def bob(name, L):
    """C2 test rows for the BUT test rooms at 1-5 m: FER and BER (erasures as all-wrong)."""
    te = json.loads((EXP3 / "data" / "rooms_test.json").read_text())
    out = {}
    for e in te["grid"]:
        r = [q for q in te["rows"] if q["modem"] == name and q["ebn0_db"] == e and q["kind"] == "but"
             and 1.0 <= q["distance_m"] <= 5.0]
        n = len(r)
        ex = sum(q["exact"] for q in r)
        errs = sum(66 if q["erased"] else q["bit_errors"] for q in r)
        out[e] = dict(n=n, fer=(n - ex) / n, fer_ci95=wilson(n - ex, n), ber=errs / (66 * n))
    return out


def main():
    thr = json.loads((D / "thresholds.json").read_text())["thresholds"]
    te = json.loads((D / "test.json").read_text())
    tr = json.loads((D / "train.json").read_text())
    rk = json.loads((EXP3 / "data" / "rake_choice.json").read_text())["choice"]
    grid = te["grid"]
    S = dict(grid=grid, n_h0_test=te["n_h0"], n_h1_per_point=te["n_h1_per_point"], modems={})
    for n in MODEMS:
        h0 = {d: np.array([r[n][d] for r in te["h0"]]) for d in DET}
        mres = dict(realised_pfa={}, points={}, bob=bob(n, None if n == "MFSK" else rk[n]["L"]),
                    cnn_params=tr["models"][n]["params"], cnn_bytes=tr["models"][n]["size_bytes"])
        for d in DET:
            k = int(np.sum(h0[d] > thr[n][d]))
            mres["realised_pfa"][d] = dict(k=k, n=len(h0[d]), pfa=k / len(h0[d]), ci95=wilson(k, len(h0[d])))
        for e in grid:
            rows = te["h1"][n][str(e)]
            pt = dict(snr_willie_db_mean=float(np.mean([r["snr_willie_db"] for r in rows])), detectors={})
            for d in DET:
                h1 = np.array([r[d] for r in rows])
                k = int(np.sum(h1 > thr[n][d]))
                pf, pd, auc, err = roc(h1, h0[d])
                pt["detectors"][d] = dict(k=k, n=len(h1), pd=k / len(h1), ci95=wilson(k, len(h1)), auc=auc,
                                          rustle_error=err)
            pt["best_detector"] = max(DET, key=lambda d: pt["detectors"][d]["pd"])
            mres["points"][str(e)] = pt
        S["modems"][n] = mres
    (D / "summary.json").write_text(json.dumps(S, indent=1))
    figures(S, te, thr)
    tables(S, tr)
    print("analysed")


def figures(S, te, thr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    grid = S["grid"]
    cols = dict(zip(DET, ["#9A9A9A", "#555555", "#B35900", "#E0A040", "#3E6D8E", "#7FA7C6", "#2E7D32"]))
    # key figure
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, n in zip(axes, MODEMS):
        m = S["modems"][n]
        for d in DET:
            pd = [m["points"][str(e)]["detectors"][d]["pd"] for e in grid]
            ax.plot(grid, pd, marker="o", ms=3, lw=1, color=cols[d], label=f"Willie: {DLAB[d]}")
        b = [m["bob"][e]["fer"] for e in grid]
        ax.plot(grid, b, "k--", lw=1.8, label="Bob: frame error rate")
        ax.plot(grid, [m["bob"][e]["ber"] for e in grid], "k:", lw=1.8, label="Bob: BER (failed frames all wrong)")
        ax.axhline(0.01, color="k", lw=0.5, ls=":")
        ax.set_title(MLAB[n], fontsize=9)
        ax.set_xlabel("$E_b/N_0$ per payload bit (dB)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Willie $P_D$  /  Bob FER, BER", fontsize=8)
    axes[-1].legend(fontsize=6, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG / "c3_key.pdf")
    plt.close(fig)
    # P_D vs SNR at Willie
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    for ax, n in zip(axes, MODEMS):
        m = S["modems"][n]
        x = [m["points"][str(e)]["snr_willie_db_mean"] for e in grid]
        for d in DET:
            ax.plot(x, [m["points"][str(e)]["detectors"][d]["pd"] for e in grid], marker="o", ms=3, lw=1,
                    color=cols[d], label=DLAB[d])
        ax.set_title(MLAB[n], fontsize=9)
        ax.set_xlabel("mean in-band SNR at Willie (dB)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$P_D$ at $P_{FA}=0.01$", fontsize=8)
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "c3_pd_vs_snr.pdf")
    plt.close(fig)
    # ROC at 20 dB
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    for ax, n in zip(axes, MODEMS):
        h0 = {d: np.array([r[n][d] for r in te["h0"]]) for d in DET}
        rows = te["h1"][n]["20.0"]
        for d in DET:
            pf, pd, auc, _ = roc(np.array([r[d] for r in rows]), h0[d])
            ax.plot(pf, pd, color=cols[d], lw=1, label=f"{DLAB[d]} (AUC {auc:.2f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_title(f"{MLAB[n]}, 20 dB", fontsize=9)
        ax.set_xlabel("$P_{FA}$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=5.5, loc="lower right")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$P_D$", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "c3_roc20.pdf")
    plt.close(fig)


def tables(S, tr):
    TAB.mkdir(exist_ok=True)
    grid = S["grid"]
    for n in MODEMS:
        m = S["modems"][n]
        rows = [r"\begin{tabular}{l" + "r" * len(grid) + "r}", r"\toprule",
                "Detector & " + " & ".join(f"{e:g}" for e in grid) + r" & real.\ $P_{FA}$\\", r"\midrule"]
        for d in DET:
            cells = [f"{100 * m['points'][str(e)]['detectors'][d]['pd']:.0f}" for e in grid]
            rp = m["realised_pfa"][d]
            rows.append(f"{DLAB[d]} & " + " & ".join(cells) + f" & {100 * rp['pfa']:.1f}\\%\\\\")
        rows.append(r"\midrule")
        rows.append("Bob FER (\\%, C2) & " + " & ".join(f"{100 * m['bob'][e]['fer']:.0f}" for e in grid) + r" & \\")
        rows.append("Bob BER (\\%, C2) & " + " & ".join(f"{100 * m['bob'][e]['ber']:.1f}" for e in grid) + r" & \\")
        rows.append("mean SNR at Willie (dB) & " + " & ".join(
            f"{m['points'][str(e)]['snr_willie_db_mean']:.1f}" for e in grid) + r" & \\")
        rows.append("min.\\ Rustle-style error (\\%) & " + " & ".join(
            f"{100 * min(m['points'][str(e)]['detectors'][d]['rustle_error'] for d in DET):.0f}" for e in grid) + r" & \\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        (TAB / f"c3_{n}.tex").write_text("\n".join(rows) + "\n")
    m = {f"cnnParams": str(tr["models"]["W1"]["params"]), "cnnKB": f"{tr['models']['W1']['size_bytes'] / 1024:.0f}",
         "nTrainHone": str(tr["n_train_h1"]), "nTrainHzero": str(tr["n_train_h0"]),
         "silTune": str(tr["silence_files"]["tuning"]), "silTest": str(tr["silence_files"]["test"]),
         "nHzeroTest": str(S["n_h0_test"]), "nHonePoint": str(S["n_h1_per_point"])}
    (TAB / "c3_values.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))


if __name__ == "__main__":
    main()
