"""Figures, tables and macros for c2_report.tex from experiment-3/data/*.json.

    uv run python experiment-3/report_c2.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D, T, F = HERE / "data", HERE / "tables", HERE / "figures"
NAMES = {"MFSK": "96-MFSK (B3)", "W1": "W1 DSSS m-seq.", "W2": "W2 chirp BOK", "W3": "W3 keyed DSSS"}
COLS = {"MFSK": "#7A7A7A", "W1": "#3E6D8E", "W2": "#B35900", "W3": "#2E7D32"}


TAG = {"W1": "Wone", "W2": "Wtwo", "W3": "Wthree", "MFSK": "Mfsk"}


def key(mod, L, e):
    return f"{mod}|L{'None' if mod == 'MFSK' else L}|{e:g}"


def curves(res, rake, group, ax, title):
    for mod in ("MFSK", "W1", "W2", "W3"):
        L = None if mod == "MFSK" else rake[mod]["L"]
        g = res["grid"]
        p = [1 - res["summary"][key(mod, L, e)][group]["fer"] for e in g]
        lo = [1 - res["summary"][key(mod, L, e)][group]["fer_ci95"][1] for e in g]
        hi = [1 - res["summary"][key(mod, L, e)][group]["fer_ci95"][0] for e in g]
        yerr = [np.maximum(0, np.array(p) - lo), np.maximum(0, np.array(hi) - p)]   # clip -1e-17 rounding
        ax.errorbar(g, p, yerr=yerr, marker="o", ms=3, capsize=2,
                    color=COLS[mod], label=NAMES[mod] + ("" if L is None else f" (L={L})"))
    ax.axhline(0.9, color="k", lw=0.6, ls=":")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("$E_b/N_0$ per payload bit (dB)", fontsize=8)
    ax.set_ylabel("exact frames", fontsize=8)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)


def table(res, rake, group, name):
    rows = [r"\begin{tabular}{l" + "r" * len(res["grid"]) + "}", r"\toprule",
            "Modem & " + " & ".join(f"{e:g} dB" for e in res["grid"]) + r"\\", r"\midrule"]
    for mod in ("MFSK", "W1", "W2", "W3"):
        L = None if mod == "MFSK" else rake[mod]["L"]
        cells = []
        for e in res["grid"]:
            s = res["summary"][key(mod, L, e)][group]
            cells.append(f"{100 * (1 - s['fer']):.0f} [{100 * (1 - s['fer_ci95'][1]):.0f},{100 * (1 - s['fer_ci95'][0]):.0f}]")
        rows.append(NAMES[mod] + " & " + " & ".join(cells) + r"\\")
    rows.append(r"\midrule")
    for mod in ("MFSK", "W1", "W2", "W3"):
        L = None if mod == "MFSK" else rake[mod]["L"]
        cells = [f"{res['summary'][key(mod, L, e)][group]['goodput_bps']:.1f}" for e in res["grid"]]
        rows.append(NAMES[mod] + " goodput (b/s) & " + " & ".join(cells) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (T / name).write_text("\n".join(rows) + "\n")


def main():
    T.mkdir(exist_ok=True)
    F.mkdir(exist_ok=True)
    aw = json.loads((D / "awgn_ber.json").read_text())
    rk = json.loads((D / "rake_choice.json").read_text())
    tu = json.loads((D / "rooms_tuning.json").read_text())
    sp = json.loads((D / "speed.json").read_text())
    rake = rk["choice"]
    m = {}
    for n in ("W1", "W2", "W3"):
        v = aw["modems"][n]
        m[f"aw{TAG[n]}meas"] = f"{v['ebn0_at_ber1e3_measured']:.2f}"
        m[f"aw{TAG[n]}th"] = f"{v['ebn0_at_ber1e3_theory']:.2f}"
        m[f"aw{TAG[n]}gap"] = f"{v['gap_db']:+.2f}"
        m[f"L{TAG[n]}"] = str(rake[n]["L"])
        m[f"rt{TAG[n]}"] = f"{sp['modems'][n]['realtime_factor']:.3f}"
        m[f"dec{TAG[n]}"] = f"{sp['modems'][n]['decode_s_median']:.2f}"
    m["rtMfsk"] = f"{sp['modems']['MFSK']['realtime_factor']:.3f}"
    for n, v in tu["equal_goodput"]["modems"].items():
        m[f"gp{TAG[n]}"] = f"{v['nominal_goodput_bps']:.2f}"
        m[f"air{TAG[n]}"] = f"{v['airtime_s']:.2f}"
        m[f"ratio{TAG[n]}"] = f"{100 * v['ratio_to_mfsk']:.1f}"
    m["hTwoPoint"] = f"{tu['h2_point_ebn0_db']:g}"
    m["hTwoChallenger"] = tu["h2_challenger"]
    m["nTune"] = str(tu["n_trials"])
    # rake table
    rows = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Waveform & L=1 & L=2 & L=4 & L=8\\", r"\midrule"]
    for n in ("W1", "W2", "W3"):
        rows.append(NAMES[n] + " & " + " & ".join(f"{100 * (1 - rake[n]['fer_by_L'][str(L)]):.0f}" for L in (1, 2, 4, 8)) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (T / "c2_rake.tex").write_text("\n".join(rows) + "\n")
    table(tu, rake, "measured_1to5m", "c2_tune_measured.tex")
    table(tu, rake, "sim_1to5m", "c2_tune_sim.tex")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    te_path = D / "rooms_test.json"
    te = json.loads(te_path.read_text()) if te_path.exists() else None
    ncol = 2 if te else 1
    fig, axes = plt.subplots(1, ncol, figsize=(4.2 * ncol, 3.2), squeeze=False)
    curves(tu, rake, "measured_1to5m", axes[0][0], f"tuning rooms, measured IRs 1-5 m (n per point = {tu['summary'][key('W1', rake['W1']['L'], tu['grid'][0])]['measured_1to5m']['n']})")
    if te:
        curves(te, rake, "measured_1to5m", axes[0][1], f"test rooms, measured IRs 1-5 m (n = {te['summary'][key('W1', rake['W1']['L'], te['grid'][0])]['measured_1to5m']['n']})")
    axes[0][0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(F / "c2_rooms.pdf")
    plt.close(fig)
    if te:
        table(te, rake, "measured_1to5m", "c2_test_measured.tex")
        table(te, rake, "sim_1to5m", "c2_test_sim.tex")
        h = te["h2"]
        a, b = h["challenger_measured"], h["mfsk_measured"]
        m.update(hTwoVerdict=h["verdict"],
                 hTwoChFer=f"{100 * a['fer']:.1f}", hTwoChLo=f"{100 * a['fer_ci95'][0]:.1f}", hTwoChHi=f"{100 * a['fer_ci95'][1]:.1f}",
                 hTwoMfFer=f"{100 * b['fer']:.1f}", hTwoMfLo=f"{100 * b['fer_ci95'][0]:.1f}", hTwoMfHi=f"{100 * b['fer_ci95'][1]:.1f}",
                 hTwoN=str(a["n"]), hTwoChBer=f"{a['ber']:.4f}", hTwoMfBer=f"{b['ber']:.4f}", nTest=str(te["n_trials"]))
    (T / "c2_values.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    print("written; test present:", bool(te))


if __name__ == "__main__":
    main()
