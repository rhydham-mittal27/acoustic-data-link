"""Analyse C4: theory check, anti-jam margins against C1's processing gain, room curves.

    uv run python experiment-3/jam/analyze_c4.py   -> data/c4/summary.json, figures, tables

Theory (no multipath, background Eb/N0 = 30 dB per data bit, derivation in c4_report.tex):
  tone at the carrier, random code (W3), coherent BPSK, jammer phase phi uniform:
      Pb = E_phi Q( sqrt( 2 / (N0/Eb + 2 JSR cos^2(phi) / N) ) )
  tone at the carrier, fixed m-sequence (W1, code sum +/-1), DBPSK: the despread tone is a
      constant vector of power JSR*Ec against the signal's N^2*Ec; DBPSK makes no error while
      |I| < |S|, i.e. for JSR < N^2 (36.0 dB for N = 63)  ->  Pb ~ 0 on the whole grid.
  band noise over the occupied band B: J0 = J / B, Eb/J0 = B / (Rb JSR):
      W3: Q(sqrt(2 g)), W1: exp(-g)/2, W2: exp(-g/2)/2, with g = 1 / (N0/Eb + Rb JSR / B).
Anti-jam margin: the JSR at which BER = 1e-3.
  C1 prediction: Gp - (Eb/N0)_req with Gp = 10 log10(Rc/Rb) = 10 log10 N (DSSS) or
  10 log10(B Ts) (BOK, its time-bandwidth product).
"""
from __future__ import annotations

import json
import sys
from math import erfc, exp, log10, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent
ROOT = EXP3.parent
sys.path.insert(0, str(ROOT))
D, FIG, TAB = EXP3 / "data" / "c4", EXP3 / "figures", EXP3 / "tables"
N, RC, B = 63, 2400.0, 4800.0
RB_DSSS, RB_BOK, TS = RC / N, 40.0, 0.025
N0_EB = 10 ** (-30 / 10)
REQ = {"W3": 6.78952261240417, "W1": 7.934137466447398, "W2": 10.94443742308721}   # design_numbers.json
JKIND = ["tone", "multitone", "bandnoise", "sweep_fast", "sweep_slow", "pulsed10", "pulsed50", "noisex"]
JLAB = {"tone": "tone at carrier", "multitone": "4 tones", "bandnoise": "band noise", "sweep_fast": "sweep (T/10)",
        "sweep_slow": "sweep (T)", "pulsed10": "pulsed noise 10\\%", "pulsed50": "pulsed noise 50\\%", "noisex": "NOISEX military"}
MLAB = {"MFSK": "96-MFSK (B3)", "W1": "W1 DSSS", "W2": "W2 chirp BOK", "W3": "W3 keyed DSSS"}


def q(x):
    return 0.5 * erfc(x / sqrt(2))


def theory(wname, kind, jsr_db):
    j = 10 ** (jsr_db / 10)
    if kind == "tone":
        if wname == "W1":
            return 0.0 if j < N ** 2 else float("nan")
        phi = np.linspace(0, np.pi, 2001)
        return float(np.mean([q(sqrt(2 / (N0_EB + 2 * j * np.cos(p) ** 2 / N))) for p in phi]))
    rb = RB_BOK if wname == "W2" else RB_DSSS
    g = 1 / (N0_EB + rb * j / B)
    return {"W3": q(sqrt(2 * g)), "W1": 0.5 * exp(-g), "W2": 0.5 * exp(-g / 2)}[wname]


def cross(xs, ys, target=1e-3):
    """x where y first rises through target (log-linear interpolation)."""
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 <= target <= y1:
            if y0 <= 0:
                return x1 if y1 == target else x0 + (x1 - x0) * 0.5
            f = (np.log10(target) - np.log10(y0)) / (np.log10(y1) - np.log10(y0))
            return x0 + f * (x1 - x0)
    return None


def wilson(k, n):
    from sifi_eval.harness import wilson as w
    return w(k, n)


def main():
    aw = json.loads((D / "awgn.json").read_text())
    S = dict(awgn={}, margins={}, rooms={})
    for p in aw["points"]:
        S["awgn"].setdefault(f"{p['modem']}|{p['jammer']}", []).append(
            p | dict(theory=theory(p["modem"], p["jammer"], p["jsr_db"]), ci95=wilson(p["errors"], p["bits"]),
                     ci95_synced=wilson(p["synced_errors"], p["synced_bits"]) if p["synced_bits"] else None))
    pred = {"W3": 10 * log10(N) - REQ["W3"], "W1": 10 * log10(N) - REQ["W1"], "W2": 10 * log10(B * TS) - REQ["W2"]}
    for key, pts in S["awgn"].items():
        w, k = key.split("|")
        xs = [p["jsr_db"] for p in pts]
        th = [p["theory"] for p in pts]
        thx = np.linspace(min(xs), max(xs), 341)
        th_fine = [theory(w, k, x) for x in thx]
        S["margins"][key] = dict(
            measured_with_erasures=cross(xs, [p["ber"] for p in pts]),
            measured_synced=cross(xs, [p["ber_synced"] for p in pts]),
            theory=cross(list(thx), th_fine),
            c1_prediction=pred[w] if k == "bandnoise" else None,
            c1_prediction_band=(10 * log10(B / (RB_BOK if w == "W2" else RB_DSSS)) - REQ[w]) if k == "bandnoise" else None)
    ro = json.loads((D / "rooms.json").read_text())
    for r in ro["results"]:
        rows = r["rows"]
        n = len(rows)
        ex = sum(q_["exact"] for q_ in rows)
        errs = sum(66 if q_["erased"] else q_["bit_errors"] for q_ in rows)
        S["rooms"].setdefault(r["modem"], {}).setdefault(r["jammer"], []).append(dict(
            jsr_db=r["jsr_db"], n=n, fer=(n - ex) / n, fer_ci95=wilson(n - ex, n), ber=errs / (66 * n),
            ber_ci95=wilson(errs, 66 * n), erasures=sum(q_["erased"] for q_ in rows)))
    S["room_grid"] = ro["grid"]
    S["room_n_irs"] = len(ro["ids"])
    noisex_inband(S)
    for m, js in S["rooms"].items():
        for k, pts in js.items():
            pts.sort(key=lambda p: p["jsr_db"])
            S["margins"][f"rooms|{m}|{k}"] = dict(jsr_fer_50=cross([p["jsr_db"] for p in pts], [p["fer"] for p in pts], 0.5))
    (D / "summary.json").write_text(json.dumps(S, indent=1))
    figures(S)
    tables(S)
    print(json.dumps({k: v for k, v in S["margins"].items() if not k.startswith("rooms")}, indent=1))


def figures(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    cols = {"W1": "#3E6D8E", "W2": "#B35900", "W3": "#2E7D32"}
    for ax, kind in zip(axes, ["tone", "bandnoise"]):
        for key, pts in S["awgn"].items():
            w, k = key.split("|")
            if k != kind:
                continue
            xs = np.array([p["jsr_db"] for p in pts])
            thx = np.linspace(xs.min(), xs.max(), 200)
            th = [theory(w, k, x) for x in thx]
            ax.semilogy(thx, np.maximum(th, 1e-7), color=cols[w], lw=1, ls="--")
            y = [p["ber_synced"] if p["ber_synced"] else np.nan for p in pts]
            lo = [p["ber_synced"] - p["ci95_synced"][0] if p["ci95_synced"] else 0 for p in pts]
            hi = [p["ci95_synced"][1] - p["ber_synced"] if p["ci95_synced"] else 0 for p in pts]
            ax.errorbar(xs, np.maximum(np.array(y, dtype=float), 1e-7), yerr=[lo, hi], fmt="o", ms=3, capsize=2,
                        color=cols[w], label=f"{w} measured (synced frames)")
            z = [(p["jsr_db"], p["ci95_synced"][1]) for p in pts if p["ber_synced"] == 0 and p["ci95_synced"]]
            if z:                                   # zero errors: show the 95 % upper bound, not an invisible 0
                ax.semilogy(*zip(*z), ls="none", marker="v", ms=4, mfc="none", color=cols[w],
                            label=f"{w}: 0 errors (95% upper bound)")
            er = [p["ber"] for p in pts]
            ax.semilogy(xs, np.maximum(er, 1e-7), color=cols[w], lw=0.6, ls=":", label=f"{w} incl. sync erasures")
        ax.axhline(1e-3, color="grey", lw=0.5)
        ax.set_ylim(1e-6, 1)
        ax.set_xlabel("JSR (dB)")
        ax.set_ylabel("uncoded BER")
        ax.set_title({"tone": "tone at carrier (dashed: theory)", "bandnoise": "band noise (dashed: theory)"}[kind], fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "c4_awgn.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
    mcol = {"MFSK": "#7A7A7A", "W1": "#3E6D8E", "W2": "#B35900", "W3": "#2E7D32"}
    for ax, k in zip(axes.ravel(), JKIND):
        for m in ("MFSK", "W1", "W2", "W3"):
            pts = S["rooms"][m][k]
            x = [p["jsr_db"] for p in pts]
            y = [p["fer"] for p in pts]
            lo = [max(0, p["fer"] - p["fer_ci95"][0]) for p in pts]
            hi = [max(0, p["fer_ci95"][1] - p["fer"]) for p in pts]
            ax.errorbar(x, y, yerr=[lo, hi], marker="o", ms=2.5, capsize=1.5, lw=1, color=mcol[m], label=MLAB[m])
        ax.set_title(JLAB[k].replace("\\%", "%"), fontsize=9)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    for ax in axes[1]:
        ax.set_xlabel("JSR at Bob (dB)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("frame error rate", fontsize=8)
    axes[0][0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "c4_rooms.pdf")
    plt.close(fig)


def fmt(v, nd=1):
    return "--" if v is None else f"{v:.{nd}f}"


def room_cell(S, m, k):
    """JSR at FER 50 %, or a bound when the curve never crosses 50 % on the grid."""
    v = S["margins"][f"rooms|{m}|{k}"]["jsr_fer_50"]
    if v is not None:
        return fmt(v)
    pts = S["rooms"][m][k]
    return f"$>{pts[-1]['jsr_db']:.0f}$" if pts[-1]["fer"] < 0.5 else f"$<{pts[0]['jsr_db']:.0f}$"


def noisex_inband(S):
    """Share of each NOISEX recording's power inside each modem band (JSR counts the whole band, J10)."""
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT / "experiment-2b"))
    try:
        import jammers as J
    except Exception as ex:                     # raw NOISEX files are local only
        S["noisex_inband_db"] = f"unavailable: {ex}"
        return
    bands = {"MFSK": (868.421052631579, 6931.578947368421), "DSSS/BOK": (1600.0, 6400.0)}
    out = {}
    for nm in J.NOISEX:
        x = np.asarray(J._noisex(nm), dtype=float)
        X = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / 48000)
        out[nm] = {b: float(10 * log10(X[(f >= lo) & (f <= hi)].sum() / X.sum())) for b, (lo, hi) in bands.items()}
    S["noisex_inband_db"] = out


def tables(S):
    TAB.mkdir(exist_ok=True)
    rows = [r"\begin{tabular}{llrrrrr}", r"\toprule",
            r"Waveform & jammer & C1 prediction & with band $B$ & theory & measured (synced) & measured (all)\\",
            r"\midrule"]
    for key in ("W3|tone", "W1|tone", "W3|bandnoise", "W1|bandnoise", "W2|bandnoise"):
        mg = S["margins"][key]
        w, k = key.split("|")
        top = max(p["jsr_db"] for p in S["awgn"][key])
        meas = lambda v: fmt(v) if v is not None else f"$>{top:.0f}$"
        th = fmt(mg["theory"]) if mg["theory"] is not None else (f"$\geq {20 * log10(N):.0f}$" if key == "W1|tone" else "--")
        rows.append(f"{w} & {JLAB[k]} & {fmt(mg['c1_prediction'])} & {fmt(mg['c1_prediction_band'])} & "
                    f"{th} & {meas(mg['measured_synced'])} & {meas(mg['measured_with_erasures'])}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "c4_margins.tex").write_text("\n".join(rows) + "\n")
    rows = [r"\begin{tabular}{l" + "r" * 4 + "}", r"\toprule", r"Jammer & 96-MFSK & W1 & W2 & W3\\", r"\midrule"]
    for k in JKIND:
        cells = [room_cell(S, m, k) for m in ("MFSK", "W1", "W2", "W3")]
        rows.append(f"{JLAB[k]} & " + " & ".join(cells) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "c4_rooms_margin.tex").write_text("\n".join(rows) + "\n")
    base = {m: S["rooms"][m]["bandnoise"][0] for m in S["rooms"]}
    (TAB / "c4_values.tex").write_text(
        f"\\newcommand{{\\cfourIRs}}{{{S['room_n_irs']}}}\n"
        + "".join(f"\\newcommand{{\\base{m.replace('W1','Wone').replace('W2','Wtwo').replace('W3','Wthree').replace('MFSK','Mfsk')}}}"
                  f"{{{100 * base[m]['fer']:.0f}}}\n" for m in base)
        + "".join(f"\\newcommand{{\\nx{nm.capitalize().replace('16', 'sixteen').replace('109', 'onezeronine')}{'Mfsk' if b == 'MFSK' else 'Ss'}}}{{{v:.1f}}}\n"
                  for nm, d in (S["noisex_inband_db"].items() if isinstance(S["noisex_inband_db"], dict) else [])
                  for b, v in d.items()))


if __name__ == "__main__":
    main()
