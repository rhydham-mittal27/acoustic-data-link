"""F2: the paper's figures, drawn from the result JSON files, designed to be readable in greyscale
(black lines, distinct markers and dash patterns, hatched bars).   uv run python docs/paper/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                     "legend.fontsize": 6, "legend.frameon": False, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "savefig.bbox": "tight", "pdf.fonttype": 42})
STYLE = {"MFSK": dict(marker="o", ls="-", mfc="white"), "W1": dict(marker="s", ls="--", mfc="black"),
         "W2": dict(marker="^", ls="-.", mfc="white"), "W3": dict(marker="D", ls=":", mfc="black"),
         "JANUS-like": dict(marker="o", ls="-", mfc="black")}
LABEL = {"MFSK": "MFSK-B3", "W1": "W1 DSSS", "W2": "W2 chirp BOK", "W3": "W3 keyed DSSS", "JANUS-like": "JANUS-like"}


def load(rel):
    return json.loads((ROOT / rel).read_text())


def ci_err(p, ci):
    return [[100 * (p - ci[0])], [100 * (ci[1] - p)]]


def fig_reliability():
    s = load("experiment-3/data/rooms_test.json")
    grid, summ = s["grid"], s["summary"]
    keys = {"MFSK": "MFSK|LNone", "W1": "W1|L1", "W2": "W2|L2", "W3": "W3|L8"}
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for i, (m, k) in enumerate(keys.items()):
        xs, ys, lo, hi = [], [], [], []
        for g in grid:
            r = summ[f"{k}|{int(g)}"]["measured_1to5m"]
            xs.append(g + (i - 1.5) * 0.25); ys.append(100 * r["fer"])
            lo.append(max(0.0, 100 * (r["fer"] - r["fer_ci95"][0]))); hi.append(max(0.0, 100 * (r["fer_ci95"][1] - r["fer"])))
        ax.errorbar(xs, ys, yerr=[lo, hi], color="black", capsize=1.5, ms=3.5, label=LABEL[m], **STYLE[m])
    ax.set_xlabel(r"$E_b/N_0$ per payload bit (dB)")
    ax.set_ylabel("frame error rate (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, color="0.85", lw=0.4)
    ax.legend(ncol=2, loc="upper right")
    fig.savefig(OUT / "fig_reliability.pdf"); fig.savefig(OUT / "fig_reliability.png", dpi=200, facecolor="white")


def fig_detectability():
    s = load("experiment-3/data/c3/summary.json")
    grid = s["grid"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9), sharey=True)
    for ax, m in zip(axes, ("W1", "W2", "W3")):
        mm = s["modems"][m]
        pts = [mm["points"][f"{g:.1f}"]["detectors"] for g in grid]
        bob = [100 * (1 - mm["bob"][f"{g:.1f}"]["fer"]) for g in grid]
        for det, st, lab in (("cnn", dict(marker="s", ls="-", mfc="black"), "Willie: CNN $P_D$"),
                             ("cyclo_chip", dict(marker="^", ls="--", mfc="white"), "Willie: chip-rate $P_D$"),
                             ("energy_wide", dict(marker="o", ls=":", mfc="white"), "Willie: energy $P_D$")):
            ax.plot(grid, [100 * p[det]["pd"] for p in pts], color="black", ms=3, label=lab, **st)
        ax.plot(grid, bob, color="0.45", lw=1.6, marker="x", ms=4, ls="-", label="Bob: frames decoded")
        ax.set_title(LABEL[m], fontsize=7)
        ax.set_xlabel(r"$E_b/N_0$ (dB)")
        ax.grid(True, color="0.85", lw=0.4)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("percent")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    fig.savefig(OUT / "fig_detectability.pdf"); fig.savefig(OUT / "fig_detectability.png", dpi=200, facecolor="white")


def fig_jamming():
    s = load("experiment-3/data/c4/summary.json")["margins"]
    jams = [("tone", "tone"), ("multitone", "4 tones"), ("bandnoise", "band noise"), ("sweep_fast", "sweep T/10"),
            ("sweep_slow", "sweep T"), ("pulsed10", "pulsed 10%"), ("pulsed50", "pulsed 50%")]
    mods = ["MFSK", "W1", "W2", "W3"]
    hatch = {"MFSK": "", "W1": "////", "W2": "....", "W3": "xxxx"}
    face = {"MFSK": "0.25", "W1": "white", "W2": "0.8", "W3": "white"}
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    w = 0.2
    for i, m in enumerate(mods):
        vals = [s[f"rooms|{m}|{j}"]["jsr_fer_50"] for j, _ in jams]
        ax.bar([k + (i - 1.5) * w for k in range(len(jams))], vals, w, color=face[m], edgecolor="black",
               hatch=hatch[m], lw=0.5, label=LABEL[m])
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(len(jams)))
    ax.set_xticklabels([l for _, l in jams], rotation=30, ha="right")
    ax.set_ylabel("JSR at 50% frame loss (dB)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=0.8, handlelength=1.5)
    fig.savefig(OUT / "fig_jamming.pdf"); fig.savefig(OUT / "fig_jamming.png", dpi=200, facecolor="white")


def fig_underwater():
    d4 = load("experiment-4/data/d4_results.json")["pooled"]
    d5 = load("experiment-4/data/d5_results.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 1.9))
    mods = ["JANUS-like", "W1", "W2", "W3"]
    for i, (lv, face, hatch, lab) in enumerate((("95", "white", "////", "lower level"),
                                                ("105", "0.6", "", "higher level"))):
        g = [d4[m][lv]["goodput_bps"] for m in mods]
        lo = [max(0.0, d4[m][lv]["goodput_bps"] - d4[m][lv]["goodput_ci95_bps"][0]) for m in mods]
        hi = [max(0.0, d4[m][lv]["goodput_ci95_bps"][1] - d4[m][lv]["goodput_bps"]) for m in mods]
        a.bar([k + (i - 0.5) * 0.36 for k in range(4)], g, 0.36, yerr=[lo, hi], color=face, hatch=hatch,
              edgecolor="black", lw=0.5, capsize=1.5, error_kw=dict(lw=0.5), label=lab)
    a.set_xticks(range(4)); a.set_xticklabels(["JANUS-like", "W1", "W2", "W3"])
    a.set_ylabel("goodput (bit/s)"); a.set_title("Simulated shallow water (Bellhop), pooled", fontsize=7)
    a.legend(loc="upper right")
    grid = d5["ebn0_grid_db"]
    for sig, ch, st, lab in (("janus_like", "NOF1", dict(marker="o", ls="-", mfc="black"), "JANUS-like, NOF1"),
                             ("janus_like", "NCS1", dict(marker="o", ls="--", mfc="white"), "JANUS-like, NCS1"),
                             ("w2_bok", "NOF1", dict(marker="^", ls="-", mfc="black"), "W2, NOF1"),
                             ("w2_bok", "NCS1", dict(marker="^", ls="--", mfc="white"), "W2, NCS1")):
        ys = [max(d5["per"][sig][ch][f"{int(g)}"]["per"], 1e-3) for g in grid]
        b.semilogy(grid, ys, color="black", ms=3.5, label=lab, **st)
    b.set_xlabel(r"$E_b/N_0$ (dB)"); b.set_ylabel("packet error ratio")
    b.set_title("Measured channels (Watermark V1.0)", fontsize=7)
    b.set_ylim(5e-3, 1.5); b.grid(True, which="both", color="0.85", lw=0.4)
    b.legend(loc="lower left")
    fig.savefig(OUT / "fig_underwater.pdf"); fig.savefig(OUT / "fig_underwater.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    fig_reliability(); fig_detectability(); fig_jamming(); fig_underwater()
    print(sorted(p.name for p in OUT.glob("*.pdf")))


def clean_bib():
    """paper_refs.bib = related_work/refs.bib + paper.bib without the provenance 'note' fields
    (they stay in the source files; a paper's reference list should not print them)."""
    import re
    here = Path(__file__).resolve().parent
    txt = (here.parent / "related_work" / "refs.bib").read_text(encoding="utf-8") + "\n" + \
        (here / "paper.bib").read_text(encoding="utf-8")
    out = []
    skipping = False
    for line in txt.splitlines():
        if re.match(r"\s*note\s*=", line):
            skipping = not line.rstrip().endswith(("},", "}"))
            continue
        if skipping:
            skipping = not line.rstrip().endswith(("},", "}"))
            continue
        out.append(line)
    (here / "paper_refs.bib").write_text("\n".join(out) + "\n", encoding="utf-8")


clean_bib()
