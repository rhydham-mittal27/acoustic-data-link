"""Step 2 of B2: why is the 120 ms chirp never detected in the Experiment 2 room?

    uv run python experiment-2b/sync/diagnose.py

Rebuilds the Experiment 2 recording and passes it through the legacy room channel
one component at a time (reverberation, fading, noise), then measures the page's
normalised cross-correlation (NCC) at the true chirp positions.
Writes data/sync/diagnosis.json and figures/sync_ncc_traces.pdf, figures/sync_ablation.pdf.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_port as cp  # noqa: E402
import port  # noqa: E402
import sifi_ref as ref  # noqa: E402

SR = 48000
EXP = HERE.parent
OUT, FIG = EXP / "data" / "sync", EXP / "figures"
THR = 0.20
NOISE_MIN = 10


def legacy_ir():
    rng = np.random.default_rng(1)
    n_ir = int(0.6 * SR)
    ir = rng.standard_normal(n_ir) * np.exp(-6.9 * np.arange(n_ir) / (0.5 * SR))
    ir[0] = 8.0
    ir /= np.abs(ir).sum() / 4
    return ir


def room(x, h, fade, t):
    """Same steps as the legacy channel(): convolve, restore the original peak, optional fading."""
    peak = np.abs(x).max()
    y = fftconvolve(x, h)[: len(x)]
    y *= peak / np.abs(y).max()
    if fade:
        y *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * t)
    return y


def conditions(clean):
    t = np.arange(len(clean)) / SR
    ir = legacy_ir()
    noise = 0.02 * np.random.default_rng(0).standard_normal(len(clean))   # channel() noise, seed 0
    d = np.zeros(1)
    d[0] = ir[0]
    return {
        "clean": clean,
        "noise only": clean + noise,
        "reverb only": room(clean, ir, False, t),
        "reverb + fading": room(clean, ir, True, t),
        "reverb + fading + noise (= Exp. 2 room)": np.clip(room(clean, ir, True, t) + noise, -1, 1),
        "direct path + fading + noise": np.clip(room(clean, d, True, t) + noise, -1, 1),
    }


def at_chirps(rx, y, plan):
    vals, offs, num, en = [], [], [], []
    for p in plan:
        s = int(round(p["start"] * SR))
        seg = y[s - 4096: s - 4096 + port.HOP + rx.M]
        v = rx.ncc_block(seg)
        k = int(np.argmax(v))
        vals.append(float(v[k]))
        offs.append(k - 4096)
        w = seg[4096:4096 + rx.M].astype(np.float64)
        num.append(float(np.dot(w, rx.tpl) / np.sqrt(rx.tplE)))     # matched-filter output at true start
        en.append(float(np.sqrt(np.sum(w ** 2))))                    # sqrt(window energy)
    return np.array(vals), np.array(offs), np.array(num), np.array(en)


def main() -> None:
    clean, plan = ref.build_recording(ref.SPEEDS, ref.MESSAGES)
    conds = {k: v.astype(np.float32) for k, v in conditions(clean.astype(np.float64)).items()}
    saved_room = cp.read_wav(ref.WAVS / "room.wav")
    rx = port.Receiver()
    res = dict(threshold=THR, recreated_room_max_abs_diff_vs_saved_wav=float(
        np.abs(conds["reverb + fading + noise (= Exp. 2 room)"] - saved_room).max()), ablation={})
    for name, y in conds.items():
        v, o, num, en = at_chirps(rx, y, plan)
        res["ablation"][name] = dict(ncc_median=float(np.median(v)), ncc_min=float(v.min()), ncc_max=float(v.max()),
                                     above_threshold=int((v > THR).sum()), n=len(v),
                                     peak_offset_samples_median_abs=float(np.median(np.abs(o))),
                                     peak_offset_samples_max_abs=int(np.max(np.abs(o))),
                                     matched_filter_at_start_median=float(np.median(num)),
                                     sqrt_window_energy_median=float(np.median(en)))
    # block maxima of the page detector: at chirps vs elsewhere, and in pure noise
    rxr = port.Receiver(trace=True, thr=9.0)
    rxr.run(saved_room)
    b = np.array(rxr.blocks)
    pos, val = b[:, 0] + b[:, 1], b[:, 2]
    starts = np.array([p["start"] for p in plan]) * SR
    near = np.array([np.min(np.abs(starts - q)) < 0.002 * SR for q in pos])
    noise = (0.02 * np.random.default_rng(5).standard_normal(NOISE_MIN * 60 * SR)).astype(np.float32)
    rxn = port.Receiver(trace=True, thr=9.0)
    rxn.run(noise)
    vn = np.array(rxn.blocks)[:, 2]
    res["block_maxima"] = dict(
        room_at_chirps=dict(n=int(near.sum()), max=float(val[near].max()) if near.any() else None),
        room_elsewhere=dict(n=int((~near).sum()), max=float(val[~near].max()),
                            p99=float(np.percentile(val[~near], 99))),
        white_noise=dict(minutes=NOISE_MIN, sigma=0.02, n=len(vn), max=float(vn.max()), median=float(np.median(vn))))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnosis.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    # --- traces around the first chirp: NCC, matched filter, window energy ---
    s0 = int(round(plan[0]["start"] * SR))
    a0 = s0 - 4096
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6), sharex=True)
    for name, col in [("reverb only", "#9A9A9A"), ("noise only", "#3E6D8E"),
                      ("reverb + fading + noise (= Exp. 2 room)", "#B35900")]:
        y = conds[name]
        seg = y[a0: a0 + port.HOP + rx.M]
        v = rx.ncc_block(seg)
        tms = (np.arange(port.HOP) - 4096) / SR * 1000
        x = np.zeros(rx.NF)
        x[: len(seg)] = seg
        corr = np.fft.ifft(np.fft.fft(x) * np.conj(rx.tplF)).real[: port.HOP] / np.sqrt(rx.tplE)
        c2 = np.concatenate([[0.0], np.cumsum(seg.astype(np.float64) ** 2)])
        ew = np.sqrt(c2[rx.M: rx.M + port.HOP] - c2[: port.HOP])
        axes[0].plot(tms, v, color=col, lw=0.8, label=name)
        axes[1].plot(tms, corr, color=col, lw=0.8)
        axes[2].plot(tms, ew, color=col, lw=0.8)
    axes[0].axhline(THR, color="k", ls="--", lw=0.8, label="page threshold 0.20")
    axes[0].set_ylabel("NCC (page statistic)", fontsize=8)
    axes[1].set_ylabel("matched filter\n(numerator)", fontsize=8)
    axes[2].set_ylabel("sqrt(window energy)\n(denominator)", fontsize=8)
    axes[2].set_xlabel("lag relative to true chirp start (ms)", fontsize=8)
    axes[0].legend(fontsize=7, loc="upper right")
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "sync_ncc_traces.pdf")
    plt.close(fig)
    # --- ablation: NCC at the 32 chirps per condition ---
    fig, ax = plt.subplots(figsize=(7.5, 3))
    names = list(conds)
    for i, name in enumerate(names):
        v, *_ = at_chirps(rx, conds[name], plan)
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=8,
                   color="#B35900" if "Exp. 2" in name else "#3E6D8E")
    ax.axhline(THR, color="k", ls="--", lw=0.8)
    ax.axhline(res["block_maxima"]["white_noise"]["max"], color="#7A7A7A", ls=":", lw=0.8)
    ax.text(1.5, THR + 0.02, "page threshold 0.20", fontsize=7)
    ax.text(1.5, res["block_maxima"]["white_noise"]["max"] - 0.06,
            f"largest block value in {NOISE_MIN} min of noise", fontsize=7, color="#7A7A7A")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" (= Exp. 2 room)", "\n(= Exp. 2 room)").replace(" + ", "\n+ ", 1)
                        for n in names], fontsize=6.5)
    ax.set_ylabel("NCC at true chirp start", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "sync_ablation.pdf")
    plt.close(fig)
    print(json.dumps(res["ablation"], indent=0)[:1500])
    print(res["block_maxima"])


if __name__ == "__main__":
    main()
