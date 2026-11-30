"""C5 acceptance: compare the real results with a simulation of a matching room.

    uv run python experiment-3/c5/simulate_room.py

For every decoded placement (data/c5/results/d*_*.json):
  * shoebox of the tape-measured room (data/c5/log.json), absorption set so that Sabine's T60
    equals the T60 measured from the 1 m sweep (data/c5/device_response.json), image-source
    model (pyroomacoustics, seeded), speaker and phone at the logged positions;
  * the measured speaker+microphone response applied (B1 channels.device);
  * the same 150 frames (manifest bits) sent through it, with white noise at the in-band SNR
    measured in that recording, block by block;
  * frame error rates real vs simulated, with Wilson 95% intervals; plus T60/DRR of the
    simulated 1 m response against the measured one.
Output: data/c5/sim_compare.json, figures/c5_real_vs_sim.pdf.
The mismatch is the point of this step; it is discussed in the C5 report.
"""
from __future__ import annotations

import json
from math import sqrt

import numpy as np
from scipy.signal import fftconvolve

from common import DATA, EXP3, FS, MANIFEST, WAVEFORMS, band_power, make_modem, provenance

SEED = 55


def wilson(k, n):
    from sifi_eval.harness import wilson as w
    return w(k, n)


def room_ir(dims, src, mic, t60):
    import pyroomacoustics as pra
    pra.random.seed(SEED)
    e_abs, max_order = pra.inverse_sabine(t60, dims)
    room = pra.ShoeBox(dims, fs=FS, materials=pra.Material(e_abs), max_order=max_order)
    room.add_source(src)
    room.add_microphone(mic)
    room.compute_rir()
    h = np.asarray(room.rir[0][0], dtype=np.float64)
    return h / np.sqrt(np.sum(h ** 2))


def simulate_placement(res, log, dev, man, rng):
    from channels import device, metrics
    sess = log["sessions"][res["recording"].rsplit(".", 1)[0]]
    r = log["room"]
    dims = [r["length_m"], r["width_m"], r["height_m"]]
    h = room_ir(dims, sess["speaker_xyz"], sess["phone_xyz"], dev["t60_s"])
    fir = device.fir_from_response(dev["freqs_hz"], dev["mag_db"])
    out = dict(t60_sim_s=float(metrics.t60_s(h, FS)), drr_sim_db=float(metrics.drr_db(h, FS)), blocks={})
    for n in WAVEFORMS:
        m = make_modem(n)
        snr = res["blocks"][n]["snr_occupied_db"]
        exact = erased = 0
        frs = [f for f in man["frames"] if f["waveform"] == n]
        for f in frs:
            bits = np.frombuffer(f["bits"].encode(), dtype=np.uint8) - ord("0")
            tx = np.asarray(m.encode(bits), dtype=np.float64)
            x = np.concatenate([np.zeros(int(0.3 * FS)), tx, np.zeros(int(0.5 * FS))])
            y = device.apply(fftconvolve(x, h)[: len(x) + len(h)], fir)
            d0 = int(0.3 * FS) + int(np.argmax(np.abs(h)))
            ps = band_power(y[d0:d0 + len(tx)], m.band_hz)
            B = m.band_hz[1] - m.band_hz[0]
            sigma = sqrt(ps / 10 ** (snr / 10) * FS / (2 * B))
            dec = m.decode(y + sigma * rng.standard_normal(len(y)))
            ok = dec is not None and int(np.sum(np.asarray(dec) != bits)) == 0
            exact += ok
            erased += dec is None
        k = len(frs)
        real = res["blocks"][n]
        out["blocks"][n] = dict(snr_db=snr, real_fer=real["fer"], real_ci95=real["fer_ci95"],
                                sim_fer=1 - exact / k, sim_ci95=wilson(k - exact, k), sim_erasures=erased, n=k)
    return out


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, n in zip(axes, WAVEFORMS):
        labs = [r["placement"] for r in rows]
        x = np.arange(len(rows))
        for dx, key, col, lab in ((-0.18, "real", "#1F3A5F", "real"), (0.18, "sim", "#B35900", "simulated")):
            v = [r["sim"]["blocks"][n][f"{key}_fer"] for r in rows]
            ci = [r["sim"]["blocks"][n][f"{key}_ci95"] for r in rows]
            ax.bar(x + dx, v, 0.34, color=col, label=lab,
                   yerr=[[max(0, a - c[0]) for a, c in zip(v, ci)], [max(0, c[1] - a) for a, c in zip(v, ci)]],
                   capsize=2)
        ax.set_xticks(x, labs, fontsize=7)
        ax.set_title(n, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("frame error rate")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    need = [DATA / "log.json", DATA / "device_response.json", MANIFEST]
    missing = [p.name for p in need if not p.exists()]
    results = sorted((DATA / "results").glob("d*_*.json")) if (DATA / "results").exists() else []
    if missing or not results:
        print("missing:", ", ".join(missing + ([] if results else ["results/d*_*.json (run decode.py)"])))
        return
    log = json.loads((DATA / "log.json").read_text())
    dev = json.loads((DATA / "device_response.json").read_text())
    man = json.loads(MANIFEST.read_text())
    rng = np.random.default_rng(SEED)
    rows = []
    for p in results:
        res = json.loads(p.read_text())
        sim = simulate_placement(res, log, dev, man, rng)
        rows.append(dict(placement=p.stem, distance_m=res["distance_m"], position=res["position"], sim=sim))
        print(p.stem, "  ".join(f"{n}: real {100 * b['real_fer']:.0f}% sim {100 * b['sim_fer']:.0f}%"
                                for n, b in sim["blocks"].items()))
    out = dict(seed=SEED, measured_t60_s=dev["t60_s"], measured_drr_db=dev["drr_db"], placements=rows,
               provenance=provenance())
    (DATA / "sim_compare.json").write_text(json.dumps(out, indent=1))
    (EXP3 / "figures").mkdir(exist_ok=True)
    figure(rows, EXP3 / "figures" / "c5_real_vs_sim.pdf")


if __name__ == "__main__":
    main()
