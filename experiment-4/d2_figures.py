"""Figures and LaTeX tables for D2 (called by d2_scenarios.py; can be rerun from the saved data):

    uv run python d2_figures.py
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA, FIG, TAB = HERE / "data", HERE / "figures", HERE / "tables"
BCOL = {"janus": "#1F3A5F", "high": "#B35900"}


def display_ir(H, f, over=4):
    """Complex-baseband impulse response for plotting: Hann taper across the band (removes the sinc
    sidelobes of a hard-edged band), zero-padded x over. Time in ms after the first arrival."""
    n = len(H)
    w = np.hanning(n)
    nfft = over * n
    hb = np.fft.ifft(np.fft.ifftshift(np.pad(H * w, ((nfft - n) // 2, (nfft - n) // 2)))) * nfft / np.sum(w)
    fs = over * (f[-1] - f[0]) * n / (n - 1)
    pre = int(0.005 * fs)                     # 5 ms pre-roll: the first arrival's leading tail wraps
    hb = np.roll(hb, pre)                     # circularly to the end of the window; bring it before 0
    return (np.arange(nfft) - pre) / fs * 1e3, hb


def make(out, arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import d2_scenarios as D
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    prof = json.loads((DATA / "woa23_profile.json").read_text())
    pr = out["profile"]
    # ---- profiles
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    ax[0].plot(prof["temperature_c"], prof["depth_m"], "o-", ms=3, color="#B35900")
    ax[0].set_xlabel("temperature (deg C)")
    ax[1].plot(prof["practical_salinity"], prof["depth_m"], "o-", ms=3, color="#2E7D32")
    ax[1].set_xlabel("practical salinity")
    ax[2].plot(pr["sound_speed_ms"], pr["depth_m"], "o-", ms=3, color="#1F3A5F", label="summer (WOA23 Aug + TEOS-10)")
    ax[2].axvline(pr["mean_sound_speed_ms"], color="grey", ls="--", label=f"isovelocity {pr['mean_sound_speed_ms']:.1f} m/s")
    ax[2].set_xlabel("sound speed (m/s)")
    ax[2].legend(fontsize=7)
    ax[0].set_ylabel("depth (m)")
    ax[0].invert_yaxis()
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"August climatology at {prof['lat']:.3f} N, {abs(prof['lon']):.3f} W", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "d2_profiles.pdf")
    plt.close(fig)
    # ---- impulse responses: rows = environment x bottom, columns = range; both bands overlaid
    envs = [("20", "iso"), ("100", "iso"), ("100", "summer")]
    beds = list(out["sediments"])
    rk = out["ranges_km"]
    fig, axes = plt.subplots(len(envs) * len(beds), len(rk), figsize=(13, 13.5), sharey=True)
    for i, ((dep, ssp), sed) in enumerate([(e, b) for e in envs for b in beds]):
        for j, r in enumerate(rk):
            a = axes[i][j]
            t99 = 2.0
            for band in out["bands_hz"]:
                sid = f"D{dep}-{ssp}-{sed}-{r:g}km-{band}"
                t, hb = display_ir(arrays[f"{sid}|H"], arrays[f"{sid}|f"])
                db = 20 * np.log10(np.abs(hb) + 1e-300)
                a.plot(t, db, color=BCOL[band], lw=0.6, label=band)
                e = np.cumsum(np.abs(hb) ** 2)
                t99 = max(t99, float(t[np.searchsorted(e, 0.99 * e[-1])]))
            a.set_xlim(-2, 1.1 * t99)
            a.set_ylim(-150, -30)
            a.grid(alpha=0.3)
            a.tick_params(labelsize=6)
            if i == 0:
                a.set_title(f"{r:g} km", fontsize=9)
            if j == 0:
                a.set_ylabel(f"{dep} m {ssp}\n{sed}\n|h| (dB)", fontsize=7)
            if i == len(envs) * len(beds) - 1:
                a.set_xlabel("delay after first arrival (ms)", fontsize=7)
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "d2_irs.pdf")
    plt.close(fig)
    # ---- noise
    f = np.geomspace(0.1, 100, 400)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    s = out["noise_params"]["s"]
    for w, ls in ((out["noise_params"]["w_cited"], "-"), (out["noise_params"]["w_windy"], "--")):
        tot, comp = D.noise_psd_db(f, s, w)
        ax.semilogx(f, tot, color="black", ls=ls, lw=1.6, label=f"total, s={s}, w={w:g} m/s")
        if w == out["noise_params"]["w_cited"]:
            for (k, v), col in zip(comp.items(), ("#7A7A7A", "#3E6D8E", "#2E7D32", "#B35900")):
                ax.semilogx(f, v, color=col, lw=0.8, label=k)
    for b, (lo, hi) in out["bands_hz"].items():
        ax.axvspan(lo / 1000, hi / 1000, color=BCOL[b], alpha=0.12)
    ax.set_xlabel("frequency (kHz)")
    ax.set_ylabel("dB re 1 uPa^2/Hz")
    ax.set_ylim(0, 110)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "d2_noise.pdf")
    plt.close(fig)
    tables(out)


def tables(out):
    rows = [r"\begin{longtable}{llllrrrrr}", r"\toprule",
            r"Depth & SSP & Bottom & Band & Range & Arrivals & TL & RMS spread & Thorp\\",
            r"(m) & & & & (km) & & (dB) & (ms) & (dB/km)\\", r"\midrule\endhead"]
    for s in out["scenarios"]:
        rows.append(f"{s['depth_m']:g} & {s['ssp']} & {s['bottom']} & {s['band']} & {s['range_km']:g} & "
                    f"{s['n_arrivals']} & {s['tl_db_fc']:.1f} & {s['rms_delay_spread_ms']:.2f} & "
                    f"{s['thorp_db_per_km_fc']:.2f}\\\\")
    rows += [r"\bottomrule", r"\end{longtable}"]
    (TAB / "d2_scenarios.tex").write_text("\n".join(rows) + "\n")
    pr = out["profile"]
    nz = out["noise_psd_db_at_band_centre"]
    mac = dict(dTwoN=len(out["scenarios"]), dTwoThorp=f"{out['thorp_db_per_km_at_11p52khz']:.4f}",
               dTwoCmean=f"{pr['mean_sound_speed_ms']:.1f}", dTwoCmax=f"{max(pr['sound_speed_ms']):.1f}",
               dTwoCmin=f"{min(pr['sound_speed_ms']):.1f}", dTwoLat=f"{pr['lat']:.3f}", dTwoLon=f"{abs(pr['lon']):.3f}",
               dTwoNJanusWzero=f"{nz['janus']['w0']:.1f}", dTwoNJanusWten=f"{nz['janus']['w10']:.1f}",
               dTwoNHighWzero=f"{nz['high']['w0']:.1f}", dTwoNHighWten=f"{nz['high']['w10']:.1f}")
    import d2_scenarios as D
    (jl, jh), (hl, hh) = out["bands_hz"]["janus"], out["bands_hz"]["high"]
    cerr = max(abs(c - pr["mean_sound_speed_ms"]) for c in pr["sound_speed_ms"]) / pr["mean_sound_speed_ms"]
    mac |= dict(dTwoThJlo=f"{D.thorp_db_per_km(jl / 1000):.2f}", dTwoThJhi=f"{D.thorp_db_per_km(jh / 1000):.2f}",
                dTwoThHlo=f"{D.thorp_db_per_km(hl / 1000):.2f}", dTwoThHhi=f"{D.thorp_db_per_km(hh / 1000):.2f}",
                dTwoThHc=f"{D.thorp_db_per_km((hl + hh) / 2000):.2f}", dTwoCerr=f"{100 * cerr:.1f}",
                dTwoAbsErr=f"{cerr * D.thorp_db_per_km(hh / 1000) * 5:.1f}")
    (TAB / "d2_values.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))


if __name__ == "__main__":
    out = json.loads((DATA / "d2_scenarios.json").read_text())
    arrays = dict(np.load(DATA / "d2_channels.npz"))
    make(out, arrays)
