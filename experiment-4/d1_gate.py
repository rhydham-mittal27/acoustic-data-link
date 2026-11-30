"""D1 toolchain gate: run Bellhop (aubellhop 0.2.1, pre-compiled bellhop.exe) and check it.

    uv run python get_runtime.py      # once: GNU Fortran runtime DLLs into runtime/
    uv run python d1_gate.py          # from experiment-4/

The case is aubellhop's own example (aubellhop.demo): isovelocity water 1500 m/s, depth 25 m, a fluid
seabed (1600 m/s, 1600 kg/m^3), source 5 m deep, receiver 10 m deep at 1000 m, 25 kHz.
For an isovelocity layer between a pressure-release surface and a fluid half-space the method of
images is exact for the ray paths: an arrival with n_s surface and n_b bottom bounces comes from an
image source at depth 2kD +/- z_s, travels L = sqrt(r^2 + (z_r - z_img)^2), arrives at t = L / c, with
|p| = (1/L) |R_b(theta)|^n_b (|R_surface| = 1), where R_b is the Rayleigh coefficient of the
fluid-fluid interface at the path's grazing angle theta.
Bellhop (Gaussian beams) is compared with this arrival by arrival: delay and magnitude.
Outputs: data/d1_arrivals.json, figures/d1_arrivals.pdf.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import pathlib
import sys

import numpy as np

import bh

HERE = pathlib.Path(__file__).resolve().parent
ENV = dict(name="bellhop demo environment", frequency=25000, bottom_depth=25, soundspeed=1500, source_depth=5,
           receiver_depth=10, receiver_range=1000, bottom_soundspeed=1600, bottom_density=1600)   # = aubellhop.demo()
RHO_W = 1000.0          # aubellhop default water density (kg/m^3); seabed density ratio m = 1600 / 1000
FS_IR = 96000


def complex_speed(c2, alpha_db_per_m_khz, f_hz):
    """Seabed absorption as a complex sound speed (Acoustics Toolbox convention, CRCI).
    dB/(m kHz) -> dB/wavelength: alpha_lambda = alpha * f_kHz * lambda = alpha * c2 / 1000;
    loss tangent delta = alpha_lambda / (40 pi log10 e); c = c2 / (1 + i delta)."""
    alpha_lambda = alpha_db_per_m_khz * c2 / 1000.0
    delta = alpha_lambda / (40 * np.pi * np.log10(np.e))
    return c2 / (1 + 1j * delta)


def rayleigh(theta_g, c1, c2, m):
    """Plane-wave reflection coefficient, fluid-fluid, grazing angle theta_g (rad); c2 may be complex."""
    n = c1 / c2
    cos_i = np.sin(theta_g)                         # incidence angle measured from the normal
    sin2_i = np.cos(theta_g) ** 2
    root = np.sqrt(complex(n * n - sin2_i))
    if root.imag < 0:                               # decaying (not growing) wave in the seabed
        root = -root
    return (m * cos_i - root) / (m * cos_i + root)


def bottom_absorption(env_file: pathlib.Path) -> float:
    """BOT_Absorp as written by aubellhop into the Bellhop .env file (aubellhop default: 0.1)."""
    for line in env_file.read_text(errors="replace").splitlines():
        if "BOT_SoundSpeed" in line:
            return float(line.split()[4])
    raise ValueError("bottom line not found in " + str(env_file))


def images(zs, zr, r, D, c, c2, m, kmax=12):
    out = []
    for k in range(-kmax, kmax + 1):
        for fam, z in (("+", 2 * k * D + zs), ("-", 2 * k * D - zs)):
            if fam == "+":
                ns, nb = abs(k), abs(k)
            else:
                ns, nb = (k - 1, k) if k >= 1 else (abs(k) + 1, abs(k))
            dz = zr - z
            L = float(np.hypot(r, dz))
            th = float(np.arctan2(abs(dz), r))
            Rb = rayleigh(th, c, c2, m) if nb else 1.0
            out.append(dict(ns=ns, nb=nb, L=L, t=L / c, grazing_deg=np.degrees(th),
                            mag=float(abs(Rb) ** nb / L)))
    return out


def main():
    env = bh.aubellhop.Environment(**ENV)
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    # Bellhop's Fortran reads the file name with a short buffer: keep the path short and relative
    arr = bh.aubellhop.compute_arrivals(env, fname_base="work/d1", overwrite=True, debug=True)  # keep .env/.prt
    arr = arr.sort_values("time_of_arrival").reset_index(drop=True)
    ir = bh.aubellhop.arrivals_to_impulse_response(arr, fs=FS_IR)
    alpha = bottom_absorption(work / "d1.env")
    c2 = complex_speed(ENV["bottom_soundspeed"], alpha, ENV["frequency"])
    img = images(ENV["source_depth"], ENV["receiver_depth"], ENV["receiver_range"], ENV["bottom_depth"],
                 ENV["soundspeed"], c2, ENV["bottom_density"] / RHO_W)
    img_lossless = images(ENV["source_depth"], ENV["receiver_depth"], ENV["receiver_range"], ENV["bottom_depth"],
                          ENV["soundspeed"], ENV["bottom_soundspeed"], ENV["bottom_density"] / RHO_W)
    rows, groups = [], {}
    for _, a in arr.iterrows():
        ns, nb = int(np.real(a["surface_bounces"])), int(np.real(a["bottom_bounces"]))
        t = float(np.real(a["time_of_arrival"]))
        idx = min((i for i, q in enumerate(img) if q["ns"] == ns and q["nb"] == nb), key=lambda i: abs(img[i]["t"] - t))
        q, q0 = img[idx], img_lossless[idx]
        amp = complex(a["arrival_amplitude"])
        groups.setdefault(idx, []).append(amp)
        rows.append(dict(ns=ns, nb=nb, image=idx, angle_of_departure_deg=float(np.real(a["angle_of_departure"])),
                         t_bellhop=t, t_images=q["t"], dt_us=(t - q["t"]) * 1e6,
                         mag_bellhop=abs(amp), mag_images=q["mag"], mag_ratio_db=20 * np.log10(abs(amp) / q["mag"]),
                         mag_ratio_lossless_db=20 * np.log10(abs(amp) / q0["mag"]), grazing_deg=q["grazing_deg"]))
    # Near the critical angle Bellhop can list one eigenray as two entries (neighbouring beams):
    # their complex amplitudes are summed per image path before comparing.
    merged = [dict(image=i, entries=len(v), ns=img[i]["ns"], nb=img[i]["nb"], grazing_deg=img[i]["grazing_deg"],
                   mag_ratio_db=float(20 * np.log10(abs(sum(v)) / img[i]["mag"]))) for i, v in sorted(groups.items())]
    crit = float(np.degrees(np.arccos(ENV["soundspeed"] / ENV["bottom_soundspeed"])))
    dt = np.array([r["dt_us"] for r in rows])
    dm = np.array([r["mag_ratio_db"] for r in rows])
    far = np.array([abs(r["grazing_deg"] - crit) > 2.0 for r in rows])     # away from the critical angle
    exe = bh.EXE.read_bytes()
    out = dict(environment=ENV, water_density=RHO_W, bottom_absorption_db_per_m_khz=alpha,
               critical_grazing_angle_deg=crit, n_arrivals=len(rows), arrivals=rows,
               max_abs_delay_error_us=float(np.max(np.abs(dt))), max_abs_magnitude_error_db=float(np.max(np.abs(dm))),
               median_abs_magnitude_error_db=float(np.median(np.abs(dm))),
               away_from_critical=dict(n=int(far.sum()), max_abs_magnitude_error_db=float(np.max(np.abs(dm[far])))),
               near_critical=dict(n=int((~far).sum()), max_abs_magnitude_error_db=float(np.max(np.abs(dm[~far])))),
               merged_per_path=dict(n_paths=len(merged), split_paths=sum(m["entries"] > 1 for m in merged),
                                    max_abs_magnitude_error_db=float(max(abs(m["mag_ratio_db"]) for m in merged)),
                                    paths=merged),
               impulse_response=dict(fs=FS_IR, n=int(len(ir)), peak=float(np.max(np.abs(ir)))),
               versions=dict(python=sys.version.split()[0], aubellhop=md.version("aubellhop"),
                             numpy=md.version("numpy"), pandas=md.version("pandas")),
               bellhop_exe_sha256=hashlib.sha256(exe).hexdigest(), bellhop_exe_bytes=len(exe))
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "d1_arrivals.json").write_text(json.dumps(out, indent=1))
    figure(rows, ir, merged, crit)
    lossless_far = max(abs(r["mag_ratio_lossless_db"]) for r, f in zip(rows, far) if f)
    (HERE / "tables").mkdir(exist_ok=True)
    mac = dict(dOneNarr=len(rows), dOnePaths=len(merged), dOneSplit=out["merged_per_path"]["split_paths"],
               dOneDelayErr=f"{out['max_abs_delay_error_us']:.2f}",
               dOneMagErr=f"{out['merged_per_path']['max_abs_magnitude_error_db']:.3f}",
               dOneMagErrFar=f"{out['away_from_critical']['max_abs_magnitude_error_db']:.3f}",
               dOneNfar=out["away_from_critical"]["n"],
               dOneMagErrRaw=f"{out['max_abs_magnitude_error_db']:.1f}",
               dOneLossless=f"{lossless_far:.1f}", dOneAbsorp=f"{alpha:g}", dOneCrit=f"{crit:.1f}",
               dOneExeSha=out["bellhop_exe_sha256"][:16], dOneExeMB=f"{len(exe) / 1e6:.1f}")
    (HERE / "tables" / "d1_values.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print(f"{len(rows)} arrivals, {len(merged)} paths; delay error max {out['max_abs_delay_error_us']:.3f} us; "
          f"magnitude error per path max {out['merged_per_path']['max_abs_magnitude_error_db']:.3f} dB")


def figure(rows, ir, merged, crit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    t0 = min(r["t_bellhop"] for r in rows)
    tb = [(r["t_bellhop"] - t0) * 1e3 for r in rows]
    ti = [(r["t_images"] - t0) * 1e3 for r in rows]
    ax[0].stem(tb, [r["mag_bellhop"] for r in rows], linefmt="C0-", markerfmt="C0o", basefmt=" ", label="Bellhop")
    ax[0].plot(ti, [r["mag_images"] for r in rows], "x", color="C3", ms=7, label="image method (exact)")
    ax[0].set_xlabel("delay after first arrival (ms)")
    ax[0].set_ylabel("|amplitude| (re 1 m)")
    ax[0].set_title("arrivals", fontsize=9)
    ax[0].legend(fontsize=7)
    t = np.arange(len(ir)) / FS_IR * 1e3
    ax[1].plot(t, np.abs(ir), color="C0", lw=0.8)
    ax[1].set_xlabel("time (ms, relative)")
    ax[1].set_ylabel("|h(t)|")
    ax[1].set_title(f"impulse response (fs = {FS_IR // 1000} kHz)", fontsize=9)
    ax[2].plot([m["grazing_deg"] for m in merged], [m["mag_ratio_db"] for m in merged], "o", ms=4,
               label="magnitude per path (dB)")
    ax[2].plot([r["grazing_deg"] for r in rows], [r["dt_us"] for r in rows], "s", ms=3, label="delay (us)")
    sp = [m for m in merged if m["entries"] > 1]
    if sp:
        ax[2].plot([m["grazing_deg"] for m in sp], [m["mag_ratio_db"] for m in sp], "o", ms=8, mfc="none",
                   color="C3", label="path listed twice by Bellhop (summed)")
    ax[2].axvline(crit, color="grey", ls="--", lw=0.8)
    ax[2].text(crit, 0.075, " critical angle", fontsize=7, color="grey")
    ax[2].axhline(0, color="grey", lw=0.6)
    ax[2].set_ylim(-0.1, 0.1)
    ax[2].set_xlabel("grazing angle at the seabed (deg)")
    ax[2].set_title("Bellhop minus image method", fontsize=9)
    ax[2].legend(fontsize=6, loc="lower left")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "d1_arrivals.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
