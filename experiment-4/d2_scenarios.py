"""D2: shallow-water scenarios and their channels (Bellhop arrivals + Thorp absorption + Wenz-type noise).

    uv run python d2_scenarios.py              # from experiment-4/ (needs runtime/, see get_runtime.py)

Every physical parameter is taken from a source opened while writing this (keys used in toolchain/
d2_report.tex):
  [WOA23-T] Locarnini et al. (2023), World Ocean Atlas 2023 Vol. 1: Temperature, NOAA Atlas NESDIS 89,
            doi:10.25923/54bh-1613 -- August climatology, in-situ temperature, 0.25 deg grid.
  [WOA23-S] Reagan et al. (2023), World Ocean Atlas 2023 Vol. 2: Salinity, NOAA Atlas NESDIS 90,
            doi:10.25923/70qt-9574 -- August practical salinity, same grid.
  [TEOS-10] IOC, SCOR and IAPSO (2010), TEOS-10 Manual, Manuals and Guides No. 56; implemented by
            gsw 3.6.23 (sound_speed, SA_from_SP, CT_from_t, p_from_z).
  [Snellen] M. Snellen, TU Delft OpenCourseWare reader, chapter 4 "Seafloor mapping - modelling -
            interaction of sound with the seafloor", Table 1 (geo-acoustic parameters of
            unconsolidated sediments): fine sand and clay rows.
  [Lucani]  D. E. Lucani, M. Stojanovic, M. Medard, arXiv:0801.0426 (2008): Thorp's formula Eq. (2);
            ambient noise Eqs. (4)-(8) (from Stojanovic, Proc. WUWnet'06, pp. 41-47); s = 0.5 and
            w = 0 m/s as in its Fig. 2.
  [JANUS]   band 9.44-13.6 kHz (prompt library fact sheet; Potter et al.).
Design choices (not physical parameters): the higher band (same 4.16 kHz width, centred at 25 kHz),
source and receiver at mid-depth, the 20 m and 100 m depths, w = 10 m/s as a windy case.
Time variation: none -- STATIC channel (stated limitation).
Outputs: data/d2_scenarios.json, data/d2_channels.npz, data/woa23_profile.json, tables/d2_*.tex,
figures/d2_profiles.pdf, figures/d2_irs.pdf, figures/d2_noise.pdf.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import pathlib
import re
import sys
import urllib.request

import numpy as np

import bh

HERE = pathlib.Path(__file__).resolve().parent
DATA, FIG, TAB = HERE / "data", HERE / "figures", HERE / "tables"

# ---------------------------------------------------------------- cited parameters
WOA_CELL = dict(lat_i=518, lon_i=430)            # 39.625 N, 72.375 W, New Jersey shelf; data to 100 m
WOA_URL = "https://www.ncei.noaa.gov/thredds-ocean/dodsC/woa23/DATA/{v}/netcdf/decav/0.25/woa23_decav_{c}08_04.nc"
SEDIMENTS = {   # [Snellen] Table 1: density g/cm^3, compressional speed m/s, attenuation dB/wavelength
    "sand": dict(row="Fine sand", density=1.95, speed=1725.0, atten_db_per_wl=0.80),
    "mud": dict(row="Clay", density=1.2, speed=1470.0, atten_db_per_wl=0.08),
}
BANDS = {"janus": (9440.0, 13600.0), "high": (22920.0, 27080.0)}   # [JANUS]; high: design (same width)
RANGES_KM = [0.5, 1.0, 2.0, 5.0]
DEPTHS = [20.0, 100.0]
NOISE = dict(s=0.5, w_cited=0.0, w_windy=10.0)                    # [Lucani] Fig. 2: s = 0.5, w = 0
NF = 512                                                          # frequency points per band (IR synthesis)


from uwphys import noise_psd_db, thorp_db_per_km  # noqa: E402  [Lucani] Eq. (2) and Eqs. (4)-(8)


# ---------------------------------------------------------------- sound-speed profile
def _opendap(v, c, query):
    txt = urllib.request.urlopen(WOA_URL.format(v=v, c=c) + ".ascii?" + query, timeout=120).read().decode()
    return txt


def woa_profile():
    cache = DATA / "woa23_profile.json"
    if cache.exists():
        return json.loads(cache.read_text())
    i, j = WOA_CELL["lat_i"], WOA_CELL["lon_i"]

    def column(v, c, name):
        txt = _opendap(v, c, f"{name}[0][0:1:20][{i}][{j}]")
        vals = {}
        for line in txt.splitlines():
            m = re.match(r"\[0\]\[(\d+)\]\[0\], (\S+)", line)
            if m:
                vals[int(m.group(1))] = float(m.group(2))
        return [vals[k] for k in range(21)]
    depth_txt = _opendap("temperature", "t", "depth[0:1:20]").strip().splitlines()[-1]
    depth = [float(x) for x in depth_txt.split(",")]
    lat = float(_opendap("temperature", "t", f"lat[{i}]").strip().splitlines()[-1])
    lon = float(_opendap("temperature", "t", f"lon[{j}]").strip().splitlines()[-1])
    t = column("temperature", "t", "t_an")
    sp = column("salinity", "s", "s_an")
    if any(v > 1e30 for v in t + sp):
        raise SystemExit("fill values inside 0-100 m: wrong cell")
    out = dict(lat=lat, lon=lon, month="August", depth_m=depth, temperature_c=t, practical_salinity=sp,
               source_temperature=WOA_URL.format(v="temperature", c="t"),
               source_salinity=WOA_URL.format(v="salinity", c="s"),
               variables="t_an (in-situ sea_water_temperature), s_an (sea_water_practical_salinity)")
    DATA.mkdir(exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def sound_speed(prof):
    """[TEOS-10] via gsw: practical salinity + in-situ temperature -> sound speed."""
    import gsw
    z = np.array(prof["depth_m"])
    p = gsw.p_from_z(-z, prof["lat"])
    sa = gsw.SA_from_SP(np.array(prof["practical_salinity"]), p, prof["lon"], prof["lat"])
    ct = gsw.CT_from_t(sa, np.array(prof["temperature_c"]), p)
    return z, np.asarray(gsw.sound_speed(sa, ct, p), dtype=float)


# ---------------------------------------------------------------- Bellhop
def bellhop_env(depth, ssp, sediment, rng_km, fc):
    sd = SEDIMENTS[sediment]
    kw = dict(name=f"d2 {depth:g}m {sediment} {rng_km:g}km", frequency=fc, bottom_depth=depth,
              soundspeed=ssp, soundspeed_interp="pchip" if not np.isscalar(ssp) else "linear",
              source_depth=depth / 2, receiver_depth=depth / 2, receiver_range=rng_km * 1000.0,
              bottom_soundspeed=sd["speed"], bottom_density=sd["density"] * 1000.0,
              bottom_attenuation=sd["atten_db_per_wl"], attenuation_units="dB per wavelength",
              volume_attenuation="none")          # Thorp is applied afterwards, per path and frequency
    return bh.aubellhop.Environment(**kw)


def check_env_file(path, sediment):
    """Assert the seabed line Bellhop actually read (aubellhop has a silent default otherwise, D1)."""
    sd = SEDIMENTS[sediment]
    lines = path.read_text(errors="replace").splitlines()
    units = next(l for l in lines if "SSP parameters" in l)
    bot = next(l for l in lines if "BOT_SoundSpeed" in l).split()
    assert units.split("'")[1][2] == "W", f"attenuation units not dB/wavelength: {units}"
    assert abs(float(bot[1]) - sd["speed"]) < 1e-6 and abs(float(bot[3]) - sd["density"]) < 1e-6, bot
    assert abs(float(bot[4]) - sd["atten_db_per_wl"]) < 1e-9, f"seabed attenuation written as {bot[4]}"
    return " ".join(bot[:5])


def run_scenario(depth, ssp_name, ssp, cmean, sediment, rng_km, band):
    f1, f2 = BANDS[band]
    fc = (f1 + f2) / 2
    env = bellhop_env(depth, ssp, sediment, rng_km, fc)
    arr = bh.aubellhop.compute_arrivals(env, fname_base="work/d2", overwrite=True, debug=True)
    seabed = check_env_file(HERE / "work" / "d2.env", sediment)
    tau = np.real(arr["time_of_arrival"].to_numpy()).astype(float)
    amp = arr["arrival_amplitude"].to_numpy().astype(complex)
    L = tau * cmean                                     # path length (mean sound speed: see report)
    # frequency grid fine enough that the time window 1/df covers every arrival (no wrap-around)
    span = float(tau.max() - tau.min())
    nf = int(2 ** np.ceil(np.log2(max(NF, 1.25 * (span + 0.02) * (f2 - f1)))))
    f = np.linspace(f1, f2, nf)
    absorb = 10 ** (-thorp_db_per_km(f[None, :] / 1000) * (L[:, None] / 1000) / 20)
    t0 = tau.min()
    H = np.sum(amp[:, None] * absorb * np.exp(-2j * np.pi * f[None, :] * (tau[:, None] - t0)), axis=0)
    a_fc = amp * 10 ** (-thorp_db_per_km(fc / 1000) * (L / 1000) / 20)
    p = np.abs(a_fc) ** 2
    rel = tau - t0
    mean_d = np.sum(p * rel) / np.sum(p)
    rms = float(np.sqrt(np.sum(p * (rel - mean_d) ** 2) / np.sum(p)))
    # complex-baseband impulse response from H(f), oversampled x4 by zero padding
    nfft = 4 * nf
    hb = np.fft.ifft(np.fft.ifftshift(np.pad(H, ((nfft - nf) // 2, (nfft - nf) // 2)))) * nfft / nf
    fs_bb = 4 * (f2 - f1) * nf / (nf - 1)
    return dict(n_arrivals=int(len(tau)), first_arrival_s=float(t0), rms_delay_spread_ms=rms * 1e3,
                max_delay_ms=float(rel.max() * 1e3), tl_db_fc=float(-10 * np.log10(np.sum(p))),
                thorp_db_per_km_fc=float(thorp_db_per_km(fc / 1000)), seabed_line=seabed), \
        dict(tau=tau, amp=amp, L=L, f=f, H=H, h_bb=hb, fs_bb=fs_bb)


# ---------------------------------------------------------------- main
def main():
    for d in (DATA, FIG, TAB, HERE / "work"):
        d.mkdir(exist_ok=True)
    prof = woa_profile()
    z, c = sound_speed(prof)
    cmean = float(np.trapezoid(c, z) / (z[-1] - z[0]))
    summer = np.column_stack([z, c])
    envs = [(20.0, "iso", cmean), (100.0, "iso", cmean), (100.0, "summer", summer)]
    rows, arrays = [], {}
    for depth, ssp_name, ssp in envs:
        for sed in SEDIMENTS:
            for rkm in RANGES_KM:
                for band in BANDS:
                    sid = f"D{depth:g}-{ssp_name}-{sed}-{rkm:g}km-{band}"
                    res, arr = run_scenario(depth, ssp_name, ssp, cmean, sed, rkm, band)
                    rows.append(dict(id=sid, depth_m=depth, ssp=ssp_name, bottom=sed, range_km=rkm, band=band,
                                     band_hz=BANDS[band]) | res)
                    for k, v in arr.items():
                        arrays[f"{sid}|{k}"] = v
                    print(f"{sid:32s} arrivals {res['n_arrivals']:4d}  TL {res['tl_db_fc']:6.1f} dB  "
                          f"rms spread {res['rms_delay_spread_ms']:6.2f} ms")
    th = float(thorp_db_per_km(11.52))
    nz = {b: {lab: float(noise_psd_db(np.mean(BANDS[b]) / 1000, NOISE["s"], w)[0]) for lab, w in
              (("w0", NOISE["w_cited"]), ("w10", NOISE["w_windy"]))} for b in BANDS}
    out = dict(profile=dict(lat=prof["lat"], lon=prof["lon"], depth_m=z.tolist(), sound_speed_ms=c.tolist(),
                            mean_sound_speed_ms=cmean),
               sediments=SEDIMENTS, bands_hz=BANDS, ranges_km=RANGES_KM, noise_params=NOISE,
               noise_psd_db_at_band_centre=nz, thorp_db_per_km_at_11p52khz=th, time_variation="static channel",
               scenarios=rows,
               versions=dict(python=sys.version.split()[0], aubellhop=md.version("aubellhop"),
                             gsw=md.version("gsw"), numpy=md.version("numpy")))
    (DATA / "d2_scenarios.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(DATA / "d2_channels.npz", **arrays)
    print(f"\nThorp at 11.52 kHz: {th:.6f} dB/km")
    import d2_figures
    d2_figures.make(out, arrays)


if __name__ == "__main__":
    main()
