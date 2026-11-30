"""Numbers for experiment-3/design.tex (prompt C1). Arithmetic from the design formulas plus one
Monte-Carlo check of the DSSS processing gain. No modem is implemented here.

    uv run python experiment-3/design_numbers.py      -> experiment-3/design_numbers.json
"""
from __future__ import annotations

import json
from math import erfc, exp, log, log10, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.signal import max_len_seq

HERE = Path(__file__).resolve().parent
TARGET_BER = 1e-3


def q(x):
    return 0.5 * erfc(x / sqrt(2))


def db(x):
    return 10 * log10(x)


def ebn0_bpsk(p):            # coherent antipodal: Pb = Q(sqrt(2 Eb/N0))
    return db(brentq(lambda g: q(sqrt(2 * g)) - p, 1e-3, 100))


def ebn0_dbpsk(p):           # differentially coherent: Pb = 1/2 exp(-Eb/N0)
    return db(log(1 / (2 * p)))


def ebn0_ncfsk(p):           # noncoherent binary orthogonal (BOK): Pb = 1/2 exp(-Eb/(2 N0))
    return db(2 * log(1 / (2 * p)))


def gp_monte_carlo(n_code=127, n_bits=4000, chip_snr_db=-10.0, seed=1):
    """Chip-level SNR in, decision SNR out, for BPSK chips spread by an m-sequence (AWGN)."""
    rng = np.random.default_rng(seed)
    c = max_len_seq(7)[0] * 2.0 - 1.0
    assert len(c) == n_code
    bits = rng.integers(0, 2, n_bits) * 2.0 - 1.0
    tx = np.repeat(bits, n_code) * np.tile(c, n_bits)                  # unit chip energy
    sigma = sqrt(10 ** (-chip_snr_db / 10))                           # chip SNR = 1 / sigma^2
    rx = tx + sigma * rng.standard_normal(len(tx))
    z = rx.reshape(n_bits, n_code) @ c                                 # despread (correlate)
    sig = np.mean(z * bits)                                            # = n_code
    noise_var = np.var(z - sig * bits)
    out_snr = sig ** 2 / noise_var
    return dict(chip_snr_db=chip_snr_db, output_snr_db=db(out_snr), measured_gain_db=db(out_snr) - chip_snr_db,
                theory_gain_db=db(n_code), n_bits=n_bits, seed=seed)


def write_tables(out: dict) -> None:
    tab = HERE / "tables"
    tab.mkdir(exist_ok=True)
    names = {"W1_dsss_audible": "W1 DSSS (audible)", "W1_dsss_ultra": "W1 DSSS (near-ultrasonic)",
             "W2_bok_audible": "W2 chirp BOK (audible)", "W2_bok_ultra": "W2 chirp BOK (near-ultrasonic)",
             "W3_noise_audible": "W3 keyed noise (audible)"}
    chip = {"W1_dsss_audible": "2000 / 127 (m-seq.)", "W1_dsss_ultra": "1500 / 127 (m-seq.)",
            "W2_bok_audible": "-- / 64 ms chirp", "W2_bok_ultra": "-- / 64 ms chirp",
            "W3_noise_audible": "2000 / 127 (keyed, new per bit)"}
    P = r">{\raggedright\arraybackslash}p"
    rows = [r"\begin{tabular}{" + P + "{2.5cm}rr" + P + "{2.3cm}rr" + P + "{1.7cm}rr}", r"\toprule",
            r"Waveform & band (kHz) & $f_c$ (kHz) & chips/s / code or symbol & $R_b$ (b/s) & gain (dB) & "
            r"detection & $E_b/N_0$ req.\ (dB) & SNR$_\text{occ}$ req.\ (dB)\\", r"\midrule"]
    for k, v in out["designs"].items():
        rows.append(f"{names[k]} & {v['band_hz'][0]/1e3:g}--{v['band_hz'][1]/1e3:g} & {v['carrier_hz']/1e3:g} & "
                    f"{chip[k]} & {v['raw_bit_rate_bps']:.2f} & {v['spreading_gain_db']:.1f} & "
                    f"{v['detection'].replace('_', ' ')} & {v['ebn0_required_db']:.1f} & "
                    f"{v['snr_occupied_required_db']:.1f}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tab / "design_params.tex").write_text("\n".join(rows) + "\n")
    mc = out["processing_gain_monte_carlo"]
    fr, ck, ed = out["frame"], out["clock"], out["energy_detector"]
    m = {
        "gpTheory": f"{mc['theory_gain_db']:.2f}", "gpMeasured": f"{mc['measured_gain_db']:.2f}",
        "gpChipSnr": f"{mc['chip_snr_db']:g}", "gpOutSnr": f"{mc['output_snr_db']:.2f}", "gpBits": f"{mc['n_bits']}",
        "ebnoBpsk": f"{out['ebn0_required_db']['bpsk_coherent']:.2f}",
        "ebnoDbpsk": f"{out['ebn0_required_db']['dbpsk']:.2f}",
        "ebnoBok": f"{out['ebn0_required_db']['bok_noncoherent']:.2f}",
        "rbAudible": f"{out['designs']['W1_dsss_audible']['raw_bit_rate_bps']:.2f}",
        "snrReqWone": f"{out['designs']['W1_dsss_audible']['snr_occupied_required_db']:.1f}",
        "boverrbWone": f"{out['designs']['W1_dsss_audible']['b_over_rb_db']:.1f}",
        "codedBits": f"{fr['coded_bits']}", "payloadS": f"{fr['payload_duration_s']:.1f}",
        "frameS": f"{ck['frame_s']:.1f}",
        "driftEighty": f"{ck['drift_over_frame_chips']['80ppm']:.2f}",
        "driftForty": f"{ck['drift_over_frame_chips']['40ppm']:.2f}",
        "driftBitEighty": f"{ck['drift_per_bit_chips']['80ppm']:.3f}",
        "estRes": f"{ck['estimator_resolution_ppm']:.1f}",
        "phaseAud": f"{ck['phase_rotation_per_bit_deg_80ppm']['W1_dsss_audible']:.1f}",
        "phaseUltra": f"{ck['phase_rotation_per_bit_deg_80ppm']['W1_dsss_ultra']:.1f}",
        "walkPpm": f"{out['doppler']['walking_1mps_ppm']:.0f}",
        "slowPpm": f"{out['doppler']['slow_0p1mps_ppm']:.0f}",
        "edOneS": f"{ed['snr_detectable_db']['1.00s']:.1f}",
        "edFrame": f"{list(ed['snr_detectable_db'].values())[1]:.1f}",
        "edTwoFrames": f"{list(ed['snr_detectable_db'].values())[2]:.1f}",
        "edTenFrames": f"{list(ed['snr_detectable_db'].values())[3]:.1f}",
    }
    (tab / "design_values.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))


def main() -> None:
    out = dict(target_ber=TARGET_BER)
    out["ebn0_required_db"] = dict(bpsk_coherent=ebn0_bpsk(TARGET_BER), dbpsk=ebn0_dbpsk(TARGET_BER),
                                   bok_noncoherent=ebn0_ncfsk(TARGET_BER))
    designs = {
        # name: band (Hz), chip rate (chips/s) or None, code length / symbol duration, detection
        "W1_dsss_audible": dict(band=(2000, 6000), fc=4000, rc=2000, n=127, det="dbpsk"),
        "W1_dsss_ultra":   dict(band=(17000, 20000), fc=18500, rc=1500, n=127, det="dbpsk"),
        "W2_bok_audible":  dict(band=(2000, 6000), fc=4000, ts=0.064, det="bok_noncoherent"),
        "W2_bok_ultra":    dict(band=(17000, 20000), fc=18500, ts=0.064, det="bok_noncoherent"),
        "W3_noise_audible": dict(band=(2000, 6000), fc=4000, rc=2000, n=127, det="bpsk_coherent"),
    }
    req = dict(dbpsk=out["ebn0_required_db"]["dbpsk"], bok_noncoherent=out["ebn0_required_db"]["bok_noncoherent"],
               bpsk_coherent=out["ebn0_required_db"]["bpsk_coherent"])
    res = {}
    for k, d in designs.items():
        B = d["band"][1] - d["band"][0]
        if "rc" in d:
            rb = d["rc"] / d["n"]
            gp = db(d["n"])
            tb = d["n"] / d["rc"]
        else:
            rb = 1 / d["ts"]
            gp = db(B * d["ts"])            # time-bandwidth product of one chirp symbol
            tb = d["ts"]
        e = req[d["det"]]
        res[k] = dict(band_hz=list(d["band"]), bandwidth_hz=B, carrier_hz=d["fc"], raw_bit_rate_bps=rb,
                      bit_duration_s=tb, spreading_gain_db=gp, detection=d["det"], ebn0_required_db=e,
                      # Eb/N0 = SNR_occ * B / Rb  (sifi_eval.snr.ebn0_db with T*... per bit)
                      snr_occupied_required_db=e - db(B / rb), b_over_rb_db=db(B / rb))
    out["designs"] = res
    out["processing_gain_example"] = dict(rc=2000, n=127, rb=2000 / 127, gp_db=db(127))
    out["processing_gain_monte_carlo"] = gp_monte_carlo()

    # frame: 64-bit payload + CRC-16, rate-1/2 K=7 conv code (B3) + 6 tail bits
    coded = 2 * (64 + 16 + 6)
    rb = res["W1_dsss_audible"]["raw_bit_rate_bps"]
    out["frame"] = dict(payload_bits=64, crc_bits=16, conv_rate=0.5, tail_bits=6, coded_bits=coded,
                        payload_duration_s=coded / rb, pilot_chips=511, pilot_s=511 / 2000)

    # clock offset and Doppler
    c = 343.0                       # m/s at 20 C (OpenStax University Physics 1, sec. 17.2)
    eps = [1e-6, 7e-6, 40e-6, 80e-6]
    T = out["frame"]["payload_duration_s"] + out["frame"]["pilot_s"]
    out["clock"] = dict(
        frame_s=T,
        drift_over_frame_us={f"{e*1e6:g}ppm": e * T * 1e6 for e in eps},
        drift_over_frame_chips={f"{e*1e6:g}ppm": e * T * 2000 for e in eps},
        drift_per_bit_chips={f"{e*1e6:g}ppm": e * (127 / 2000) * 2000 for e in eps},
        freq_offset_hz_at_4k={f"{e*1e6:g}ppm": e * 4000 for e in eps},
        freq_offset_hz_at_18k5={f"{e*1e6:g}ppm": e * 18500 for e in eps},
        estimator_resolution_ppm=(1 / 48000) / T * 1e6)
    out["clock"]["phase_rotation_per_bit_deg_80ppm"] = {
        "W1_dsss_audible": 360 * 80e-6 * 4000 * res["W1_dsss_audible"]["bit_duration_s"],
        "W1_dsss_ultra": 360 * 80e-6 * 18500 * res["W1_dsss_ultra"]["bit_duration_s"]}
    out["doppler"] = dict(speed_of_sound_mps=c, walking_1mps_ppm=1 / c * 1e6, slow_0p1mps_ppm=0.1 / c * 1e6)

    # energy detector (radiometer) with known noise power: deflection d = SNR sqrt(B T_W)
    z_fa, z_pd = 2.3263478740, 0.0        # P_FA = 0.01, P_D = 0.5
    B = 4000
    tw = [1.0, T, 2 * T, 10 * T]
    out["energy_detector"] = dict(
        band_hz=B, pfa=0.01, pd=0.5,
        snr_detectable_db={f"{t:.2f}s": db((z_fa - z_pd) / sqrt(B * t)) for t in tw},
        noise_uncertainty_floor_db={f"{u}": db(u) for u in (0.01, 0.1, 0.25)})
    (HERE / "design_numbers.json").write_text(json.dumps(out, indent=1))
    write_tables(out)
    print(json.dumps({k: out[k] for k in ("ebn0_required_db", "processing_gain_monte_carlo")}, indent=1))
    for k, v in res.items():
        print(k, f"Rb={v['raw_bit_rate_bps']:.2f}", f"Gp={v['spreading_gain_db']:.1f}", f"SNRocc={v['snr_occupied_required_db']:.1f}")
    print("frame", out["frame"], "\nclock", out["clock"]["drift_over_frame_chips"], "\nED", out["energy_detector"])


if __name__ == "__main__":
    main()
