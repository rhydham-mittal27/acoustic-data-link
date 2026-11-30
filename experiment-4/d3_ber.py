"""D3: JANUS-like baseline in AWGN -- BER against non-coherent BFSK theory plus coding gain; bit rate.

    uv run python d3_ber.py            # from experiment-4/

1. Distance spectrum of the K = 9 code (from its trellis): free distance and multiplicities.
2. Chip-level AWGN model: correlator outputs Z_sent = sqrt(Ec) e^{j phi} + w, Z_other = w,
   w ~ CN(0, N0): exact for orthogonal tones (spacing 1/Cd) with known timing. Uncoded chip error
   rate against P = 1/2 exp(-Ec / (2 N0)).
3. Coded: Eb = 2 Ec (rate 1/2, flush bits not counted). Hard- and soft-decision Viterbi, BER on the
   56 payload bits, frame error rate (CRC). Hard decisions against the union bound
   Pb <= sum_d c_d P_d(p), p = 1/2 exp(-Ec / (2 N0)).
4. Waveform check: complete 48 kHz frames (Tukey chips, random phase, blind preamble sync) at two
   Eb/N0 values must agree with the chip-level model.
5. Bit rate from the generated frame.
Outputs: data/d3_results.json, figures/d3_ber.pdf, tables/d3_values.tex.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import pathlib
import sys
from math import comb

import numpy as np

import janus_like as J

HERE = pathlib.Path(__file__).resolve().parent
SEED = 33
EBN0_GRID = [float(x) for x in np.arange(2.0, 12.01, 1.0)]
MIN_ERR, MAX_FRAMES, BATCH = 60, 60000, 3000


# ---------------------------------------------------------------- 1. distance spectrum
def distance_spectrum(dmax=26, max_steps=400):
    """c_d = total information weight of all paths that leave state 0 and remerge with output weight d."""
    N = np.zeros((256, dmax + 1))
    I = np.zeros((256, dmax + 1))
    w0 = int(J.OUT[0, 1].sum())
    s1 = J.NEXT[0, 1]
    N[s1, w0], I[s1, w0] = 1, 1
    count = np.zeros(dmax + 1)
    info = np.zeros(dmax + 1)
    for _ in range(max_steps):
        N2, I2 = np.zeros_like(N), np.zeros_like(I)
        for s in range(1, 256):
            if not N[s].any():
                continue
            for u in (0, 1):
                w = int(J.OUT[s, u].sum())
                ns = J.NEXT[s, u]
                if w > dmax:
                    continue
                n_sh = np.zeros(dmax + 1)
                i_sh = np.zeros(dmax + 1)
                n_sh[w:] = N[s, :dmax + 1 - w]
                i_sh[w:] = I[s, :dmax + 1 - w] + u * N[s, :dmax + 1 - w]
                if ns == 0:
                    count += n_sh
                    info += i_sh
                else:
                    N2[ns] += n_sh
                    I2[ns] += i_sh
        N, I = N2, I2
        if not N.any():
            break
    d = np.nonzero(count)[0]
    return {int(k): dict(paths=int(count[k]), info_weight=int(info[k])) for k in d}


def pd_hard(d, p):
    s = sum(comb(d, e) * p ** e * (1 - p) ** (d - e) for e in range(d // 2 + 1, d + 1))
    if d % 2 == 0:
        s += 0.5 * comb(d, d // 2) * (p * (1 - p)) ** (d // 2)
    return s


def union_bound_hard(spec, ebn0_db):
    ec_n0 = 10 ** (ebn0_db / 10) / 2
    p = 0.5 * np.exp(-ec_n0 / 2)
    return float(sum(v["info_weight"] * pd_hard(d, p) for d, v in spec.items()))


def nc_bfsk(es_n0):
    return 0.5 * np.exp(-es_n0 / 2)


# ---------------------------------------------------------------- 2-3. chip-level simulation
def chip_energies_awgn(chips, ec_n0, rng):
    """chips: (B, n) bits -> (B, n, 2) square-law energies; Ec normalised to 1, N0 = 1 / ec_n0."""
    B, n = chips.shape
    n0 = 1.0 / ec_n0
    w = np.sqrt(n0 / 2) * (rng.standard_normal((B, n, 2)) + 1j * rng.standard_normal((B, n, 2)))
    z = w
    phase = np.exp(2j * np.pi * rng.random((B, n)))
    z[np.arange(B)[:, None], np.arange(n)[None, :], chips] += phase
    return np.abs(z) ** 2


def coded_point(ebn0_db, soft, rng, max_frames=None):
    max_frames = max_frames or MAX_FRAMES
    ec_n0 = 10 ** (ebn0_db / 10) / 2
    perm = J.interleave_perm()
    bit_err = frames = frame_err = undetected = 0
    while (bit_err < MIN_ERR or frame_err < 20) and frames < max_frames:
        p = rng.integers(0, 2, (BATCH, J.N_PAYLOAD))
        coded = np.stack([J.conv_encode(np.concatenate([q, J.crc8(q)])) for q in p])
        tx = np.empty_like(coded)
        tx[:, perm] = coded
        e = chip_energies_awgn(tx, ec_n0, rng)
        dec, ok = J.decode_chips(e, soft=soft)
        errs = np.sum(dec != p, axis=1)
        bit_err += int(errs.sum())
        frame_err += int(np.sum(errs > 0))
        undetected += int(np.sum((errs > 0) & ok))
        frames += BATCH
    n = frames * J.N_PAYLOAD
    return dict(ebn0_db=ebn0_db, frames=frames, bits=n, bit_errors=bit_err, ber=bit_err / n,
                fer=frame_err / frames, undetected_frame_errors=undetected)


def uncoded_point(ec_n0_db, rng, nbits=400000):
    ec_n0 = 10 ** (ec_n0_db / 10)
    chips = rng.integers(0, 2, (nbits // 1000, 1000))
    e = chip_energies_awgn(chips, ec_n0, rng)
    errs = int(np.sum((e[..., 1] > e[..., 0]).astype(int) != chips))
    return dict(ec_n0_db=ec_n0_db, bits=chips.size, errors=errs, ber=errs / chips.size,
                theory=float(nc_bfsk(ec_n0)))


# ---------------------------------------------------------------- 4. waveform check
def waveform_point(ebn0_db, n_frames, rng):
    """Full frames: Tukey chips, random phases, white noise, blind sync, soft Viterbi."""
    ec_n0 = 10 ** (ebn0_db / 10) / 2
    bit_err = frame_err = chip_err = chips = 0
    offsets = []
    for i in range(n_frames):
        if i % 50 == 0:
            print(f"  waveform {ebn0_db:.0f} dB: frame {i}/{n_frames}", flush=True)
        p = rng.integers(0, 2, J.N_PAYLOAD)
        sym = J.chip_symbols(p)
        x = J.modulate(sym, seed=int(rng.integers(1 << 31)))
        ec = float(np.mean(np.sum(x.reshape(-1, J.SPC) ** 2, axis=1)))       # energy per chip (samples)
        sigma = np.sqrt(ec / (2 * ec_n0))
        lead = int(rng.integers(500, 3000))
        y = np.concatenate([np.zeros(lead), x, np.zeros(2000)])
        y = y + sigma * rng.standard_normal(len(y))
        d, ok, start = J.decode(y)
        offsets.append(int(start - lead))
        e = J.chip_energies(y, start + len(J.PREAMBLE) * J.SPC, J.N_CODED, hop_offset=len(J.PREAMBLE))
        chip_err += int(np.sum((e[:, 1] > e[:, 0]).astype(int) != sym[len(J.PREAMBLE):]))
        chips += J.N_CODED
        errs = int(np.sum(d != p))
        bit_err += errs
        frame_err += int(errs > 0)
    return dict(ebn0_db=ebn0_db, frames=n_frames, ber=bit_err / (n_frames * J.N_PAYLOAD), fer=frame_err / n_frames,
                chip_error_rate=chip_err / chips, chip_theory=float(nc_bfsk(ec_n0)),
                sync_offset_samples_median_abs=float(np.median(np.abs(offsets))),
                sync_failures_over_30_samples=int(np.sum(np.abs(offsets) > 30)), sync_offsets=offsets)


def crossing(xs, ys, target):
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), list(zip(xs, ys))[1:]):
        if y0 >= target > y1 > 0:
            return float(x0 + (np.log10(target) - np.log10(y0)) * (x1 - x0) / (np.log10(y1) - np.log10(y0)))
    return None


def main():
    rng = np.random.default_rng(SEED)
    spec = distance_spectrum()
    dfree = min(spec)
    print("free distance", dfree, "spectrum", {d: spec[d] for d in sorted(spec)[:5]})
    cache = HERE / "data" / "d3_coded_cache.json"           # the coded Monte Carlo takes ~20 min
    if cache.exists() and json.loads(cache.read_text()).get("key") == [SEED, EBN0_GRID, MIN_ERR, MAX_FRAMES]:
        c = json.loads(cache.read_text())
        unc, soft, hard = c["uncoded"], c["soft"], c["hard"]
        rng = np.random.default_rng([SEED, 1])
        print("coded results loaded from", cache.name, flush=True)
    else:
        unc = [uncoded_point(e, rng) for e in np.arange(4.0, 15.01, 1.0)]
        soft, hard = [], []
        for e in EBN0_GRID:
            soft.append(coded_point(e, True, rng))
            hard.append(coded_point(e, False, rng))
            print(f"  coded {e:.0f} dB done ({len(soft)}/{len(EBN0_GRID)})", flush=True)
        (HERE / "data").mkdir(exist_ok=True)
        cache.write_text(json.dumps(dict(key=[SEED, EBN0_GRID, MIN_ERR, MAX_FRAMES], uncoded=unc, soft=soft,
                                         hard=hard)))
        rng = np.random.default_rng([SEED, 1])
    for s, h in zip(soft, hard):
        print(f"Eb/N0 {s['ebn0_db']:4.1f}: soft BER {s['ber']:.2e} ({s['bit_errors']} err)  hard BER {h['ber']:.2e}  "
              f"bound {union_bound_hard(spec, h['ebn0_db']):.2e}  uncoded {nc_bfsk(10 ** (s['ebn0_db'] / 10)):.2e}")
    extra = HERE / "data" / "d3_soft_extra_cache.json"
    if extra.exists():
        sx = json.loads(extra.read_text())
    else:
        sx = coded_point(9.5, True, np.random.default_rng([SEED, 2]), max_frames=240000)
        extra.write_text(json.dumps(sx))
    print(f"extra soft point 9.5 dB: BER {sx['ber']:.2e} ({sx['bit_errors']} errors in {sx['bits']} bits)", flush=True)
    soft = sorted(soft + [sx], key=lambda p: p["ebn0_db"])
    wave = [waveform_point(e, 300, rng) for e in (6.0, 8.0)]
    for w in wave:
        chip = next(s for s in soft if s["ebn0_db"] == w["ebn0_db"])
        print(f"waveform Eb/N0 {w['ebn0_db']}: chip err {w['chip_error_rate']:.4f} (theory {w['chip_theory']:.4f}), "
              f"FER {w['fer']:.3f} (chip model {chip['fer']:.3f}), sync |offset| median {w['sync_offset_samples_median_abs']:.0f} samples, "
              f"failures (>30 samples) {w['sync_failures_over_30_samples']}")
    # bit rate
    x = J.frame(np.zeros(J.N_PAYLOAD, dtype=int))
    t_frame = len(x) / J.FS
    t_data = J.N_CODED * J.CD
    rates = dict(frame_s=t_frame, preamble_s=len(J.PREAMBLE) * J.CD, data_s=t_data,
                 chip_rate=1 / J.CD, encoder_input_bps=(J.N_PAYLOAD + J.N_CRC + J.N_FLUSH) / t_data,
                 packet_bits_over_data_bps=(J.N_PAYLOAD + J.N_CRC) / t_data,
                 payload_over_frame_bps=J.N_PAYLOAD / t_frame)
    target = 1e-5
    ebs = [s["ebn0_db"] for s in soft]
    unc_need = float(10 * np.log10(-2 * np.log(2 * target)))
    res = dict(free_distance=dfree, spectrum={str(k): v for k, v in sorted(spec.items())}, uncoded=unc,
               coded_soft=soft, coded_hard=hard,
               union_bound_hard={str(e): union_bound_hard(spec, e) for e in EBN0_GRID}, waveform_check=wave,
               rates=rates, target_ber=target, ebn0_needed_db=dict(
                   uncoded_nc_bfsk=unc_need, soft=crossing(ebs, [s["ber"] for s in soft], target),
                   hard=crossing([h["ebn0_db"] for h in hard], [h["ber"] for h in hard], target),
                   hard_union_bound=crossing(EBN0_GRID, [union_bound_hard(spec, e) for e in EBN0_GRID], target)),
               versions=dict(python=sys.version.split()[0], numpy=md.version("numpy")), seed=SEED)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "d3_results.json").write_text(json.dumps(res, indent=1))
    print("Eb/N0 for BER 1e-5:", res["ebn0_needed_db"])
    print("rates:", rates)
    figure(res, spec)
    values(res)


def figure(res, spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    u = res["uncoded"]
    ax[0].semilogy([p["ec_n0_db"] for p in u], [max(p["ber"], 1e-7) for p in u], "o", color="#1F3A5F",
                   label="measured (chip model)")
    ee = np.linspace(4, 15, 100)
    ax[0].semilogy(ee, nc_bfsk(10 ** (ee / 10)), "--", color="grey", label=r"theory $\frac{1}{2}e^{-E_c/2N_0}$")
    for w in res["waveform_check"]:
        ec = w["ebn0_db"] - 10 * np.log10(2)
        ax[0].semilogy([ec], [w["chip_error_rate"]], "s", color="#B35900", ms=7, mfc="none")
    ax[0].semilogy([], [], "s", color="#B35900", mfc="none", label="full 48 kHz waveform + sync")
    ax[0].set_xlabel("Ec/N0 per chip (dB)")
    ax[0].set_ylabel("chip error rate")
    ax[0].set_title("uncoded non-coherent BFSK chips", fontsize=9)
    ax[0].set_ylim(1e-6, 0.5)
    e = np.linspace(2, 12, 100)
    ax[1].semilogy(e, nc_bfsk(10 ** (e / 10)), "--", color="grey", label="uncoded NC-BFSK (same Eb/N0)")
    ax[1].semilogy(e, [min(0.5, union_bound_hard(spec, x)) for x in e], ":", color="#2E7D32", label="hard-decision union bound")
    for key, col, lab in (("coded_hard", "#2E7D32", "hard-decision Viterbi"), ("coded_soft", "#1F3A5F", "soft (square-law) Viterbi")):
        pts = [p for p in res[key] if p["ber"] > 0]
        ax[1].semilogy([p["ebn0_db"] for p in pts], [p["ber"] for p in pts], "o-", ms=4, color=col, label=lab)
    for w in res["waveform_check"]:
        if w["ber"] > 0:
            ax[1].semilogy([w["ebn0_db"]], [w["ber"]], "s", color="#B35900", ms=7, mfc="none")
    ax[1].axhline(res["target_ber"], color="grey", lw=0.5)
    ax[1].set_xlabel("Eb/N0 per information bit (dB), Eb = 2 Ec")
    ax[1].set_ylabel("payload bit error rate")
    ax[1].set_title("rate-1/2, K = 9 coded (56-bit payload)", fontsize=9)
    ax[1].set_ylim(1e-6, 0.5)
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=7)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "d3_ber.pdf")
    plt.close(fig)


def values(res):
    n = res["ebn0_needed_db"]
    r = res["rates"]
    w6, w8 = res["waveform_check"]
    mac = dict(dThreeDfree=res["free_distance"],
               dThreeCfree=res["spectrum"][str(res["free_distance"])]["info_weight"],
               dThreeUnc=f"{n['uncoded_nc_bfsk']:.1f}", dThreeSoft=f"{n['soft']:.1f}" if n["soft"] else "--",
               dThreeHard=f"{n['hard']:.1f}" if n["hard"] else "--",
               dThreeBound=f"{n['hard_union_bound']:.1f}" if n["hard_union_bound"] else "--",
               dThreeGainSoft=f"{n['uncoded_nc_bfsk'] - n['soft']:.1f}" if n["soft"] else "--",
               dThreeGainHard=f"{n['uncoded_nc_bfsk'] - n['hard']:.1f}" if n["hard"] else "--",
               dThreeFrame=f"{r['frame_s']:.2f}", dThreePre=f"{r['preamble_s']:.2f}", dThreeData=f"{r['data_s']:.2f}",
               dThreeEnc=f"{r['encoder_input_bps']:.1f}", dThreePkt=f"{r['packet_bits_over_data_bps']:.1f}",
               dThreePay=f"{r['payload_over_frame_bps']:.1f}",
               dThreeWsixChip=f"{w6['chip_error_rate']:.4f}", dThreeWsixTh=f"{w6['chip_theory']:.4f}",
               dThreeWeightChip=f"{w8['chip_error_rate']:.4f}", dThreeWeightTh=f"{w8['chip_theory']:.4f}",
               dThreeWsixFer=f"{w6['fer']:.3f}", dThreeWeightFer=f"{w8['fer']:.3f}",
               dThreeWsync=w6["sync_failures_over_30_samples"] + w8["sync_failures_over_30_samples"],
               dThreeWoffSix=f"{w6['sync_offset_samples_median_abs']:.0f}", dThreeWoffEight=f"{w8['sync_offset_samples_median_abs']:.0f}",
               dThreeWframes=w6["frames"] + w8["frames"])
    for key, lab in (("coded_soft", "Soft"), ("coded_hard", "Hard")):
        for p in res[key]:
            if p["ebn0_db"] in (6.0, 8.0):
                mac[f"dThree{lab}Fer{'six' if p['ebn0_db'] == 6.0 else 'eight'}"] = f"{p['fer']:.3f}"
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "d3_values.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))


if __name__ == "__main__":
    main()
