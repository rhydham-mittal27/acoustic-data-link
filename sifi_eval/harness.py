"""The evaluation harness (prompt B4).

    from sifi_eval import harness, modems
    res = harness.evaluate(modems.MFSK(), ["bank:sim_M_a40_d3.0"], snr_grid_db=[0, 5, 10],
                           n_frames=200, seed=1)
    harness.write_json(res, "results.json")

Per frame: random payload bits (seeded) -> modem.encode -> 0.3 s silence + frame + 0.5 s
silence -> channel IR (full convolution) -> white noise scaled by sifi_eval.snr to the
requested occupied-band SNR -> modem.decode. Channels in the list are used in turn.

Metrics (per SNR point)
* FER: 1 - exact frames / frames; an exact frame decodes to exactly the sent bits.
* erasure rate: decode() returned None.
* undetected errors: decode() returned bits that differ from the sent bits.
* BER (decoded frames only) and BER (erasures counted as all bits wrong).
* goodput: correctly delivered payload bits / total frame airtime (s), where airtime is
  the encoded frame length (sync, header, FEC and gaps included; leading/trailing
  silence excluded). Its interval is the FER Wilson interval scaled by n_bits/airtime.
All proportions carry 95% Wilson intervals. BER intervals treat bits as independent,
which overstates precision when errors are bursty; FER intervals do not have this problem.

Determinism: every random draw uses numpy.random.default_rng([seed, snr_index, frame_index]);
no timestamps are written; JSON keys are sorted. Same inputs + same code -> identical JSON.
"""
from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import numpy as np

from . import channels as ch
from . import meta, snr

LEAD_S, TAIL_S = 0.3, 0.5
HARNESS_VERSION = "1.0"


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def _r(x, nd=10):
    """Round floats so that JSON text is stable across runs."""
    return None if x is None else float(round(float(x), nd))


def run_frame(modem, spec: str, snr_db: float | None, rng: np.random.Generator) -> dict:
    bits = rng.integers(0, 2, modem.n_bits).astype(np.uint8)
    x = np.asarray(modem.encode(bits), dtype=np.float64)
    lead, tail = np.zeros(int(LEAD_S * modem.fs)), np.zeros(int(TAIL_S * modem.fs))
    xx = np.concatenate([lead, x, tail])
    if ch.is_legacy(spec):
        if snr_db is not None:
            raise ValueError("legacy channels carry their own noise: use snr_grid_db=[None]")
        y = ch.apply_legacy(xx, spec, seed=int(rng.integers(0, 2**31 - 1)))
        snr_meas = None
    else:
        yc = ch.apply_ir(xx, spec)
        d = ch.ir_delay(spec)
        seg = yc[len(lead) + d: len(lead) + d + len(x)]
        sigma = snr.noise_sigma_for(snr_db, seg, modem.fs, modem.band_hz)
        y = yc + sigma * rng.standard_normal(len(yc))
        snr_meas = snr.snr_occupied_db(seg, sigma, modem.fs, modem.band_hz)
    dec = modem.decode(y)
    errors = None if dec is None else int(np.sum(np.asarray(dec, dtype=np.uint8) != bits))
    return dict(airtime_s=len(x) / modem.fs, erased=dec is None, bit_errors=errors, snr_check_db=snr_meas)


def evaluate(modem, channel_specs: list[str], snr_grid_db: list[float | None], n_frames: int,
             seed: int) -> dict:
    points = []
    for i, s in enumerate(snr_grid_db):
        frames = [run_frame(modem, channel_specs[t % len(channel_specs)], s,
                            np.random.default_rng([seed, i, t])) for t in range(n_frames)]
        n, nb = len(frames), modem.n_bits
        exact = sum(f["bit_errors"] == 0 for f in frames)
        erased = sum(f["erased"] for f in frames)
        undetected = sum(f["bit_errors"] is not None and f["bit_errors"] > 0 for f in frames)
        dec_bits = sum(nb for f in frames if not f["erased"])
        dec_err = sum(f["bit_errors"] for f in frames if not f["erased"])
        all_err = dec_err + erased * nb
        air = sum(f["airtime_s"] for f in frames)
        fer_ci = wilson(n - exact, n)
        rate = n * nb / air
        mean_air = air / n
        points.append(dict(
            snr_occupied_db=s, frames=n, exact=exact, erasures=erased, undetected_errors=undetected,
            fer=_r((n - exact) / n), fer_ci95=[_r(v) for v in fer_ci],
            erasure_rate_ci95=[_r(v) for v in wilson(erased, n)],
            undetected_rate_ci95=[_r(v) for v in wilson(undetected, n)],
            ber_decoded=_r(dec_err / dec_bits) if dec_bits else None,
            ber_decoded_ci95=[_r(v) for v in wilson(dec_err, dec_bits)] if dec_bits else None,
            ber_with_erasures=_r(all_err / (n * nb)), ber_with_erasures_ci95=[_r(v) for v in wilson(all_err, n * nb)],
            goodput_bps=_r(exact * nb / air),
            goodput_ci95_bps=[_r((1 - fer_ci[1]) * rate), _r((1 - fer_ci[0]) * rate)],
            mean_airtime_s=_r(mean_air),
            ebn0_db=None if s is None else _r(snr.ebn0_db(s, modem.band_hz, mean_air, nb)),
            snr_check_max_abs_error_db=None if s is None else _r(
                max(abs(f["snr_check_db"] - s) for f in frames))))
    return dict(harness_version=HARNESS_VERSION, kind="frames", seed=seed, n_frames=n_frames,
                modem=dict(name=modem.name, fs=modem.fs, band_hz=list(modem.band_hz), n_bits=modem.n_bits),
                channels=list(channel_specs), snr_grid_db=list(snr_grid_db),
                snr_definition="sifi_eval.snr.snr_occupied_db: in-band signal power / white-noise power "
                               "in the modem's occupied band (noise bandwidth = band_hz[1]-band_hz[0])",
                points=points, provenance=dict(git=meta.git_state(), versions=meta.versions()))


def quantize_int16(y: np.ndarray) -> np.ndarray:
    """What Experiment 2's write_wav() did: x * 32767 -> int16; the page sees int16 / 32768."""
    return ((np.asarray(y) * 32767).astype("<i2").astype(np.float32) / 32768.0)


def evaluate_session(modem, spec: str, seed: int = 0, quantize: bool = True) -> dict:
    """Continuous-recording mode (Experiment 2 style) for modems with session()/decode_stream()."""
    x, plan = modem.session()
    y = ch.apply_legacy(x, spec, seed=seed) if ch.is_legacy(spec) else ch.apply_ir(x, spec)
    if quantize:
        y = quantize_int16(y)
    res = modem.decode_stream(y)
    rows, used = [], set()
    for p in plan:
        best = None
        for i, r in enumerate(res):
            d = abs(r["pos"] - p["start"])
            if i not in used and d < 0.05 and (best is None or d < best[0]):
                best = (d, i)
        row = dict(tone=p["tone"], gap=p["gap"], sent=p["text"], detected=best is not None)
        if best:
            used.add(best[1])
            r = res[best[1]]
            row.update(ok=r["ok"], received=r["text"], false_accept=bool(r["ok"] and r["text"] != p["text"]))
        else:
            row.update(ok=False, received="", false_accept=False)
        rows.append(row)
    n = len(rows)
    exact = sum(r["ok"] and r["received"] == r["sent"] for r in rows)
    return dict(harness_version=HARNESS_VERSION, kind="session", seed=seed, modem=modem.name, channel=spec,
                quantized_int16=quantize, frames=n, exact=exact, exact_ci95=[_r(v) for v in wilson(exact, n)],
                detected=sum(r["detected"] for r in rows), false_accepts=sum(r["false_accept"] for r in rows),
                spurious_frames=len(res) - len(used), rows=rows,
                provenance=dict(git=meta.git_state(), versions=meta.versions()))


def write_json(result: dict, path) -> str:
    text = json.dumps(result, indent=1, sort_keys=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return text
