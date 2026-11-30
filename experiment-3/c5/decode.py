"""Decode the phone recordings of session.wav offline with the C2/B3 modems (C5 step 3).

    uv run python experiment-3/c5/decode.py                 # every data/c5/raw/d<dist>_<pos>.wav
    uv run python experiment-3/c5/decode.py path/to/rec.wav --distance 3 --position B

Recording names: d1_A.wav, d1_B.wav, d3_A.wav, ... (distance in metres, position A or B).
Any sample rate and start time; the phone may start recording before the laptop plays.

Alignment (no frame is decoded at a guessed time):
  1. coarse: the first frame of session.wav is located in the first 120 s of the recording by
     cross-correlation at 16 kHz;
  2. drift: the last frame is located the same way near its predicted position; the ratio of the
     two gives the playback/recording clock offset (ppm);
  3. each frame is cut out with 0.4 s before and 0.8 s after its predicted span, and the modem's
     own receiver (sync, RAKE, Viterbi, CRC) decodes it.
SNR per block: in-band power of the frames against the in-band power of the last 0.6 s of each
silent gap (after the room's reverberation has died down), as in sifi_eval.snr (occupied band).
Results: data/c5/results/<name>.json, with Wilson 95% intervals.
"""
from __future__ import annotations

import argparse
import json
import re
from math import log10

import numpy as np
from scipy.signal import fftconvolve, resample_poly

from common import (DATA, FS, MANIFEST, PLAY, RAW, WAVEFORMS, band_power, ebn0_from_snr, make_modem, provenance,
                    read_wav, to_fs)

PRE_S, POST_S, NOISE_S = 0.4, 0.8, 0.6
SEARCH_S = 120.0
OUT = DATA / "results"


def wilson(k, n):
    from sifi_eval.harness import wilson as w
    return w(k, n)


def _locate(rec16, tpl16, lo, hi):
    """Index in rec16 (within [lo, hi)) where tpl16 matches best, and the peak-to-median ratio."""
    lo, hi = max(0, lo), min(len(rec16), hi + len(tpl16))
    seg = rec16[lo:hi]
    if len(seg) < len(tpl16):
        raise ValueError("recording too short for the search window")
    c = np.abs(fftconvolve(seg, tpl16[::-1], mode="valid"))
    k = int(np.argmax(c))
    return lo + k, float(c[k] / (np.median(c) + 1e-12))


def align(rec, session, man):
    """Locate the start and end noise markers (unique in the session; frames are not)."""
    rec16 = resample_poly(rec, 1, 3)
    ses16 = resample_poly(session, 1, 3)
    m0, m1 = man["markers"]
    n = int(man["marker_s"] * 16000)
    tpl = ses16[m0 // 3:m0 // 3 + n]
    p0, r0 = _locate(rec16, tpl, 0, int(SEARCH_S * 16000))
    span16 = (m1 - m0) / 3
    pl, rl = _locate(rec16, tpl, int(p0 + span16 - 3 * 16000), int(p0 + span16 + 3 * 16000))
    drift = (pl - p0) / span16 - 1.0
    off = p0 * 3 - m0 * (1 + drift)                     # recording sample of session sample 0
    return off, drift, dict(start_marker_peak_ratio=r0, end_marker_peak_ratio=rl)


def decode_recording(path, distance, position):
    man = json.loads(MANIFEST.read_text())
    session, fs_s = read_wav(PLAY / "session.wav")
    assert fs_s == FS
    rec, fs_r = read_wav(path)
    rec = to_fs(rec, fs_r)
    off, drift, ratios = align(rec, session, man)
    pos = lambda s: int(round(off + s * (1 + drift)))
    modems = {n: make_modem(n) for n in WAVEFORMS}
    rows, blocks = [], {}
    for fr in man["frames"]:
        m = modems[fr["waveform"]]
        a, b = pos(fr["start"]) - int(PRE_S * FS), pos(fr["start"] + fr["length"]) + int(POST_S * FS)
        seg = rec[max(0, a):max(0, b)]
        truth = np.frombuffer(fr["bits"].encode(), dtype=np.uint8) - ord("0")
        dec = m.decode(np.asarray(seg, dtype=np.float64)) if len(seg) > 0 and a >= 0 else None
        err = None if dec is None else int(np.sum(np.asarray(dec) != truth))
        # SNR: frame body vs. the end of the following silent gap
        s0, s1 = pos(fr["start"]), pos(fr["start"] + fr["length"])
        g1 = pos(fr["start"] + fr["length"] + int(man["gap_s"] * FS))
        sig = band_power(rec[s0:s1], m.band_hz) if s1 <= len(rec) else np.nan
        noi = band_power(rec[g1 - int(NOISE_S * FS):g1], m.band_hz) if g1 <= len(rec) else np.nan
        rows.append(dict(waveform=fr["waveform"], index=fr["index"], exact=err == 0, erased=dec is None,
                         bit_errors=err, p_frame=sig, p_noise=noi))
    for n in WAVEFORMS:
        r = [q for q in rows if q["waveform"] == n]
        k = sum(q["exact"] for q in r)
        nb = modems[n].n_bits
        errs = sum(nb if q["erased"] else q["bit_errors"] for q in r)
        pf = np.nanmean([q["p_frame"] for q in r])
        pn = np.nanmean([q["p_noise"] for q in r])
        snr = 10 * log10(max(pf - pn, 1e-30) / pn) if pn > 0 else None
        air = np.mean([f["length"] for f in man["frames"] if f["waveform"] == n]) / FS
        blocks[n] = dict(n=len(r), exact=k, fer=1 - k / len(r), fer_ci95=wilson(len(r) - k, len(r)),
                         erasures=sum(q["erased"] for q in r), ber=errs / (nb * len(r)),
                         ber_ci95=wilson(errs, nb * len(r)), snr_occupied_db=snr,
                         ebn0_db=None if snr is None else ebn0_from_snr(modems[n], snr, air))
    return dict(recording=path.name, distance_m=distance, position=position, fs_recording=fs_r,
                clock_drift_ppm=drift * 1e6, offset_s=off / FS, alignment=ratios, blocks=blocks, rows=rows,
                manifest_sha256=man["files"]["session.wav"]["sha256"], provenance=provenance())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?")
    ap.add_argument("--distance", type=float)
    ap.add_argument("--position")
    a = ap.parse_args()
    if a.recording:
        jobs = [(__import__("pathlib").Path(a.recording), a.distance, a.position)]
    else:
        jobs = []
        for p in sorted(RAW.glob("d*_*.wav")):
            mm = re.fullmatch(r"d(\d+(?:\.\d+)?)_([A-Za-z])", p.stem)
            if mm:
                jobs.append((p, float(mm.group(1)), mm.group(2).upper()))
    if not jobs:
        print(f"no recordings found in {RAW} (expected names like d1_A.wav)")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for p, d, ps in jobs:
        r = decode_recording(p, d, ps)
        (OUT / f"{p.stem}.json").write_text(json.dumps(r, indent=1))
        line = "  ".join(f"{n}: {b['exact']}/{b['n']} exact, SNR {b['snr_occupied_db']:.1f} dB"
                         if b["snr_occupied_db"] is not None else f"{n}: {b['exact']}/{b['n']}"
                         for n, b in r["blocks"].items())
        print(f"{p.name}  drift {r['clock_drift_ppm']:+.1f} ppm  {line}")


if __name__ == "__main__":
    main()
