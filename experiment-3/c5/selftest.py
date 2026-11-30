"""End-to-end check of the C5 decode chain on a synthetic 'phone recording' (no hardware needed).

    uv run python experiment-3/c5/selftest.py

session.wav -> simulated room IR (B1 bank, sim room) -> synthetic speaker+mic response
-> clock drift +60 ppm -> resampled to 44.1 kHz -> 7.3 s random lead-in -> white noise
-> decode.py. Passes if the drift is recovered within 5 ppm and decoding works.
This only tests the software; it says nothing about real rooms.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from common import FS, MANIFEST, PLAY, read_wav, to_fs
import decode

DRIFT_PPM, LEAD_S, SNR_DB = 60.0, 7.3, 25.0


def main():
    from channels import bank, device
    x, _ = read_wav(PLAY / "session.wav")
    idx = bank.index()["channels"]
    cid = next(c["id"] for c in idx if c["kind"] == "sim" and c.get("set") == "tuning" and c["distance_m"] == 2.0)
    y = fftconvolve(x, bank.load_ir(cid))[: len(x) + FS]
    fir = device.fir_from_response([0, 200, 400, 8000, 12000, 24000], [-40, -20, 0, -2, -12, -30])
    y = device.apply(y, fir)
    t = np.arange(int(len(y) / (1 + DRIFT_PPM * 1e-6)))
    y = np.interp(t * (1 + DRIFT_PPM * 1e-6), np.arange(len(y)), y)          # recorder clock runs slow
    y = to_fs(y, FS, 44100)
    rng = np.random.default_rng(7)
    y = np.concatenate([np.zeros(int(LEAD_S * 44100)), y, np.zeros(2 * 44100)])
    man = json.loads(MANIFEST.read_text())
    f0 = man["frames"][0]
    p_sig = np.mean(x[f0["start"]:f0["start"] + f0["length"]] ** 2)
    noise = rng.standard_normal(len(y)) * np.sqrt(p_sig * 10 ** (-SNR_DB / 10)) * 0.3
    y = y + noise
    norm = max(1.0, np.max(np.abs(y)) * 1.05)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "d2_A.wav"
        sf.write(str(p), (y / norm).astype(np.float32), 44100)
        r = decode.decode_recording(p, 2.0, "A")
    # noise-estimate check: gap-based estimate vs the in-band power of the noise actually added
    from common import band_power
    from decode import make_modem
    n48 = to_fs(noise[: 20 * 44100] / norm, 44100)
    noise_err = []
    for n in r["blocks"]:
        true = band_power(n48, make_modem(n).band_hz)
        est = np.nanmean([q["p_noise"] for q in r["rows"] if q["waveform"] == n])
        noise_err.append(10 * np.log10(est / true))
    print("noise estimate error (dB) per block:", [round(e, 2) for e in noise_err])
    print(f"room {cid}; drift recovered {r['clock_drift_ppm']:+.1f} ppm (true {-DRIFT_PPM:+.1f} as seen by "
          f"the playback clock); offset {r['offset_s']:.3f} s (true {LEAD_S})")
    for n, b in r["blocks"].items():
        print(f"  {n}: {b['exact']}/{b['n']} exact, erasures {b['erasures']}, SNR {b['snr_occupied_db']:.1f} dB, "
              f"Eb/N0 {b['ebn0_db']:.1f} dB")
    ok = (abs(abs(r["clock_drift_ppm"]) - DRIFT_PPM) < 5 and abs(r["offset_s"] - LEAD_S) < 0.05
          and max(abs(e) for e in noise_err) < 1.0)
    print("SELFTEST decode", "PASS" if ok else "FAIL")
    return ok


def sweep_test():
    """Known response in, recovered response out (device only, then device + a 1 m room)."""
    from channels import bank, device
    import analyze_sweep as A
    man = json.loads(MANIFEST.read_text())
    x, _ = read_wav(PLAY / "sweep.wav")
    fk, mk = [0, 200, 400, 1000, 3000, 8000, 12000, 24000], [-40, -20, -6, 0, 3, -2, -12, -30]
    fir = device.fir_from_response(fk, mk)
    idx = bank.index()["channels"]
    cid = next(c["id"] for c in idx if c["kind"] == "sim" and c["distance_m"] == 1.0)
    rng = np.random.default_rng(3)
    oks = []
    for label, h in (("device only", None), (f"device + room {cid}", bank.load_ir(cid))):
        y = device.apply(x, fir)
        if h is not None:
            y = fftconvolve(y, h)[: len(y)]
        y = np.concatenate([np.zeros(int(2.1 * FS)), y]) + 1e-4 * rng.standard_normal(len(y) + int(2.1 * FS))
        r, _ = A.analyse(to_fs(to_fs(y, FS, 44100), 44100), man)
        f = np.array(r["freqs_hz"])
        # truth: the response the FIR actually realises (not the design points), smoothed the same way
        H = np.fft.rfft(fir, 1 << 15)
        ff = np.fft.rfftfreq(1 << 15, 1 / FS)
        keep = (ff >= 50) & (ff <= 22000)
        truth = np.interp(f, ff[keep], A.smooth_octave(ff[keep], 20 * np.log10(np.abs(H[keep]) + 1e-12)))
        truth -= np.interp(1000.0, f, truth)
        band = (f >= 800) & (f <= 7000)
        err = np.max(np.abs(np.array(r["mag_db"])[band] - truth[band]))
        oks.append(err < (0.5 if h is None else 3.0))
        print(f"  sweep, {label}: max error 0.8-7 kHz {err:.2f} dB; T60 {r['t60_s']:.2f} s")
    print("SELFTEST sweep", "PASS" if all(oks) else "FAIL")
    return all(oks)


if __name__ == "__main__":
    a = main()
    b = sweep_test()
    print("ALL", "PASS" if a and b else "FAIL")
