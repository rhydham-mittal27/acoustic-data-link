"""C5 step 1: speaker-plus-microphone magnitude response from the sweep recording, fed into B1.

    uv run python experiment-3/c5/analyze_sweep.py                  # data/c5/raw/sweep_1m.wav
    uv run python experiment-3/c5/analyze_sweep.py path/to/rec.wav

Method (exponential sine sweep, Farina):
  * deconvolve the recording with the sweep's inverse filter and, the same way, the digital sweep
    itself; their ratio removes the deconvolution gain, so H = H_recording / H_digital;
  * the three repetitions give three impulse responses, aligned on their peaks and averaged;
  * device response: the impulse response gated to its direct sound (1 ms before the peak to
    GATE_MS after, half-Hann edges), so room reflections are excluded. A gate of GATE_MS ms
    resolves only frequencies above ~1/GATE_MS: below that the curve is not trusted;
  * smoothed to 1/6 octave, normalised to 0 dB at 1 kHz (the absolute level is not known: the
    phone's gain is unknown; the sound level comes from step 2);
  * the ungated response (500 ms) gives the room's T60 and DRR at 1 m (B1 metrics).
Output: data/c5/device_response.json (freqs_hz, mag_db: the input of
channels.device.fir_from_response) and figures/c5_device.pdf.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from common import DATA, EXP3, FS, MANIFEST, PLAY, RAW, provenance, read_wav, sha256, to_fs
from make_playback import ess

GATE_MS, PRE_MS, ROOM_MS = 3.0, 1.0, 500.0


def deconv(y, inv):
    return fftconvolve(y, inv)


def irs_from(rec, man):
    s = man["sweep"]
    _, inv = ess(s["f1"], s["f2"], s["T"])
    h = deconv(rec, inv)
    period = int((s["T"] + s["gap_s"]) * FS)
    order = np.argsort(np.abs(h))[::-1]
    peaks = []
    for i in order:                                  # the reps largest peaks, one per sweep
        if all(abs(i - p) > period // 2 for p in peaks):
            peaks.append(int(i))
            if len(peaks) == s["reps"]:
                break
    peaks.sort()
    n_pre, n_room = int(PRE_MS * 1e-3 * FS), int(ROOM_MS * 1e-3 * FS)
    irs = [h[p - n_pre:p + n_room] for p in peaks if p - n_pre >= 0 and p + n_room <= len(h)]
    return np.mean(irs, axis=0), len(irs), peaks


def reference_ir(man):
    """The digital sweep deconvolved by the same filter: the measurement chain's own gain."""
    s = man["sweep"]
    x, inv = ess(s["f1"], s["f2"], s["T"])
    h = deconv(x * 10 ** (s["amp_dbfs"] / 20), inv)
    p = int(np.argmax(np.abs(h)))
    n_pre = int(PRE_MS * 1e-3 * FS)
    return h[p - n_pre:p - n_pre + int(ROOM_MS * 1e-3 * FS)]


def gate(h, ms):
    n_pre, n = int(PRE_MS * 1e-3 * FS), int(ms * 1e-3 * FS)
    w = np.zeros(len(h))
    r = int(0.5e-3 * FS)
    w[:n_pre + n] = 1.0
    w[:r] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    w[n_pre + n - r:n_pre + n] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, r))
    return h * w


def smooth_octave(f, mag, frac=6):
    out = np.empty_like(mag)
    for i, fc in enumerate(f):
        lo, hi = fc * 2 ** (-0.5 / frac), fc * 2 ** (0.5 / frac)
        m = (f >= lo) & (f <= hi)
        out[i] = 10 * np.log10(np.mean(10 ** (mag[m] / 10))) if m.any() else mag[i]
    return out


def response(h, h_ref, nfft=1 << 15):
    H = np.fft.rfft(h, nfft) / (np.fft.rfft(h_ref, nfft) + 1e-12)
    f = np.fft.rfftfreq(nfft, 1 / FS)
    return f, 20 * np.log10(np.abs(H) + 1e-12)


def analyse(rec, man):
    from channels import metrics
    h, n_used, peaks = irs_from(rec, man)
    h_ref = reference_ir(man)
    f, mag_full = response(gate(h, GATE_MS), gate(h_ref, GATE_MS))
    keep = (f >= man["sweep"]["f1"]) & (f <= man["sweep"]["f2"])
    fq = np.geomspace(man["sweep"]["f1"], man["sweep"]["f2"], 240)
    mag = np.interp(fq, f[keep], smooth_octave(f[keep], mag_full[keep]))
    mag -= np.interp(1000.0, fq, mag)
    room = h[int(PRE_MS * 1e-3 * FS):]
    return dict(freqs_hz=fq.tolist(), mag_db=mag.tolist(), valid_from_hz=1000.0 / GATE_MS, gate_ms=GATE_MS,
                reps_used=n_used, peak_samples=peaks, t60_s=float(metrics.t60_s(room, FS)),
                drr_db=float(metrics.drr_db(room, FS)), normalised_at_hz=1000.0), h


def figure(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.2))
    f, m = np.array(r["freqs_hz"]), np.array(r["mag_db"])
    ok = f >= r["valid_from_hz"]
    ax.semilogx(f[ok], m[ok], color="#1F3A5F", lw=1.5, label="speaker + microphone (gated, 1/6 oct)")
    ax.semilogx(f[~ok], m[~ok], color="#1F3A5F", lw=1, ls=":", label=f"below {r['valid_from_hz']:.0f} Hz: not resolved")
    for lo, hi, c, lab in ((868, 6932, "#7A7A7A", "MFSK band"), (1600, 6400, "#3E6D8E", "W1/W2 band")):
        ax.axvspan(lo, hi, color=c, alpha=0.10, label=lab)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("dB re 1 kHz")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW / "sweep_1m.wav"
    if not path.exists():
        print(f"no sweep recording at {path}")
        return
    man = json.loads(MANIFEST.read_text())
    rec, fs = read_wav(path)
    r, _ = analyse(to_fs(rec, fs), man)
    r |= dict(recording=path.name, recording_sha256=sha256(path), fs_recording=fs,
              sweep_sha256=man["files"]["sweep.wav"]["sha256"], provenance=provenance())
    (DATA / "device_response.json").write_text(json.dumps(r, indent=1))
    (EXP3 / "figures").mkdir(exist_ok=True)
    figure(r, EXP3 / "figures" / "c5_device.pdf")
    band = [m for f, m in zip(r["freqs_hz"], r["mag_db"]) if 868 <= f <= 6932]
    print(f"{r['reps_used']} sweeps used; response in MFSK band {min(band):.1f}..{max(band):.1f} dB re 1 kHz; "
          f"room at 1 m: T60 {r['t60_s']:.2f} s, DRR {r['drr_db']:.1f} dB")


if __name__ == "__main__":
    main()
