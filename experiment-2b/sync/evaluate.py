"""Steps 3-4 of B2: test candidate sync fixes, one at a time, on the tuning set only.

    uv run python experiment-2b/sync/evaluate.py

For every variant:
  1. Threshold: from 1 hour of noise-only audio (calibration hour, seed CAL_SEED), set so the
     detector raises at most TARGET_FA_PER_HOUR false alarms in that hour (except V0, which keeps
     the page's fixed 0.20).
  2. False-alarm rate: counted on a second, independent hour of noise-only audio (seed TEST_SEED).
  3. P_D on the tuning set of the channel bank (simulated, MIT and BUT tuning rooms) at
     broadband SNR 0, 5 and 10 dB, and on the legacy Experiment 2 room channel.
Writes data/sync/variants.json.

Definitions
* A detection event is a run of consecutive 30 ms bins whose maximum statistic exceeds the
  threshold; its position is the arg-max inside the run.
* A hit is an event within +/- 2 ms of the true preamble start (transmit start plus the IR's
  strongest-tap delay). Events elsewhere in a trial are counted as spurious.
* Both statistics are scale-invariant, so noise-only calibration does not depend on the noise level.
"""
from __future__ import annotations

import json
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, max_len_seq

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP))
import sifi_ref as ref  # noqa: E402
from channels import bank  # noqa: E402

SR = 48000
AMP = ref.AMP
OUT = EXP / "data" / "sync"
BIN = int(0.030 * SR)              # 30 ms bins / event merge distance
HIT_TOL = int(0.002 * SR)          # +/- 2 ms
TARGET_FA_PER_HOUR = 1
CAL_SEED, TEST_SEED = 101, 202
import os  # noqa: E402
SMOKE = os.environ.get("SYNC_SMOKE") == "1"     # quick code check: 2 min of noise, 3 IRs per type
HOUR = (120 if SMOKE else 3600) * SR
CHUNK = 1 << 21
SNRS_DB = (0.0, 5.0, 10.0)
PAGE_THR = 0.20


# ---------------------------------------------------------------- preambles
def ramp(x, ms=5):
    r = int(ms * 1e-3 * SR)
    e = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    x = x.copy()
    x[:r] *= e
    x[-r:] *= e[::-1]
    return x


def chirp(dur, f0=900.0, f1=6900.0):
    t = np.arange(int(round(dur * SR))) / SR
    k = (f1 - f0) / dur
    return ramp(np.sin(2 * np.pi * (f0 * t + 0.5 * k * t * t)))


def pn(nbits=8, chip_rate=2000.0, fc=3900.0):
    """BPSK m-sequence (2^nbits - 1 chips), rectangular chips on a carrier inside 0.9-6.9 kHz."""
    seq = max_len_seq(nbits)[0] * 2.0 - 1.0
    spc = SR / chip_rate
    n = int(round(len(seq) * spc))
    chips = seq[(np.arange(n) / spc).astype(int)]
    t = np.arange(n) / SR
    return ramp(chips * np.sin(2 * np.pi * fc * t))


PREAMBLES = {
    "chirp120": lambda: chirp(0.120),
    "chirp480": lambda: chirp(0.480),
    "chirp120x3": lambda: np.concatenate([chirp(0.120), np.zeros(int(0.02 * SR))] * 2 + [chirp(0.120)]),
    "updown240": lambda: np.concatenate([chirp(0.120), chirp(0.120, 6900.0, 900.0)]),
    "pn255": lambda: pn(),
}

VARIANTS = [   # id, preamble, statistic, threshold rule, what changed (relative to V1 unless stated)
    ("V0", "chirp120", "ncc", "page", "Experiment 2 receiver as is (NCC, fixed threshold 0.20)"),
    ("V1", "chirp120", "ncc", "cal", "threshold from measured false-alarm rate (vs V0)"),
    ("V2", "chirp120", "cfar", "cal", "normalise by local correlator noise level (CFAR) instead of window energy"),
    ("V3", "chirp480", "ncc", "cal", "longer chirp: 480 ms"),
    ("V4", "chirp120x3", "ncc", "cal", "repeated chirps: 3 x 120 ms, 20 ms gaps, one template"),
    ("V5", "updown240", "ncc", "cal", "up-chirp followed by down-chirp (240 ms)"),
    ("V6", "pn255", "ncc", "cal", "pseudo-noise preamble: 255-chip BPSK m-sequence, 2 kchip/s, 3.9 kHz"),
    # round 2 (after round-1 results): one change on top of the best round-1 variant V3
    ("V7", "chirp480", "cfar", "cal", "V3 + CFAR normalisation (round 2; one change vs V3)"),
]
EXTRA_FA_SEEDS = (303, 404, 505)   # 3 more independent noise hours for the chosen sync


# ---------------------------------------------------------------- statistics
CFAR_HALF = int(0.25 * SR)   # reference window each side
CFAR_GUARD = int(0.005 * SR)


def correlate(y, tpl):
    """corr[n] = sum_i y[n+i] tpl[i] for n in [0, len(y)-len(tpl)]."""
    return fftconvolve(y, tpl[::-1], mode="valid")


def stat(y, tpl, kind):
    y = np.asarray(y, dtype=np.float64)
    c = correlate(y, tpl)
    if kind == "ncc":
        c2 = np.concatenate([[0.0], np.cumsum(y * y)])
        e = c2[len(tpl):] - c2[: len(c2) - len(tpl)]
        e = e[: len(c)]
        return np.where(e > 1e-12, c / np.sqrt(np.maximum(e, 1e-300) * np.dot(tpl, tpl)), 0.0)
    if kind == "cfar":
        p = np.concatenate([[0.0], np.cumsum(c * c)])
        n = np.arange(len(c))
        lo1, hi1 = np.clip(n - CFAR_HALF, 0, len(c)), np.clip(n - CFAR_GUARD, 0, len(c))
        lo2, hi2 = np.clip(n + CFAR_GUARD + 1, 0, len(c)), np.clip(n + CFAR_HALF + 1, 0, len(c))
        cnt = (hi1 - lo1) + (hi2 - lo2)
        ref_p = (p[hi1] - p[lo1] + p[hi2] - p[lo2]) / np.maximum(cnt, 1)
        return np.where(ref_p > 0, c / np.sqrt(np.maximum(ref_p, 1e-300)), 0.0)
    raise ValueError(kind)


def bin_max(s):
    nb = len(s) // BIN
    v = s[: nb * BIN].reshape(nb, BIN)
    return v.max(axis=1), v.argmax(axis=1)


def events(s, thr):
    """(position, value) of each run of consecutive 30 ms bins above thr."""
    bm, ba = bin_max(s)
    above = bm > thr
    out = []
    i = 0
    while i < len(bm):
        if above[i]:
            j = i
            while j + 1 < len(bm) and above[j + 1]:
                j += 1
            k = i + int(np.argmax(bm[i:j + 1]))
            out.append((k * BIN + int(ba[k]), float(bm[k])))
            i = j + 1
        else:
            i += 1
    return out


def count_runs(bm, thr):
    a = bm > thr
    return int(a[0]) + int(np.sum(a[1:] & ~a[:-1])) if len(a) else 0


# ---------------------------------------------------------------- noise-only hours
def noise_hour_bins(tpl, kind, seed):
    """Bin maxima of the statistic over one hour of white noise (chunked, with overlap)."""
    rng = np.random.default_rng(seed)
    pad = len(tpl) + (2 * CFAR_HALF if kind == "cfar" else 0)
    prev = rng.standard_normal(pad)
    out = []
    done = 0
    while done < HOUR:
        n = min(CHUNK, HOUR - done)
        x = np.concatenate([prev, rng.standard_normal(n)])
        s = stat(x, tpl, kind)
        off = CFAR_HALF if kind == "cfar" else 0
        s = s[off: off + n]          # statistic for start positions done .. done+n
        out.append(s)
        prev = x[-pad:]
        done += n
        if sum(len(o) for o in out) >= 64 * BIN:
            cat = np.concatenate(out)
            keep = (len(cat) // BIN) * BIN
            yield bin_max(cat[:keep])[0]
            out = [cat[keep:]]
    cat = np.concatenate(out)
    if len(cat) >= BIN:
        yield bin_max(cat[: (len(cat) // BIN) * BIN])[0]


def hour_bins(tpl, kind, seed):
    return np.concatenate(list(noise_hour_bins(tpl, kind, seed)))


def calibrate(bm):
    """Smallest threshold with at most TARGET_FA_PER_HOUR events in the calibration hour."""
    cand = np.sort(bm)[::-1][: 200]
    last_ok = float(cand[0])          # threshold at the largest bin maximum: 0 events
    for t in cand:
        if count_runs(bm, t) <= TARGET_FA_PER_HOUR:
            last_ok = t
        else:
            break
    return float(last_ok)


# ---------------------------------------------------------------- trials
def frame(pre, msg, tone, gap):
    body = ref.mf.build_frame(msg, tone, gap, SR)[int(round(ref.mf.CHIRP_S * SR)):]
    return np.concatenate([pre, body]) * AMP


def trial_audio(pre):
    prev = frame(pre, ref.MESSAGES[3], 30, 15)
    tgt = frame(pre, ref.MESSAGES[0], 30, 15)
    lead = np.zeros(int(0.3 * SR))
    gap = np.zeros(int(0.6 * SR))
    x = np.concatenate([lead, prev, gap, tgt, np.zeros(int(0.3 * SR))])
    t0 = len(lead) + len(prev) + len(gap)
    return x, t0, len(tgt)


PREV_START = int(0.3 * SR)          # the previous frame's (real) preamble in every trial
PREV_TOL = int(0.020 * SR)


def run_trial(x, t0, ntgt, h, snr_db, tpl, kind, thr, seed):
    """Returns (hit, spurious events excluding the previous frame's preamble, events at that preamble)."""
    y = fftconvolve(x, h)
    d = int(np.argmax(np.abs(h)))
    sig = y[t0 + d: t0 + d + ntgt]
    noise = np.random.default_rng(seed).standard_normal(len(y))
    noise *= sqrt(np.mean(sig ** 2) / (np.mean(noise ** 2) * 10 ** (snr_db / 10)))
    s = stat(y + noise, tpl, kind)
    ev = events(s, thr)
    true = t0 + d
    hits = [e for e in ev if abs(e[0] - true) <= HIT_TOL]
    at_prev = [e for e in ev if abs(e[0] - (PREV_START + d)) <= PREV_TOL]
    return bool(hits), len(ev) - len(hits) - len(at_prev), len(at_prev)


def legacy_eval(pre, tpl, kind, thr):
    """Exp. 2 style recording (8 speeds x 4 messages) with this preamble, through channel(room)."""
    parts, starts, t = [np.zeros(SR)], [], SR
    for tone, gap in ref.SPEEDS:
        for msg in ref.MESSAGES:
            f = frame(pre, msg, tone, gap)
            starts.append(t)
            parts += [f, np.zeros(int(0.6 * SR))]
            t += len(f) + int(0.6 * SR)
    x = np.concatenate(parts + [np.zeros(SR)])
    y = ref.channel(x, True, 0.02, seed=0)
    ev = events(stat(y, tpl, kind), thr)
    hit = sum(any(abs(e[0] - s) <= HIT_TOL for e in ev) for s in starts)
    spur = sum(not any(abs(e[0] - s) <= HIT_TOL for s in starts) for e in ev)
    return hit, len(starts), spur


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def extra_fa(vid: str) -> None:
    """Count false alarms of one evaluated variant on EXTRA_FA_SEEDS hours; store in variants.json."""
    path = OUT / "variants.json"
    res = json.loads(path.read_text())
    v = next(q for q in res["variants"] if q["id"] == vid)
    tpl = PREAMBLES[v["preamble"]]().astype(np.float64)
    counts = [count_runs(hour_bins(tpl, v["statistic"], s), v["threshold"]) for s in EXTRA_FA_SEEDS]
    hours = 1 + len(counts)
    total = v["fa_test_hour"] + sum(counts)
    v["fa_extra_hours"] = dict(seeds=list(EXTRA_FA_SEEDS), counts=counts)
    v["fa_all_test_hours"] = dict(hours=hours, events=total, rate_per_hour=total / hours)
    path.write_text(json.dumps(res, indent=1))
    print(vid, "extra FA", counts, "total", total, "in", hours, "h")


def main(only: list[str] | None = None) -> None:
    split = json.loads((EXP / "data" / "split.json").read_text())
    idx = bank.index()["channels"]
    tuning = [e for e in idx if e["kind"] in split["sets"] and e.get("set") == "tuning"]
    print("tuning IRs:", {k: sum(e["kind"] == k for e in tuning) for k in ("sim", "mit", "but")}, flush=True)
    irs = {e["id"]: bank.load_ir(e["id"]) for e in tuning}
    path = OUT / ("variants_smoke.json" if SMOKE else "variants.json")
    if only and path.exists():
        results = json.loads(path.read_text())
        results["variants"] = [q for q in results["variants"] if q["id"] not in only]
    else:
        results = dict(target_fa_per_hour=TARGET_FA_PER_HOUR, cal_seed=CAL_SEED, test_seed=TEST_SEED,
                       hit_tolerance_ms=HIT_TOL / SR * 1000, bin_ms=BIN / SR * 1000, snrs_db=SNRS_DB,
                       split_sha256=bank.index().get("split_sha256"), variants=[])
    for vid, pre_name, kind, rule, what in VARIANTS:
        if only and vid not in only:
            continue
        t_start = time.time()
        pre = PREAMBLES[pre_name]()
        tpl = pre.astype(np.float64)
        cal_bm = hour_bins(tpl, kind, CAL_SEED) if rule == "cal" else None
        thr = PAGE_THR if rule == "page" else calibrate(cal_bm)
        test_bm = hour_bins(tpl, kind, TEST_SEED)
        fa_test = count_runs(test_bm, thr)
        x, t0, ntgt = trial_audio(pre)
        per = {}
        for snr in SNRS_DB:
            for kindset in ("sim", "mit", "but"):
                ids = [e["id"] for e in tuning if e["kind"] == kindset][: 3 if SMOKE else None]
                hits = spur = prev = 0
                for i, cid in enumerate(ids):
                    hit, sp, pv = run_trial(x, t0, ntgt, irs[cid], snr, tpl, kind, thr, seed=1000 + i)
                    hits += hit
                    spur += sp
                    prev += pv
                lo, hi = wilson(hits, len(ids))
                per[f"{kindset}@{snr:g}dB"] = dict(hits=hits, n=len(ids), pd=hits / len(ids),
                                                    ci95=[lo, hi], spurious=spur, events_at_previous_preamble=prev)
        lh, ln, ls = legacy_eval(pre, tpl, kind, thr)
        v = dict(id=vid, preamble=pre_name, statistic=kind, threshold_rule=rule, change=what,
                 preamble_ms=round(len(pre) / SR * 1000, 1), threshold=thr,
                 fa_calibration_hour=(count_runs(cal_bm, thr) if cal_bm is not None else None),
                 fa_test_hour=fa_test, noise_hours_tested=1,
                 tuning=per, legacy=dict(hits=lh, n=ln, pd=lh / ln, ci95=list(wilson(lh, ln)), spurious=ls),
                 seconds=round(time.time() - t_start, 1))
        results["variants"].append(v)
        results["variants"].sort(key=lambda q: int(q["id"][1:]))
        print(vid, pre_name, kind, f"thr={thr:.4f}", f"FA/h={fa_test}",
              {k: f"{d['hits']}/{d['n']}" for k, d in per.items() if k.endswith("5dB")},
              f"legacy {lh}/{ln}", f"{v['seconds']}s", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    # evaluate.py                -> all variants
    # evaluate.py V7             -> only V7 (merged into variants.json)
    # evaluate.py --extra-fa V3  -> 3 more noise hours for V3
    if sys.argv[1:2] == ["--extra-fa"]:
        extra_fa(sys.argv[2])
    else:
        main(sys.argv[1:] or None)
