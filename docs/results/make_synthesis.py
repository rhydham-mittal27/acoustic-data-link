"""F1: collect every number of results_synthesis.tex from the result JSON files.

    uv run python docs/results/make_synthesis.py

Writes docs/results/synthesis.json (each value with its source file and key path; derived values with the
formula and their inputs) and docs/results/synthesis_values.tex (one LaTeX macro per value). The report uses
only these macros for numbers, so every number has a JSON source.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ENTRIES: dict[str, dict] = {}
_cache: dict[str, object] = {}


def load(rel: str):
    if rel not in _cache:
        _cache[rel] = json.loads((ROOT / rel).read_text())
    return _cache[rel]


def get(rel: str, *keys):
    v = load(rel)
    for k in keys:
        v = v[k]
    return v


def put(name: str, value: float, fmt: str, source: str, key: str, note: str = ""):
    disp = fmt.format(value)
    ENTRIES[name] = dict(display=disp, value=value, source=source, key=key, note=note)
    return value


def pct(name, rel, keys, note="", dp=1):
    v = get(rel, *keys)
    return put(name, 100 * v, "{:.%df}" % dp, rel, "/".join(map(str, keys)) + " x100", note)


def num(name, rel, keys, fmt="{:.1f}", note=""):
    return put(name, get(rel, *keys), fmt, rel, "/".join(map(str, keys)), note)


def newcombe(p1, l1, u1, p2, l2, u2):
    """Difference p1 - p2 with the square-and-add combination of the two Wilson intervals."""
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def diff(prefix, rel1, k1, rel2, k2, note):
    """Store p1 - p2 (percentage points) and its interval; k1/k2 point to dicts with 'fer'/'p' and ci95."""
    a, b = get(rel1, *k1), get(rel2, *k2)
    pa = a.get("fer", a.get("p", a.get("per", a.get("pd"))))
    pb = b.get("fer", b.get("p", b.get("per", b.get("pd"))))
    ca = a.get("fer_ci95", a.get("ci95", a.get("per_ci95")))
    cb = b.get("fer_ci95", b.get("ci95", b.get("per_ci95")))
    d, lo, hi = newcombe(pa, ca[0], ca[1], pb, cb[0], cb[1])
    src = f"derived: {rel1}:{'/'.join(map(str, k1))} minus {rel2}:{'/'.join(map(str, k2))}"
    put(prefix, 100 * d, "{:+.1f}", src, "difference x100", note)
    put(prefix + "Lo", 100 * lo, "{:+.1f}", src, "Newcombe lower x100", note)
    put(prefix + "Hi", 100 * hi, "{:+.1f}", src, "Newcombe upper x100", note)


def main():
    # ------------------------------------------------------------- charter thresholds (not results)
    ch = "docs/charter/sifi_charter.tex"
    for n, v in (("thrHone", 90), ("thrPfour", 0.10), ("thrPfa", 0.01), ("thrBer", 1e-3), ("thrHfour", 3)):
        ENTRIES[n] = dict(display={"thrPfour": "0.10", "thrPfa": "0.01", "thrBer": "10^{-3}"}.get(n, str(v)),
                          value=v, source=ch, key="charter threshold (text)", note="charter, not a result")

    # ------------------------------------------------------------- definitions printed in the text (not results)
    lib = "docs/prompt_library/acoustic_data_link_prompt_library.tex"
    defs = {
        "ci_level_pct": (95, "metric rule: 95% Wilson intervals", ch),
        "stop_errors": (100, "stopping rule: at least 100 errors", ch),
        "stop_bits": (1e6, "stopping rule: 10^6 bits", ch),
        "spot_checks": (10, "F1 acceptance check: 10 spot-checked numbers", lib),
        "janus_band_khz": ([9.44, 13.6], "charter JANUS-like band", ch),
        "watermark_band_khz": ([10, 18], "NOF1/NCS1 band, Watermark readme (quoted in the D5 report)",
                               "experiment-4/d5_report.tex"),
        "e1_tag_bits": (32, "E1 tag length", "security/adl_secure.py (TAG_BYTES = 4)"),
        "charter_version": (0.1, "charter version v0.1", ch),
    }
    for k, (v, note, src) in defs.items():
        ENTRIES["def_" + k] = dict(display=str(v), value=v, source=src, key="definition", note=note)
    ENTRIES["def_stop_bits"]["display"] = "10^{6}"
    # grid points named in the text
    num("gridCThreeTop", "experiment-3/data/c3/summary.json", ("grid", 6), "{:.0f}")
    num("gridCThreeLow", "experiment-3/data/c3/summary.json", ("grid", 0), "{:.0f}")
    num("gridCFourJsr", "experiment-3/data/c4/summary.json", ("room_grid", 5), "{:.0f}")
    num("gridDFiveSeventeen", "experiment-4/data/d5_results.json", ("ebn0_grid_db", 5), "{:.0f}")
    num("gridDFiveTwenty", "experiment-4/data/d5_results.json", ("ebn0_grid_db", 6), "{:.0f}")
    band = [x / 1000 for x in get("experiment-4/data/d5_payloads.json", "band_hz")]
    ENTRIES["def_d5_band_khz"] = dict(display=f"{band[0]:.2f}--{band[1]:.2f}", value=band,
                                      source="experiment-4/data/d5_payloads.json", key="band_hz / 1000",
                                      note="D5 band in kHz")

    # ------------------------------------------------------------- H1 (B3 test run)
    b3 = "experiment-2b/data/fec/test_result.json"
    m = ("summary", "measured_1to5m")
    num("hOneExact", b3, m + ("exact",), "{:d}")
    num("hOneN", b3, m + ("n",), "{:d}")
    pct("hOneP", b3, m + ("p",))
    put("hOneLo", 100 * get(b3, *m, "ci95")[0], "{:.1f}", b3, "summary/measured_1to5m/ci95/0 x100")
    put("hOneHi", 100 * get(b3, *m, "ci95")[1], "{:.1f}", b3, "summary/measured_1to5m/ci95/1 x100")
    p, (lo, hi) = get(b3, *m, "p"), get(b3, *m, "ci95")
    src = f"derived: {b3}:summary/measured_1to5m minus 0.90"
    put("hOneD", 100 * (p - 0.9), "{:+.1f}", src, "p - 0.90, x100")
    put("hOneDLo", 100 * (lo - 0.9), "{:+.1f}", src, "ci95 lower - 0.90, x100")
    put("hOneDHi", 100 * (hi - 0.9), "{:+.1f}", src, "ci95 upper - 0.90, x100")
    s = ("summary", "sim_1to5m")
    num("hOneSimExact", b3, s + ("exact",), "{:d}")
    num("hOneSimN", b3, s + ("n",), "{:d}")
    pct("hOneSimP", b3, s + ("p",))
    put("hOneSimLo", 100 * get(b3, *s, "ci95")[0], "{:.1f}", b3, "summary/sim_1to5m/ci95/0 x100")
    num("hOneTrials", b3, ("n_trials",), "{:d}")
    # where the measured 1-5 m failures are: BUT room L227 (a stairway) versus all other measured rooms
    rows = [r for r in get(b3, "rows") if r["kind"] in ("but", "mit") and r["distance_m"] is not None
            and 1.0 <= r["distance_m"] <= 5.0]
    fails = [r for r in rows if not r["exact"]]
    l227 = [r for r in fails if r["id"].startswith("but_L227")]
    src = f"derived: {b3}:rows (kind but/mit, distance 1-5 m), grouped by room id"
    put("hOneFailAll", len(fails), "{:d}", src, "failed frames, measured 1-5 m")
    put("hOneFailLtwo", len(l227), "{:d}", src, "failed frames in BUT room L227")
    put("hOneFailLtwoNotSynced", sum(r["reason"] == "not synced" for r in l227), "{:d}", src,
        "L227 failures with reason 'not synced'")

    # ------------------------------------------------------------- H2 (C2 test rooms)
    c2 = "experiment-3/data/rooms_test.json"
    num("hTwoPoint", c2, ("h2", "point_ebn0_db"), "{:.0f}")
    num("hTwoN", c2, ("h2", "challenger_measured", "n"), "{:d}")
    for tag, k in (("Ch", "challenger_measured"), ("Mf", "mfsk_measured")):
        pct(f"hTwo{tag}Fer", c2, ("h2", k, "fer"))
        put(f"hTwo{tag}Lo", 100 * get(c2, "h2", k, "fer_ci95")[0], "{:.1f}", c2, f"h2/{k}/fer_ci95/0 x100")
        put(f"hTwo{tag}Hi", 100 * get(c2, "h2", k, "fer_ci95")[1], "{:.1f}", c2, f"h2/{k}/fer_ci95/1 x100")
        num(f"hTwo{tag}Gp", c2, ("h2", k, "goodput_bps"), "{:.2f}")
    diff("hTwoD", c2, ("h2", "challenger_measured"), c2, ("h2", "mfsk_measured"), "W1 minus MFSK frame error rate")

    # ------------------------------------------------------------- H3 (C3)
    c3 = "experiment-3/data/c3/summary.json"
    for w, wn in (("W1", "Wone"), ("W2", "Wtwo"), ("W3", "Wthree")):
        base = ("modems", w, "points", "32.0", "detectors")
        pct(f"hThreeCnn{wn}", c3, base + ("cnn", "pd"), dp=0)
        put(f"hThreeCnn{wn}Lo", 100 * get(c3, *base, "cnn", "ci95")[0], "{:.0f}", c3, "/".join(base) + "/cnn/ci95/0 x100")
        put(f"hThreeCnn{wn}Hi", 100 * get(c3, *base, "cnn", "ci95")[1], "{:.0f}", c3, "/".join(base) + "/cnn/ci95/1 x100")
        pct(f"hThreeEw{wn}", c3, base + ("energy_wide", "pd"), dp=1)
        put(f"hThreeEw{wn}Hi", 100 * get(c3, *base, "energy_wide", "ci95")[1], "{:.1f}", c3,
            "/".join(base) + "/energy_wide/ci95/1 x100")
        pct(f"hThreeBob{wn}", c3, ("modems", w, "bob", "32.0", "fer"), dp=1)
        pct(f"hThreePfaCnn{wn}", c3, ("modems", w, "realised_pfa", "cnn", "pfa"), dp=1)
    pct("hThreeMfskCnnEight", c3, ("modems", "MFSK", "points", "8.0", "detectors", "cnn", "pd"), dp=0)
    num("hThreeNone", c3, ("n_h1_per_point",), "{:d}")
    num("hThreeNzero", c3, ("n_h0_test",), "{:d}")

    # ------------------------------------------------------------- RQ4 (C4)
    c4 = "experiment-3/data/c4/summary.json"
    for k, nm in (("W3|bandnoise", "WthreeBn"), ("W1|bandnoise", "WoneBn"), ("W2|bandnoise", "WtwoBn"),
                  ("W3|tone", "WthreeTone")):
        num(f"rqFourMeas{nm}", c4, ("margins", k, "measured_synced"))
        num(f"rqFourTheo{nm}", c4, ("margins", k, "theory"))
        put(f"rqFourGap{nm}", get(c4, "margins", k, "measured_synced") - get(c4, "margins", k, "theory"), "{:+.1f}",
            f"derived: {c4}:margins/{k} measured_synced minus theory", "dB")
    for k, nm in (("W3|bandnoise", "WthreeBn"), ("W1|bandnoise", "WoneBn")):
        num(f"rqFourCone{nm}", c4, ("margins", k, "c1_prediction"))
    for w, nm in (("MFSK", "Mfsk"), ("W1", "Wone"), ("W2", "Wtwo"), ("W3", "Wthree")):
        for j, jn in (("bandnoise", "Bn"), ("tone", "Tone"), ("sweep_fast", "Sw")):
            num(f"rqFourRoom{nm}{jn}", c4, ("margins", f"rooms|{w}|{j}", "jsr_fer_50"))
    rows = {w: {r["jsr_db"]: i for i, r in enumerate(get(c4, "rooms", w, "bandnoise"))} for w in ("MFSK", "W3", "W1")}
    i10 = rows["MFSK"][10.0]
    for w, nm in (("MFSK", "Mfsk"), ("W3", "Wthree"), ("W1", "Wone")):
        k = ("rooms", w, "bandnoise", rows[w][10.0])
        pct(f"rqFourFer{nm}", c4, k + ("fer",), dp=0)
        put(f"rqFourFer{nm}Lo", 100 * get(c4, *k, "fer_ci95")[0], "{:.0f}", c4, "/".join(map(str, k)) + "/fer_ci95/0 x100")
        put(f"rqFourFer{nm}Hi", 100 * get(c4, *k, "fer_ci95")[1], "{:.0f}", c4, "/".join(map(str, k)) + "/fer_ci95/1 x100")
    num("rqFourN", c4, ("rooms", "MFSK", "bandnoise", i10, "n"), "{:d}")
    diff("rqFourD", c4, ("rooms", "W3", "bandnoise", rows["W3"][10.0]), c4, ("rooms", "MFSK", "bandnoise", i10),
         "W3 minus MFSK frame error rate, band noise, JSR 10 dB, rooms")
    put("rqFourPg", 10 * math.log10(63), "{:.1f}", "derived: experiment-3/design_numbers.json (N = 63 chips)",
        "10 log10(63)", "processing gain used by C1")

    # ------------------------------------------------------------- RQ5 (D4 simulation, D5 Watermark)
    d4 = "experiment-4/data/d4_results.json"
    for w, nm in (("JANUS-like", "J"), ("W1", "Wone"), ("W2", "Wtwo"), ("W3", "Wthree")):
        for lv, ln in (("95", "A"), ("105", "B")):
            k = ("pooled", w, lv)
            num(f"rqFiveGp{nm}{ln}", d4, k + ("goodput_bps",), "{:.1f}")
            put(f"rqFiveGp{nm}{ln}Lo", get(d4, *k, "goodput_ci95_bps")[0], "{:.1f}", d4, "/".join(k) + "/goodput_ci95_bps/0")
            put(f"rqFiveGp{nm}{ln}Hi", get(d4, *k, "goodput_ci95_bps")[1], "{:.1f}", d4, "/".join(k) + "/goodput_ci95_bps/1")
            pct(f"rqFiveFer{nm}{ln}", d4, k + ("fer",), dp=1)
            put(f"rqFiveFer{nm}{ln}Lo", 100 * get(d4, *k, "fer_ci95")[0], "{:.1f}", d4, "/".join(k) + "/fer_ci95/0 x100")
            put(f"rqFiveFer{nm}{ln}Hi", 100 * get(d4, *k, "fer_ci95")[1], "{:.1f}", d4, "/".join(k) + "/fer_ci95/1 x100")
    num("rqFiveFrames", d4, ("pooled", "W1", "95", "frames"), "{:d}")
    num("rqFiveFramesPer", d4, ("frames",), "{:d}")
    # ratio of pooled goodputs (point estimates)
    for lv, ln in (("95", "A"), ("105", "B")):
        g = {w: get(d4, "pooled", w, lv, "goodput_bps") for w in ("JANUS-like", "W1", "W2", "W3")}
        r = [g["JANUS-like"] / g[w] for w in ("W1", "W2", "W3")]
        src = f"derived: {d4}:pooled/*/{lv}/goodput_bps, JANUS-like divided by W1, W2, W3"
        put(f"rqFiveRatioMin{ln}", min(r), "{:.1f}", src, "min ratio")
        put(f"rqFiveRatioMax{ln}", max(r), "{:.1f}", src, "max ratio")
    # what P5's H5 would say: per (level, channel, range), is some RQ2 waveform's FER below the baseline's?
    cells = wins = 0
    for lv in ("95", "105"):
        for chn, rr in get(d4, "range", "JANUS-like", lv).items():
            for rng_, jr in rr.items():
                cells += 1
                wins += any(get(d4, "range", w, lv, chn, rng_)["fer"] < jr["fer"] for w in ("W1", "W2", "W3"))
    src = f"derived: {d4}:range/*/<level>/<channel>/<range>/fer"
    put("rqFiveCells", cells, "{:d}", src, "level x channel x range cells")
    put("rqFiveCellsWon", wins, "{:d}", src, "cells where some RQ2 waveform has a lower FER than JANUS-like")
    # D5 Watermark
    d5 = "experiment-4/data/d5_results.json"
    for s_, sn in (("janus_like", "J"), ("w2_bok", "Wtwo")):
        for c_, cn in (("NOF1", "Nof"), ("NCS1", "Ncs")):
            k = ("per", s_, c_, "17")
            pct(f"dFive{sn}{cn}", d5, k + ("per",), dp=1)
            put(f"dFive{sn}{cn}Lo", 100 * get(d5, *k, "per_ci95")[0], "{:.1f}", d5, "/".join(k) + "/per_ci95/0 x100")
            put(f"dFive{sn}{cn}Hi", 100 * get(d5, *k, "per_ci95")[1], "{:.1f}", d5, "/".join(k) + "/per_ci95/1 x100")
            num(f"dFive{sn}{cn}Pk", d5, ("per", s_, c_, "17", "packets"), "{:d}")
    pct("dFiveWtwoNcsTwenty", d5, ("per", "w2_bok", "NCS1", "20", "per"), dp=1)
    diff("dFiveDNcs", d5, ("per", "w2_bok", "NCS1", "17"), d5, ("per", "janus_like", "NCS1", "17"),
         "W2 minus JANUS-like packet error ratio, NCS1, 17 dB")
    diff("dFiveDNof", d5, ("per", "w2_bok", "NOF1", "17"), d5, ("per", "janus_like", "NOF1", "17"),
         "W2 minus JANUS-like packet error ratio, NOF1, 17 dB")

    # ------------------------------------------------------------- deviations: stopping rule, provenance
    low = tot = 0
    for w in ("JANUS-like", "W1", "W2", "W3"):
        for lv in ("95", "105"):
            for chn, rr in get(d4, "range", w, lv).items():
                for rng_, x in rr.items():
                    tot += 1
                    bits = x["n"] * get(d4, "modems", w, "payload_bits")
                    errs = round(x["ber"] * bits)
                    low += errs < 100 and bits < 1e6
    src = f"derived: {d4}:range/*/*/*/* n, ber and modems/*/payload_bits"
    put("devStopPoints", tot, "{:d}", src, "D4 range points")
    put("devStopLow", low, "{:d}", src, "D4 range points with < 100 bit errors and < 1e6 bits")
    dirty = []
    for rel in ("experiment-3/data/c3/thresholds.json", "experiment-3/data/c4/awgn.json",
                "experiment-3/data/c4/rooms.json", "experiment-4/data/d4_results.json", "experiment-4/data/d5_results.json"):
        if load(rel).get("provenance", {}).get("git", {}).get("dirty"):
            dirty.append(rel)
    put("devDirty", len(dirty), "{:d}", "derived: provenance/git/dirty of " + ", ".join(dirty), "files")
    num("devSplit", "experiment-2b/data/split.json", ("tune_fraction",), "{:.1f}")

    # ------------------------------------------------------------- surprises
    e1 = "security/data/e1_results.json"
    num("eOnePt", e1, ("budget", 0, "plaintext_bits"), "{:d}")
    num("eOneBudget", e1, ("budget", 0, "budget"), "{:d}")
    num("eOneOverhead", e1, ("budget", 0, "overhead_bits"), "{:d}")
    num("bThreeMitExact", b3, ("summary", "mit", "exact"), "{:d}")
    num("bThreeMitN", b3, ("summary", "mit", "n"), "{:d}")

    out = dict(generated_by="docs/results/make_synthesis.py", entries=ENTRIES, dirty_files=dirty)
    (OUT / "synthesis.json").write_text(json.dumps(out, indent=1))
    B = chr(92)
    import re
    bad = [k for k in ENTRIES if not k.startswith("def_") and not re.fullmatch(r"[A-Za-z]+", k)]
    if bad:
        raise SystemExit(f"macro names must be letters only: {bad}")
    (OUT / "synthesis_values.tex").write_text("".join(f"{B}newcommand{{{B}{k}}}{{{v['display']}}}\n"
                                                        for k, v in ENTRIES.items() if not k.startswith("def_")))
    print(len(ENTRIES), "values;", {k: ENTRIES[k]["display"] for k in list(ENTRIES)[:60]})


if __name__ == "__main__":
    main()
