"""C2 room comparison: W1/W2/W3 vs the B3 MFSK at equal goodput and equal power.

    uv run python experiment-3/rooms.py rake      # tuning: choose RAKE L per SS waveform
    uv run python experiment-3/rooms.py tuning    # tuning: all modems over the Eb/N0 grid
    uv run python experiment-3/rooms.py test      # test rooms ONCE (refuses a second run)

Equal goodput: every modem carries the same 66-bit payload and its nominal goodput
(66 bits / frame airtime) is within 5% of the B3 MFSK's (checked and stored).
Equal power: modems are compared at the same Eb/N0 per PAYLOAD bit, where Eb includes every
overhead (sync, pilots, FEC): Eb/N0 = SNR_occ * B * T / 66 (sifi_eval.snr.ebn0_db), so
SNR_occ = Eb/N0 - 10 log10(B T / 66) for each modem's own band B and airtime T.
Frames are produced and scored by sifi_eval.harness.run_frame (same noise draws for every
modem: rng = default_rng([seed, grid index, trial index])).

Pre-declared rules (written before any room result existed)
* RAKE: for each SS waveform choose L in {1, 2, 4, 8} with the lowest tuning FER on measured
  IRs at 1-5 m at Eb/N0 = 16 dB; ties -> smaller L.
* H2 power point: the lowest grid Eb/N0 at which the B3 MFSK reaches >= 90% exact frames on
  measured tuning IRs at 1-5 m (if none, the highest grid point).
* H2 challenger: the SS waveform with the lowest tuning FER (measured, 1-5 m) at that point;
  ties -> W1, W3, W2 order.
* H2 verdict (test rooms, measured IRs at 1-5 m, frame-level Wilson 95% intervals):
  supported if challenger FER upper bound < MFSK FER lower bound; not supported if MFSK FER
  upper bound < challenger FER lower bound; otherwise inconclusive.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import log10
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiment-2b"))

DATA = HERE / "data"
GRID = [8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]
RAKE_EBN0 = 16.0
RAKE_LS = [1, 2, 4, 8]
SEED = 3
WORKERS = 4
CHUNK = 25


def make(name: str, L: int | None = None):
    from modems import W1, W2, W3
    if name == "MFSK":
        from fec.modem import Config
        from sifi_eval import modems as sm
        c = json.loads((ROOT / "experiment-2b" / "data" / "fec" / "choice.json").read_text())["chosen"]
        return sm.MFSK(Config(**{k: v for k, v in c.items() if k != "name"}))
    kw = {} if L is None else dict(rake_l=L)
    return {"W1": W1, "W2": W2, "W3": W3}[name](coded=True, n_bits=66, **kw)


def airtime(m) -> float:
    return len(m.encode(np.zeros(m.n_bits, dtype=np.uint8))) / m.fs


def snr_for(m, ebn0_db: float) -> float:
    B = m.band_hz[1] - m.band_hz[0]
    return ebn0_db - 10 * log10(B * airtime(m) / m.n_bits)


def trial_set(which: str):
    sys.path.insert(0, str(ROOT / "experiment-2b" / "fec"))
    from fec import ablate
    return ablate.trial_set(which, but_every=3 if which == "tuning" else 1)


def run_chunk(name, L, grid, entries, offset):
    from sifi_eval import harness
    m = make(name, L)
    rows = []
    for gi, e_db in enumerate(grid):
        s = snr_for(m, e_db)
        for j, e in enumerate(entries):
            t = offset + j
            r = harness.run_frame(m, "bank:" + e["id"], s, np.random.default_rng([SEED, gi, t]))
            rows.append(dict(modem=name, L=L, ebn0_db=e_db, id=e["id"], kind=e["kind"],
                             distance_m=e["distance_m"], exact=r["bit_errors"] == 0, erased=r["erased"],
                             bit_errors=r["bit_errors"], airtime_s=r["airtime_s"]))
    return rows


def run(jobs, entries):
    tasks = [(n, L, g, entries[i:i + CHUNK], i) for n, L, g in jobs for i in range(0, len(entries), CHUNK)]
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(run_chunk, *t) for t in tasks]
        return [r for f in futs for r in f.result()]


GROUPS = {
    "measured_1to5m": lambda q: q["kind"] in ("mit", "but") and 1.0 <= q["distance_m"] <= 5.0,
    "sim_1to5m": lambda q: q["kind"] == "sim" and 1.0 <= q["distance_m"] <= 5.0,
    "all": lambda q: True,
}


def summarise(rows, nbits=66):
    from sifi_eval.harness import wilson
    out = {}
    keys = sorted({(r["modem"], r["L"], r["ebn0_db"]) for r in rows}, key=lambda k: (k[0], k[1] or 0, k[2]))
    for mo, L, e in keys:
        sel = [r for r in rows if r["modem"] == mo and r["L"] == L and r["ebn0_db"] == e]
        for g, f in GROUPS.items():
            r = [q for q in sel if f(q)]
            n = len(r)
            if not n:
                continue
            ex = sum(q["exact"] for q in r)
            errs = sum(nbits if q["erased"] else q["bit_errors"] for q in r)
            air = sum(q["airtime_s"] for q in r)
            fer_ci = wilson(n - ex, n)
            out.setdefault(f"{mo}|L{L}|{e:g}", {})[g] = dict(
                n=n, exact=ex, fer=(n - ex) / n, fer_ci95=fer_ci, erasures=sum(q["erased"] for q in r),
                undetected=sum((not q["erased"]) and q["bit_errors"] > 0 for q in r),
                ber=errs / (n * nbits), ber_ci95=wilson(errs, n * nbits),
                goodput_bps=ex * nbits / air,
                goodput_ci95_bps=[(1 - fer_ci[1]) * n * nbits / air, (1 - fer_ci[0]) * n * nbits / air])
    return out


def provenance():
    from sifi_eval import meta
    return dict(git=meta.git_state(), versions=meta.versions())


def equal_goodput_check():
    mf = make("MFSK")
    ref = mf.n_bits / airtime(mf)
    rows = {}
    for n in ("MFSK", "W1", "W2", "W3"):
        m = make(n)
        g = m.n_bits / airtime(m)
        rows[n] = dict(name=m.name, airtime_s=airtime(m), nominal_goodput_bps=g, band_hz=list(m.band_hz),
                       ratio_to_mfsk=g / ref)
    ok = all(abs(v["ratio_to_mfsk"] - 1) <= 0.05 for v in rows.values())
    return dict(modems=rows, within_5_percent=ok)


def main(stage: str) -> None:
    DATA.mkdir(exist_ok=True)
    if stage == "rake":
        entries = trial_set("tuning")
        rows = run([(n, L, [RAKE_EBN0]) for n in ("W1", "W2", "W3") for L in RAKE_LS], entries)
        summ = summarise(rows)
        choice = {}
        for n in ("W1", "W2", "W3"):
            fer = {L: summ[f"{n}|L{L}|{RAKE_EBN0:g}"]["measured_1to5m"]["fer"] for L in RAKE_LS}
            best = min(RAKE_LS, key=lambda L: (fer[L], L))
            choice[n] = dict(L=best, fer_by_L=fer)
        (DATA / "rake_choice.json").write_text(json.dumps(dict(
            rule="min tuning FER (measured 1-5 m) at Eb/N0 16 dB; ties -> smaller L", choice=choice,
            n_trials=len(entries), summary=summ, provenance=provenance()), indent=1))
        print(json.dumps(choice, indent=1))
        return
    rk = json.loads((DATA / "rake_choice.json").read_text())["choice"]
    jobs = [("MFSK", None, GRID)] + [(n, rk[n]["L"], GRID) for n in ("W1", "W2", "W3")]
    if stage == "tuning":
        entries = trial_set("tuning")
        rows = run(jobs, entries)
        summ = summarise(rows)
        mf = [e for e in GRID if summ[f"MFSK|LNone|{e:g}"]["measured_1to5m"]["exact"]
              / summ[f"MFSK|LNone|{e:g}"]["measured_1to5m"]["n"] >= 0.90]
        point = min(mf) if mf else max(GRID)
        order = ["W1", "W3", "W2"]
        ch = min(order, key=lambda n: (summ[f"{n}|L{rk[n]['L']}|{point:g}"]["measured_1to5m"]["fer"], order.index(n)))
        res = dict(grid=GRID, n_trials=len(entries), equal_goodput=equal_goodput_check(), rake=rk,
                   h2_point_ebn0_db=point, h2_challenger=ch, summary=summ, rows=rows, provenance=provenance())
        (DATA / "rooms_tuning.json").write_text(json.dumps(res, indent=1))
        print("H2 point", point, "challenger", ch)
        return
    if stage == "test":
        out = DATA / "rooms_test.json"
        if out.exists():
            raise SystemExit(f"{out} exists: the test rooms have already been used once.")
        tun = json.loads((DATA / "rooms_tuning.json").read_text())
        entries = trial_set("test")
        rows = run(jobs, entries)
        summ = summarise(rows)
        p, ch = tun["h2_point_ebn0_db"], tun["h2_challenger"]
        a = summ[f"{ch}|L{rk[ch]['L']}|{p:g}"]["measured_1to5m"]
        b = summ[f"MFSK|LNone|{p:g}"]["measured_1to5m"]
        if a["fer_ci95"][1] < b["fer_ci95"][0]:
            verdict = "supported"
        elif b["fer_ci95"][1] < a["fer_ci95"][0]:
            verdict = "not supported"
        else:
            verdict = "inconclusive"
        res = dict(grid=GRID, n_trials=len(entries), h2=dict(point_ebn0_db=p, challenger=ch, challenger_L=rk[ch]["L"],
                                                             challenger_measured=a, mfsk_measured=b, verdict=verdict),
                   summary=summ, rows=rows, provenance=provenance())
        out.write_text(json.dumps(res, indent=1))
        print("H2:", verdict, "challenger FER", a["fer"], a["fer_ci95"], "MFSK FER", b["fer"], b["fer_ci95"])


if __name__ == "__main__":
    main(sys.argv[1])
