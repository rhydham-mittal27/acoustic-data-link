"""Build the channel bank (prompt B1).

    uv run python experiment-2b/scripts/build_bank.py            # IRs, metrics, figures
    uv run python experiment-2b/scripts/build_bank.py --split    # also write split.json once

Outputs
  data/derived/<channel_id>.npy   unit-energy IRs at 48 kHz (gitignored; rebuilt here)
  data/bank_index.json            every channel: type, room, distance, T60, DRR, valid band
  data/split.json                 tuning/test split by room (written once, never overwritten)
  figures/t60_hist.pdf, figures/drr_hist.pdf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from channels import bank, legacy, measured, metrics, rooms  # noqa: E402

FS = 48000
DATA = EXP / "data"
FIG = EXP / "figures"
SPLIT = DATA / "split.json"
SPLIT_SEED = 20261128
TUNE_FRACTION = 0.6       # author's choice, 28 Nov 2026 (charter proposal P6)
SUSPECT_T60_S = 0.05


def entry(cid, kind, room, distance, h_raw, fs_orig, valid_max_hz, extra=None):
    h48 = bank.normalise(h_raw)
    bank.DERIVED.mkdir(parents=True, exist_ok=True)
    np.save(bank.ir_path(cid), h48)
    e = dict(id=cid, kind=kind, room=room, distance_m=round(float(distance), 3),
             fs_original=fs_orig, valid_band_max_hz=valid_max_hz, n_samples=len(h48),
             t60_s=round(metrics.t60_s(h48, FS), 4), drr_db=round(metrics.drr_db(h48, FS), 2),
             drr_db_single_tap=round(metrics.drr_db(h48, FS, 0.0), 2))
    # Suspect: decay estimate below 50 ms, i.e. almost no reverberant energy recorded.
    e["suspect"] = bool(np.isfinite(e["t60_s"]) and e["t60_s"] < SUSPECT_T60_S)
    if extra:
        e.update(extra)
    return e


def build_entries() -> list[dict]:
    out = []
    # legacy (not LTI as a whole; its IR is stored only for metrics/DRR comparison)
    out.append(entry("legacy_ir", "legacy", "legacy", float("nan"), legacy.legacy_ir(),
                     FS, 24000, dict(note="IR inside experiment-2 channel(); channel itself is not LTI")))
    # simulated rooms
    for s in rooms.SIZES:
        for a in rooms.ABSORPTION:
            r = rooms.simulate(s, a)
            for d, h in r["irs"].items():
                out.append(entry(f"{r['room_id']}_d{d}", "sim", r["room_id"], d, h, FS, 24000,
                                 dict(dims_m=r["dims"], alpha=r["alpha"], max_order=r["max_order"],
                                      sabine_t60_s=round(r["sabine_t60"], 4))))
            print("sim", r["room_id"], flush=True)
    # MIT
    for m in measured.mit_entries():
        out.append(entry(m["id"], "mit", m["room"], m["distance_m"], measured.load_mit(m["path"]),
                         measured.MIT_FS, measured.MIT_FS // 2,
                         dict(label=m["label"], is_room=m["is_room"])))
    print("mit", sum(e["kind"] == "mit" for e in out), flush=True)
    # BUT (only if extracted)
    if measured.BUT_DIR.exists():
        for b in measured.but_entries():
            out.append(entry(b["id"], "but", b["room"], b["distance_m"], measured.load_but(b["path"]),
                             measured.BUT_FS, measured.BUT_FS // 2,
                             dict(label=b["label"], env_type=b["env_type"], is_room=True,
                                  meta_rt20_s=b["meta_rt20_s"])))
        print("but", sum(e["kind"] == "but" for e in out), flush=True)
    return out


def write_split(entries: list[dict]) -> None:
    if SPLIT.exists():
        raise SystemExit(f"{SPLIT} already exists and must never be changed. Not overwriting.")
    split = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 rule="split by room; all IRs of a room go to the same set; per channel type",
                 tune_fraction=TUNE_FRACTION, seed=SPLIT_SEED, sets={})
    for kind in ("sim", "mit", "but"):
        rms = sorted({e["room"] for e in entries if e["kind"] == kind and e.get("is_room", True)})
        if not rms:
            continue
        rng = random.Random(f"{SPLIT_SEED}-{kind}")
        shuffled = rms[:]
        rng.shuffle(shuffled)
        k = round(TUNE_FRACTION * len(shuffled))
        split["sets"][kind] = dict(tuning=sorted(shuffled[:k]), test=sorted(shuffled[k:]))
    excluded = sorted({e["room"] for e in entries if e["kind"] == "mit" and not e["is_room"]})
    split["excluded_not_rooms"] = excluded
    SPLIT.write_text(json.dumps(split, indent=1))
    print("split written", {k: (len(v["tuning"]), len(v["test"])) for k, v in split["sets"].items()})


def histograms(entries: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    leg = next(e for e in entries if e["kind"] == "legacy")
    groups = [("sim", "Simulated (pyroomacoustics)"), ("mit", "MIT IR Survey (rooms only)"),
              ("but", "BUT ReverbDB")]
    for key, fname, xlabel in [("drr_db", "drr_hist", "Direct-to-reverberant ratio (dB)"),
                               ("t60_s", "t60_hist", "T60 (s, from T20)")]:
        fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharex=True)
        allv = [e[key] for e in entries if np.isfinite(e[key]) and e["kind"] != "legacy"]
        bins = np.linspace(min(allv + [leg[key]]), max(allv + [leg[key]]), 30)
        for ax, (k, title) in zip(axes, groups):
            v = [e[key] for e in entries if e["kind"] == k and e.get("is_room", True) and np.isfinite(e[key])]
            ax.hist(v, bins=bins, color="#3E6D8E")
            ax.axvline(leg[key], color="#B35900", lw=1.5, label=f"legacy {leg[key]:.2f}")
            ax.set_title(f"{title} (n={len(v)})", fontsize=8)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7)
        axes[0].set_ylabel("count", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"{fname}.pdf")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="store_true")
    a = ap.parse_args()
    entries = build_entries()
    if a.split:
        write_split(entries)
    split = json.loads(SPLIT.read_text()) if SPLIT.exists() else None
    for e in entries:
        e["set"] = None
        if split and e["kind"] in split["sets"]:
            s = split["sets"][e["kind"]]
            e["set"] = "tuning" if e["room"] in s["tuning"] else "test" if e["room"] in s["test"] else None
    idx = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               python=platform.python_version(),
               split_sha256=hashlib.sha256(SPLIT.read_bytes()).hexdigest() if split else None,
               metric_definitions=dict(t60="pyroomacoustics measure_rt60, decay_db=20, from peak",
                                       drr=f"peak +/- {metrics.DIRECT_HALF_WINDOW_MS} ms vs later samples"),
               channels=entries)
    (DATA / "bank_index.json").write_text(json.dumps(idx, indent=1, default=str))
    histograms(entries)
    print("channels", len(entries))


if __name__ == "__main__":
    main()
