"""Command line for the harness.

    uv run python -m sifi_eval frames --modem mfsk --channels bank:sim_M_a40_d3.0 \
        --snr 0 5 10 --frames 100 --seed 1 --out results.json
    uv run python -m sifi_eval session --channel legacy:room --out a3_room.json
    uv run python -m sifi_eval chrome --out chrome_vs_port.json

Modems: "exp2" (Experiment 2, browser-port decoder) or "mfsk" (prompt B3 modem; default
Config, or "mfsk-b3" for the configuration chosen in B3).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import harness, modems

ROOT = Path(__file__).resolve().parents[1]


def make_modem(name: str):
    if name == "exp2":
        return modems.Exp2Browser()
    if name == "mfsk":
        return modems.MFSK()
    if name == "mfsk-b3":
        from fec.modem import Config
        c = json.loads((ROOT / "experiment-2b" / "data" / "fec" / "choice.json").read_text())["chosen"]
        return modems.MFSK(Config(**{k: v for k, v in c.items() if k != "name"}))
    raise SystemExit(f"unknown modem {name}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="sifi_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--modem", default="mfsk")
    f.add_argument("--channels", nargs="+", required=True)
    f.add_argument("--snr", nargs="+", required=True, help="dB values, or 'none' for legacy channels")
    f.add_argument("--frames", type=int, default=100)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", required=True)
    s = sub.add_parser("session")
    s.add_argument("--channel", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    c = sub.add_parser("chrome")
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "frames":
        grid = [None if v.lower() == "none" else float(v) for v in a.snr]
        r = harness.evaluate(make_modem(a.modem), a.channels, grid, a.frames, a.seed)
    elif a.cmd == "session":
        r = harness.evaluate_session(modems.Exp2Browser(), a.channel, seed=a.seed)
    else:
        from . import chrome, meta, sifi_ref as ref
        clean, _ = ref.build_recording([(30, 15), (12, 4)], ref.MESSAGES[:2])
        y = ref.channel(clean, False, 0.05, seed=4)
        r = chrome.compare(y) | dict(probe="build_recording([(30,15),(12,4)], MESSAGES[:2]) + "
                                           "channel(room=False, noise=0.05, seed=4)",
                                     provenance=dict(git=meta.git_state(), versions=meta.versions()))
    harness.write_json(r, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
