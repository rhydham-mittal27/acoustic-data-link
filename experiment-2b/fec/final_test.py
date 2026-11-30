"""B3: run the chosen configuration ONCE on the TEST rooms.

    uv run python experiment-2b/fec/final_test.py

Reads data/fec/choice.json (written by ablate.py from tuning results only). Uses every test
IR (simulated, MIT and all BUT test IRs). Refuses to run if data/fec/test_result.json exists,
so the test set is used exactly once.

H1 (library wording): "> 90% exact frames on measured room impulse responses at 1-5 m".
Reported as written (point estimate), and also under the charter's open proposals
P1 (simulated rooms reported separately) and P2 (Wilson lower bound > 90%).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from fec import ablate  # noqa: E402

OUT = EXP / "data" / "fec" / "test_result.json"


def chunk_run(cfg_dict, entries, offset):
    from channels import bank
    from fec import link
    from fec.modem import Config
    cfg = Config(**{k: v for k, v in cfg_dict.items() if k != "name"})
    rows = []
    for i, e in enumerate(entries):
        r = link.trial(cfg, bank.load_ir(e["id"]), offset + i, seed=50_000 + offset + i)
        rows.append(dict(id=e["id"], kind=e["kind"], distance_m=e["distance_m"], exact=r["exact"],
                         reason=r["reason"], false_accept=r["false_accept"],
                         airtime_s=r["airtime_s"], info_bits=r["info_bits"]))
    return rows


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the test set has already been used once. Not running again.")
    choice = json.loads((EXP / "data" / "fec" / "choice.json").read_text())
    cfg = choice["chosen"]
    entries = ablate.trial_set("test", but_every=1)
    print("chosen:", cfg["name"], "test trials:", len(entries), flush=True)
    step = 40
    with ProcessPoolExecutor(max_workers=ablate.WORKERS) as ex:
        futs = [ex.submit(chunk_run, cfg, entries[i:i + step], i) for i in range(0, len(entries), step)]
        rows = [r for f in futs for r in f.result()]
    summ = {g: ablate.summarise(rows, sel) for g, sel in ablate.GROUPS.items()}
    m = summ["measured_1to5m"]
    s = summ["sim_1to5m"]
    h1 = dict(
        as_written=dict(rule="point estimate of exact frames, measured IRs 1-5 m, > 0.90",
                        p=m["p"], holds=m["p"] > 0.90),
        p2_wilson_lower_bound=dict(rule="Wilson lower bound > 0.90 (charter proposal P2, not approved)",
                                   lower=m["ci95"][0], holds=m["ci95"][0] > 0.90),
        p1_simulated_separately=dict(rule="simulated rooms 1-5 m, point estimate > 0.90 (proposal P1)",
                                     p=s["p"], holds=s["p"] > 0.90))
    res = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), config=cfg,
               n_trials=len(rows), summary=summ, h1=h1, rows=rows)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(summary={k: {kk: v[kk] for kk in ("exact", "n", "p", "ci95", "goodput_bps")}
                                   for k, v in summ.items()}, h1=h1), indent=1))


if __name__ == "__main__":
    main()
