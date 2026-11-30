"""Step 1 of B2: does the Python port make the same decisions as the browser page?

    uv run python experiment-2b/sync/check_port.py

Runs port.Receiver on SiFi experiment-2/wav/{noise,heavy_noise,room}.wav and compares,
frame by frame, with SiFi experiment-2/data/results_<cond>.json (headless Chrome).
Writes experiment-2b/data/sync/port_check.json.
"""
from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import port  # noqa: E402
import sifi_ref as ref  # noqa: E402

OUT = HERE.parent / "data" / "sync"


def read_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        assert w.getframerate() == 48000 and w.getsampwidth() == 2 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def match(plan, results):
    rows = []
    used = set()
    for p in plan:
        best = None
        for i, r in enumerate(results):
            d = abs(r["pos"] - p["start"])
            if i not in used and d < 0.05 and (best is None or d < best[0]):
                best = (d, i)
        row = dict(tone=p["tone"], gap=p["gap"], sent=p["text"], detected=best is not None)
        if best:
            used.add(best[1])
            r = results[best[1]]
            row.update(ok=r["ok"], reason=r["reason"], received=r["text"], sync=r["sync"],
                       timing_err_ms=round(1000 * best[0], 2))
        else:
            row.update(ok=False, reason="no chirp found", received="")
        rows.append(row)
    return rows, len(results) - len(used)


def main() -> None:
    _, plan = ref.build_recording(ref.SPEEDS, ref.MESSAGES)
    report = {}
    for cond in ("noise", "heavy_noise", "room"):
        x = read_wav(ref.WAVS / f"{cond}.wav")
        rx = port.Receiver()
        res = rx.run(x)
        rows, spurious = match(plan, res)
        saved = json.loads((ref.RESULTS / f"results_{cond}.json").read_text())
        diffs = []
        for a, b in zip(rows, saved["rows"]):
            for k in ("detected", "ok", "received", "sync"):
                if k in b and a.get(k) != b.get(k):
                    diffs.append(dict(sent=a["sent"], tone=a["tone"], gap=a["gap"], field=k,
                                      port=a.get(k), page=b.get(k)))
        report[cond] = dict(port_detected=sum(r["detected"] for r in rows), port_ok=sum(r["ok"] for r in rows),
                            page_detected=sum(r["detected"] for r in saved["rows"]),
                            page_ok=sum(r["ok"] for r in saved["rows"]),
                            port_spurious=spurious, page_spurious=saved["spurious_frames"],
                            n_frames=len(rows), field_differences=diffs,
                            identical_decisions=not diffs and spurious == saved["spurious_frames"])
        print(cond, {k: v for k, v in report[cond].items() if k != "field_differences"},
              "diffs:", diffs[:3], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "port_check.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
