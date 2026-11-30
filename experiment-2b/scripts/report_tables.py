"""Write the LaTeX tables for channels_report.tex from bank_index.json and split.json.

    uv run python experiment-2b/scripts/report_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
DATA, TAB = EXP / "data", EXP / "tables"
NAMES = {"legacy": "Legacy (Exp.~2)", "sim": "Simulated rooms", "mit": "MIT IR Survey",
         "but": "BUT ReverbDB"}


def fmt(v, nd=2):
    return "--" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def main() -> None:
    idx = json.loads((DATA / "bank_index.json").read_text())
    ch = idx["channels"]
    split = json.loads((DATA / "split.json").read_text()) if (DATA / "split.json").exists() else None
    TAB.mkdir(exist_ok=True)

    rows = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
            r"Type & IRs & rooms & suspect & distance (m) & T60 median (s) & DRR median (dB) & valid to (kHz)\\",
            r"\midrule"]
    for k in ("legacy", "sim", "mit", "but"):
        v = [e for e in ch if e["kind"] == k and e.get("is_room", True)]
        if not v:
            continue
        d = [e["distance_m"] for e in v if e["distance_m"] == e["distance_m"]]
        dist = "--" if not d else (f"{min(d):.1f}" if min(d) == max(d) else f"{min(d):.1f}--{max(d):.1f}")
        rows.append(" & ".join([
            NAMES[k], str(len(v)), str(len({e["room"] for e in v})),
            str(sum(e.get("suspect", False) for e in v)), dist,
            fmt(float(np.nanmedian([e["t60_s"] for e in v]))),
            fmt(float(np.median([e["drr_db"] for e in v]))),
            fmt(min(e["valid_band_max_hz"] for e in v) / 1000, 0)]) + r"\\")
    excl = [e for e in ch if e["kind"] == "mit" and not e.get("is_room", True)]
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "bank_summary.tex").write_text("\n".join(rows) + "\n")

    leg = next(e for e in ch if e["kind"] == "legacy")
    (TAB / "legacy_values.tex").write_text(
        f"\\newcommand{{\\legacyTsixty}}{{{fmt(leg['t60_s'])}}}\n"
        f"\\newcommand{{\\legacyDRR}}{{{fmt(leg['drr_db'])}}}\n"
        f"\\newcommand{{\\legacyDRRtap}}{{{fmt(leg['drr_db_single_tap'])}}}\n"
        f"\\newcommand{{\\mitExcluded}}{{{len(excl)}}}\n"
        f"\\newcommand{{\\mitExcludedGroups}}{{{len({e['room'] for e in excl})}}}\n"
        f"\\newcommand{{\\nChannels}}{{{len(ch)}}}\n"
        + "".join(
            f"\\newcommand{{\\below{k.capitalize()}}}{{{sum(e['drr_db'] <= leg['drr_db'] for e in v)}/{len(v)}}}\n"
            for k in ("sim", "mit", "but")
            for v in [[e for e in ch if e["kind"] == k and e.get("is_room", True)]]
        )
        + "".join(
            f"\\newcommand{{\\below{k.capitalize()}Near}}{{{sum(e['drr_db'] <= leg['drr_db'] for e in v)}/{len(v)}}}\n"
            for k in ("sim", "but")
            for v in [[e for e in ch if e["kind"] == k and 1.0 <= e["distance_m"] <= 5.0]]
        )
        + "".join(
            f"\\newcommand{{\\nBut{name}}}{{{val}}}\n"
            for name, val in [("Irs", sum(e["kind"] == "but" for e in ch)),
                              ("Rooms", len({e["room"] for e in ch if e["kind"] == "but"}))]
        ))

    # simulated-room grid table
    sim = [e for e in ch if e["kind"] == "sim"]
    rows = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"Room & dims (m) & $\alpha$ & Sabine T60 & T60 @1 m & DRR @1 m & DRR @3 m & DRR @5 m\\",
            r"\midrule"]
    for room in sorted({e["room"] for e in sim}):
        v = {e["distance_m"]: e for e in sim if e["room"] == room}
        e1 = v[1.0]
        rows.append(" & ".join([room.replace("_", r"\_"), r"$\times$".join(f"{x:g}" for x in e1["dims_m"]),
                                f"{e1['alpha']:.2f}", fmt(e1["sabine_t60_s"]), fmt(e1["t60_s"]),
                                fmt(e1["drr_db"], 1), fmt(v[3.0]["drr_db"], 1), fmt(v[5.0]["drr_db"], 1)]) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "sim_grid.tex").write_text("\n".join(rows) + "\n")

    if split:
        rows = [r"\begin{tabular}{lrrrr}", r"\toprule",
                r"Type & tuning rooms & test rooms & tuning IRs & test IRs\\", r"\midrule"]
        for k, s in split["sets"].items():
            nt = sum(e["kind"] == k and e["room"] in s["tuning"] for e in ch)
            ns = sum(e["kind"] == k and e["room"] in s["test"] for e in ch)
            rows.append(f"{NAMES[k]} & {len(s['tuning'])} & {len(s['test'])} & {nt} & {ns}\\\\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "split_summary.tex").write_text("\n".join(rows) + "\n")
        # explicit room lists for sim and BUT (short); MIT lists live in split.json
        lines = []
        for k in ("sim", "but"):
            if k in split["sets"]:
                for which in ("tuning", "test"):
                    names = ", ".join(r.replace("_", r"\_\allowbreak{}") for r in split["sets"][k][which])
                    lines.append(f"\\item \\textbf{{{NAMES[k]}, {which}:}} {names}")
        (TAB / "split_rooms.tex").write_text("\n".join(lines) + "\n")
    print("tables written")


if __name__ == "__main__":
    main()
