"""LaTeX tables for sync_report.tex from data/sync/{port_check,diagnosis,variants}.json.

    uv run python experiment-2b/sync/report_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
D, T = EXP / "data" / "sync", EXP / "tables"


def pct(d):
    return f"{100 * d['pd']:.0f} [{100 * d['ci95'][0]:.0f}, {100 * d['ci95'][1]:.0f}]"


def main() -> None:
    T.mkdir(exist_ok=True)
    pc = json.loads((D / "port_check.json").read_text())
    rows = [r"\begin{tabular}{lrrrrrrl}", r"\toprule",
            r"WAV & \multicolumn{2}{c}{detected} & \multicolumn{2}{c}{exact} & \multicolumn{2}{c}{spurious} & differing fields\\",
            r" & page & port & page & port & page & port & \\", r"\midrule"]
    for c, v in pc.items():
        fields = sorted({d["field"] for d in v["field_differences"]})
        rows.append(f"{c.replace('_', ' ')} & {v['page_detected']} & {v['port_detected']} & {v['page_ok']} & "
                    f"{v['port_ok']} & {v['page_spurious']} & {v['port_spurious']} & "
                    f"{', '.join(fields) if fields else 'none'}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (T / "sync_port_check.tex").write_text("\n".join(rows) + "\n")

    dg = json.loads((D / "diagnosis.json").read_text())
    rows = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{4.3cm}rrrrr}", r"\toprule",
            r"Channel components & NCC median & NCC min--max & $>0.20$ & matched filter & $\sqrt{\text{window energy}}$\\",
            r"\midrule"]
    for k, v in dg["ablation"].items():
        rows.append(f"{k} & {v['ncc_median']:.3f} & {v['ncc_min']:.3f}--{v['ncc_max']:.3f} & "
                    f"{v['above_threshold']}/{v['n']} & {v['matched_filter_at_start_median']:.3f} & "
                    f"{v['sqrt_window_energy_median']:.3f}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (T / "sync_ablation.tex").write_text("\n".join(rows) + "\n")
    bm = dg["block_maxima"]
    (T / "sync_values.tex").write_text(
        f"\\newcommand{{\\roomChirpMax}}{{{bm['room_at_chirps']['max']:.3f}}}\n"
        f"\\newcommand{{\\roomElseMax}}{{{bm['room_elsewhere']['max']:.3f}}}\n"
        f"\\newcommand{{\\noiseBlockMax}}{{{bm['white_noise']['max']:.3f}}}\n"
        f"\\newcommand{{\\noiseMinutes}}{{{bm['white_noise']['minutes']}}}\n"
        f"\\newcommand{{\\recreateDiff}}{{{dg['recreated_room_max_abs_diff_vs_saved_wav']:.1e}}}\n")

    vv = json.loads((D / "variants.json").read_text())
    rows = [r"\begin{tabular}{l>{\raggedright\arraybackslash}p{4.2cm}rrrrrrr}", r"\toprule",
            r"ID & change & preamble & threshold & FA/h & sim 5 dB & MIT 5 dB & BUT 5 dB & legacy room\\",
            r" & & (ms) & & (test hour) & \multicolumn{3}{c}{$P_D$ \% [95\% CI], tuning rooms} & hits\\",
            r"\midrule"]
    for v in vv["variants"]:
        tu = v["tuning"]
        rows.append(f"{v['id']} & {v['change']} & {v['preamble_ms']:g} & {v['threshold']:.4f} & {v['fa_test_hour']} & "
                    f"{pct(tu['sim@5dB'])} & {pct(tu['mit@5dB'])} & {pct(tu['but@5dB'])} & "
                    f"{v['legacy']['hits']}/{v['legacy']['n']}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (T / "sync_variants.tex").write_text("\n".join(rows) + "\n")

    rows = [r"\begin{tabular}{l" + "r" * 9 + "}", r"\toprule",
            r"ID & \multicolumn{3}{c}{sim} & \multicolumn{3}{c}{MIT} & \multicolumn{3}{c}{BUT}\\",
            r" & 0 dB & 5 dB & 10 dB & 0 dB & 5 dB & 10 dB & 0 dB & 5 dB & 10 dB\\", r"\midrule"]
    for v in vv["variants"]:
        cells = [f"{100 * v['tuning'][f'{k}@{s:g}dB']['pd']:.0f}" for k in ("sim", "mit", "but") for s in vv["snrs_db"]]
        rows.append(f"{v['id']} & " + " & ".join(cells) + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (T / "sync_snr.tex").write_text("\n".join(rows) + "\n")

    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"ID & FA, calibration & FA, test & spurious per trial & previous preamble & spurious, legacy\\",
            r" & hour & hour & (5 dB, all tuning) & found (5 dB) & run (32 frames)\\",
            r"\midrule"]
    for v in vv["variants"]:
        n = sum(v["tuning"][f"{k}@5dB"]["n"] for k in ("sim", "mit", "but"))
        sp = sum(v["tuning"][f"{k}@5dB"]["spurious"] for k in ("sim", "mit", "but"))
        pv = sum(v["tuning"][f"{k}@5dB"].get("events_at_previous_preamble", 0) for k in ("sim", "mit", "but"))
        cal = "--" if v["fa_calibration_hour"] is None else v["fa_calibration_hour"]
        rows.append(f"{v['id']} & {cal} & {v['fa_test_hour']} & {sp / n:.2f} & {pv}/{n} & {v['legacy']['spurious']}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (T / "sync_fa.tex").write_text("\n".join(rows) + "\n")

    vals = []
    for v in vv["variants"]:
        if "fa_all_test_hours" in v:
            a = v["fa_all_test_hours"]
            vals.append(f"\\newcommand{{\\chosenFaHours}}{{{a['hours']}}}\n"
                        f"\\newcommand{{\\chosenFaEvents}}{{{a['events']}}}\n"
                        f"\\newcommand{{\\chosenFaRate}}{{{a['rate_per_hour']:.2f}}}\n"
                        f"\\newcommand{{\\chosenFaExtra}}{{{', '.join(map(str, v['fa_extra_hours']['counts']))}}}\n"
                        f"\\newcommand{{\\chosenId}}{{{v['id']}}}\n")
    for f in sorted(D.glob("miss_analysis_*.json")):
        m = json.loads(f.read_text())
        s = m["summary"]["but"]
        tag = m["variant"].replace("V", "")
        letter = "ABCDEFGHIJ"[int(tag)]
        vals.append(f"\\newcommand{{\\missBut{letter}}}{{{s['misses']}/{s['n']}}}\n"
                    f"\\newcommand{{\\missButLate{letter}}}{{{s['misses_where_strongest_tap_is_after_first_arrival']}}}\n"
                    f"\\newcommand{{\\hitsButTwenty{letter}}}{{{s['hits_if_tolerance_20ms']}/{s['n']}}}\n"
                    f"\\newcommand{{\\missButNoEvent{letter}}}{{{s['misses_without_any_event']}}}\n")
    (T / "sync_values2.tex").write_text("".join(vals))
    print("tables written")


if __name__ == "__main__":
    main()
