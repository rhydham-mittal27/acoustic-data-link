"""Macros for sifi_eval_report.tex from data/sifi_eval/*.json.

    uv run python experiment-2b/scripts/b4_values.py
"""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
D = EXP / "data" / "sifi_eval"


def main() -> None:
    out = []
    for c, tag in (("noise", "Noise"), ("heavy_noise", "Heavy"), ("room", "Room")):
        d = json.loads((D / f"a3_{c}.json").read_text())
        out.append(f"\\newcommand{{\\aThree{tag}}}{{{d['exact']}/{d['frames']}}}\n"
                   f"\\newcommand{{\\aThree{tag}FA}}{{{d['false_accepts']}}}\n"
                   f"\\newcommand{{\\aThree{tag}Spur}}{{{d['spurious_frames']}}}\n")
    commit = json.loads((D / "a3_noise.json").read_text())["provenance"]["git"]["commit"][:7]
    ch = json.loads((D / "chrome_vs_port.json").read_text())
    out.append(f"\\newcommand{{\\chromeSame}}{{{'yes' if ch['identical_decisions'] else 'no'}}}\n"
               f"\\newcommand{{\\chromeFrames}}{{{len(ch['page'])}}}\n"
               f"\\newcommand{{\\chromeOffset}}{{{ch['offset_s']:.3f}}}\n"
               f"\\newcommand{{\\harnessCommit}}{{{commit}}}\n")
    ex = json.loads((D / "example_b3.json").read_text())
    rows = [r"\begin{tabular}{rrrrrr}", r"\toprule",
            r"SNR$_\text{occ}$ (dB) & $E_b/N_0$ (dB) & frames & FER [95\% CI] & BER (erasures as errors) & goodput (b/s)\\",
            r"\midrule"]
    for p in ex["points"]:
        rows.append(f"{p['snr_occupied_db']:g} & {p['ebn0_db']:.1f} & {p['frames']} & {p['fer']:.2f} "
                    f"[{p['fer_ci95'][0]:.2f}, {p['fer_ci95'][1]:.2f}] & {p['ber_with_erasures']:.3g} & "
                    f"{p['goodput_bps']:.1f}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (EXP / "tables" / "b4_example.tex").write_text("\n".join(rows) + "\n")
    out.append(f"\\newcommand{{\\exModem}}{{{ex['modem']['name'].replace('_', chr(92) + '_')}}}\n"
               f"\\newcommand{{\\exBits}}{{{ex['modem']['n_bits']}}}\n"
               f"\\newcommand{{\\exBand}}{{{ex['modem']['band_hz'][0]:.1f}--{ex['modem']['band_hz'][1]:.1f}}}\n")
    (EXP / "tables" / "b4_values.tex").write_text("".join(out))
    print("written")


if __name__ == "__main__":
    main()
