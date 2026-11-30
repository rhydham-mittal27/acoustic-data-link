"""LaTeX tables for fec_report.tex from data/fec/{ablation,choice,test_result}.json.

    uv run python experiment-2b/fec/report_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
D, T = EXP / "data" / "fec", EXP / "tables"


def pc(s):
    return f"{100 * s['p']:.0f} [{100 * s['ci95'][0]:.0f}, {100 * s['ci95'][1]:.0f}]"


def esc(name):
    return name.replace("_", r"\_")


def key(c, drop):
    return tuple((k, v) for k, v in sorted(c.items()) if k not in (drop, "name"))


def main() -> None:
    T.mkdir(exist_ok=True)
    ab = json.loads((D / "ablation.json").read_text())
    res = ab["results"]
    bits = [r for r in res if r["config"]["mode"] == "bits" and r["config"]["pre_ms"] == 40]

    # ---- full table (longtable rows) ----
    rows = []
    for r in sorted(res, key=lambda r: -r["summary"]["measured_1to5m"]["ci95"][0]):
        s, sm = r["summary"]["measured_1to5m"], r["summary"]["sim_1to5m"]
        rows.append(f"{esc(r['config']['name'])} & {pc(s)} & {pc(sm)} & {s['goodput_bps']:.1f} & "
                    f"{r['legacy']['exact']}/{r['legacy']['n']} & {r['summary']['all']['false_accepts']}\\\\")
    head = [r"{\scriptsize", r"\begin{longtable}{lrrrrr}",
            r"\toprule Configuration & measured 1--5 m & sim 1--5 m & goodput & legacy & false acc.\\\midrule\endhead"]
    (T / "fec_all.tex").write_text("\n".join(head + rows + [r"\bottomrule", r"\end{longtable}}"]) + "\n")

    # ---- main effects over matched pairs ----
    def effect(factor, a, b, label):
        by = {}
        for r in bits:
            by.setdefault(key(r["config"], factor), {})[str(r["config"][factor])] = r["summary"]["measured_1to5m"]
        d_p = [v[b]["p"] - v[a]["p"] for v in by.values() if a in v and b in v]
        d_g = [v[b]["goodput_bps"] - v[a]["goodput_bps"] for v in by.values() if a in v and b in v]
        return (f"{label} & {len(d_p)} & {100 * np.mean(d_p):+.1f} & {100 * np.min(d_p):+.1f} / "
                f"{100 * np.max(d_p):+.1f} & {np.mean(d_g):+.1f}\\\\")

    # inner code is one 3-level field split over conv/interleave; build pairs explicitly
    def inner_effect(a, b, label):
        def inner(c):
            return "CC+IL" if c["interleave"] else "CC" if c["conv"] else "none"
        by = {}
        for r in bits:
            c = r["config"]
            k = tuple((kk, v) for kk, v in sorted(c.items()) if kk not in ("conv", "interleave", "name"))
            by.setdefault(k, {})[inner(c)] = r["summary"]["measured_1to5m"]
        d_p = [v[b]["p"] - v[a]["p"] for v in by.values() if a in v and b in v]
        d_g = [v[b]["goodput_bps"] - v[a]["goodput_bps"] for v in by.values() if a in v and b in v]
        return (f"{label} & {len(d_p)} & {100 * np.mean(d_p):+.1f} & {100 * np.min(d_p):+.1f} / "
                f"{100 * np.max(d_p):+.1f} & {np.mean(d_g):+.1f}\\\\")

    eff = [r"\begin{tabular}{lrrrr}", r"\toprule",
           r"Change (all other factors fixed) & pairs & mean $\Delta$ exact (pp) & min / max (pp) & mean $\Delta$ goodput (b/s)\\",
           r"\midrule",
           effect("hdr_rs", "False", "True", "header: plain $\\to$ RS-coded (added factor)"),
           effect("rs", "False", "True", "Reed--Solomon (payload) off $\\to$ on"),
           inner_effect("none", "CC", "convolutional code off $\\to$ on"),
           inner_effect("CC", "CC+IL", "interleaver off $\\to$ on (with conv.\\ code)"),
           effect("banks", "1", "3", "tone mapping: step coding $\\to$ 3 banks"),
           effect("banks", "1", "6", "tone mapping: step coding $\\to$ 6 banks"),
           effect("gap_ms", "15", "45", "symbol gap 15 $\\to$ 45 ms"),
           r"\bottomrule", r"\end{tabular}"]
    (T / "fec_effects.tex").write_text("\n".join(eff) + "\n")

    # ---- reference rows ----
    def row(name):
        r = next(q for q in res if q["config"]["name"] == name)
        s = r["summary"]["measured_1to5m"]
        return (f"{esc(name)} & {pc(s)} & {pc(r['summary']['sim_1to5m'])} & {s['goodput_bps']:.1f} & "
                f"{r['legacy']['exact']}/{r['legacy']['n']}\\\\")
    refs = [r["config"]["name"] for r in res if r["config"]["mode"] == "char" or r["config"]["pre_ms"] != 40
            or r["config"]["name"] == "none_B1_30/15_pre40"]
    (T / "fec_refs.tex").write_text("\n".join(
        [r"\begin{tabular}{lrrrr}\toprule",
         r"Configuration & measured 1--5 m & simulated 1--5 m & goodput & legacy\\\midrule"]
        + [row(n) for n in refs] + [r"\bottomrule\end{tabular}"]) + "\n")

    ch = json.loads((D / "choice.json").read_text())
    vals = [f"\\newcommand{{\\chosenName}}{{{esc(ch['chosen']['name'])}}}\n",
            f"\\newcommand{{\\chosenTuneExact}}{{{pc(ch['summary']['measured_1to5m'])}}}\n",
            f"\\newcommand{{\\chosenTuneGoodput}}{{{ch['summary']['measured_1to5m']['goodput_bps']:.1f}}}\n",
            f"\\newcommand{{\\nTied}}{{{len(ch['tied_with'])}}}\n",
            f"\\newcommand{{\\nTuneTrials}}{{{ab['meta']['n_trials']}}}\n",
            f"\\newcommand{{\\nConfigs}}{{{len(res)}}}\n"]
    tr = D / "test_result.json"
    if tr.exists():
        t = json.loads(tr.read_text())
        rows = [r"\begin{tabular}{lrrrr}", r"\toprule",
                r"Test IRs & exact / n & exact \% [95\% CI] & goodput (b/s) [95\% CI] & false accepts\\", r"\midrule"]
        names = {"measured_1to5m": "measured (MIT + BUT), 1--5 m", "sim_1to5m": "simulated, 1--5 m",
                 "mit": "MIT (1.5 m)", "but_all": "BUT, all distances", "all": "all test IRs"}
        for g, lab in names.items():
            s = t["summary"][g]
            rows.append(f"{lab} & {s['exact']}/{s['n']} & {pc(s)} & {s['goodput_bps']:.1f} "
                        f"[{s['goodput_ci95'][0]:.1f}, {s['goodput_ci95'][1]:.1f}] & {s['false_accepts']}\\\\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        (T / "fec_test.tex").write_text("\n".join(rows) + "\n")
        import collections
        by = collections.defaultdict(lambda: [0, 0, collections.Counter()])
        for r in t["rows"]:
            if r["kind"] != "but":
                continue
            room = "_".join(r["id"].split("_")[1:3]) if r["id"].startswith("but_Hotel") else r["id"].split("_")[1]
            b = by[room]
            b[0] += r["exact"]
            b[1] += 1
            b[2][r["reason"]] += 1
        rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
                r"BUT test room & exact / n & not synced & header unreadable & checksum / RS failed\\", r"\midrule"]
        for room, (e, n, c) in sorted(by.items()):
            rows.append(f"{esc(room)} & {e}/{n} & {c['not synced']} & {c['header unreadable']} & "
                        f"{c['checksum failed'] + c['RS decoding failed']}\\\\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        (T / "fec_test_rooms.tex").write_text("\n".join(rows) + "\n")
        h = t["h1"]
        yn = lambda b: "\\textbf{holds}" if b else "\\textbf{does not hold}"
        vals += [f"\\newcommand{{\\hOneP}}{{{100 * h['as_written']['p']:.1f}}}\n",
                 f"\\newcommand{{\\hOneVerdict}}{{{yn(h['as_written']['holds'])}}}\n",
                 f"\\newcommand{{\\hOneLB}}{{{100 * h['p2_wilson_lower_bound']['lower']:.1f}}}\n",
                 f"\\newcommand{{\\hOneVerdictLB}}{{{yn(h['p2_wilson_lower_bound']['holds'])}}}\n",
                 f"\\newcommand{{\\hOneSim}}{{{100 * h['p1_simulated_separately']['p']:.1f}}}\n",
                 f"\\newcommand{{\\hOneVerdictSim}}{{{yn(h['p1_simulated_separately']['holds'])}}}\n",
                 f"\\newcommand{{\\testWhen}}{{{t['created_utc']}}}\n"]
    (T / "fec_values.tex").write_text("".join(vals))
    print("tables written")


if __name__ == "__main__":
    main()
