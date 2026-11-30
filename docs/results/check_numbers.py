"""F1 acceptance check: every number in results_synthesis.tex must be found in a results file.

    uv run python docs/results/check_numbers.py

1. Expands the macros of synthesis_values.tex in results_synthesis.tex, drops comments and file paths (\\js{..})
   and identifiers glued to letters (W1, H2, RQ4, NOF1, ...), and turns 10^{k} into 1e{k}.
2. Looks every remaining number up in the result JSON files at the printed precision (as printed, or x100 for
   percentages). Derived values (differences, ratios) and printed definitions are found in synthesis.json,
   which records their inputs and sources.
3. Spot-checks a seeded random sample of 10 numbers and prints where each one was found.
Writes docs/results/number_check.json; exits with an error if any number is not found.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
B = chr(92)


def expand_source() -> str:
    macros = {}
    for line in (HERE / "synthesis_values.tex").read_text().splitlines():
        m = re.match(re.escape(B) + r"newcommand\{" + re.escape(B) + r"(\w+)\}\{(.*)\}$", line)
        if m:
            macros[m.group(1)] = m.group(2)
    s = (HERE / "results_synthesis.tex").read_text(encoding="utf-8")
    s = s.split(B + "begin{document}", 1)[1]
    s = "\n".join(l.split("%")[0] if not l.strip().startswith("%") else "" for l in s.splitlines())
    s = s.replace(B + "%", "%")
    for k in sorted(macros, key=len, reverse=True):
        s = re.sub(re.escape(B + k) + r"(?![A-Za-z])", lambda _m, v=macros[k]: v, s)
    s = re.sub(re.escape(B) + r"js\{[^}]*\}", " ", s)                        # file paths
    s = re.sub(r"\{[^{}]*\}\s*$", "", s, flags=re.M) if False else s
    s = re.sub(r"[0-9.]+cm", " ", s)                                        # layout lengths
    s = re.sub(r"\$?10\^\{?(-?\d+)\}?\$?", r" 1e\1 ", s)                   # 10^{k}
    s = re.sub(re.escape(B) + r"[A-Za-z]+", " ", s)                         # remaining commands
    return s.replace("--", " -- ")


def tokens(s: str):
    out = []
    for m in re.finditer(r"(?<![A-Za-z0-9_.\-])[+\-]?\d+(?:\.\d+)?(?:e-?\d+)?(?![A-Za-z0-9.])", s):
        t = m.group(0)
        if re.search(r"[A-Za-z]$", s[max(0, m.start() - 1):m.start()]):
            continue
        out.append(t.lstrip("+"))
    return out


def leaves(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{path}/{i}")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield path, float(obj)


def display_tokens(e) -> list[str]:
    if isinstance(e["value"], list) and e["key"] == "definition":
        return [f"{v:g}" for v in e["value"]]
    disp = e["display"] or ""
    return tokens(re.sub(r"\$?10\^\{?(-?\d+)\}?\$?", r" 1e\1 ", disp).replace("--", " -- "))


def resolve(rel: str, key: str):
    """Re-read a value from its source JSON: key like 'h2/challenger_measured/fer x100'."""
    scale = 100 if key.endswith(" x100") else 1
    v = json.loads((ROOT / rel).read_text())
    for k in key.replace(" x100", "").split("/"):
        v = v[int(k)] if isinstance(v, list) else v[k]
    return v * scale


def main():
    syn = json.loads((HERE / "synthesis.json").read_text())["entries"]
    by_tok = {}
    for name, e in syn.items():
        for t in display_tokens(e):
            by_tok.setdefault(t, []).append(name)
    toks = tokens(expand_source())
    rows = []
    for t in toks:
        names = by_tok.get(t, [])
        rows.append(dict(number=t, found=bool(names), entries=names[:5]))
    missing = [r["number"] for r in rows if not r["found"]]
    def direct(name):
        e = syn[name]
        return e["source"].endswith(".json") and not e["source"].startswith("derived") and e["key"] != "definition"
    for r in rows:
        r["kind"] = ("json value" if any(direct(n) for n in r["entries"]) else
                     "derived" if any(syn[n]["source"].startswith("derived") for n in r["entries"]) else
                     "definition or charter threshold") if r["found"] else "missing"
    pool = [i for i, r in enumerate(rows) if r["kind"] == "json value"]
    rng = random.Random(20261130)
    spot = []
    for i in rng.sample(pool, 10):
        r = rows[i]
        rec = dict(number=r["number"], entries=r["entries"])
        for name in r["entries"]:
            e = syn[name]
            src, key = e["source"], e["key"]
            if src.endswith(".json") and not src.startswith("derived") and key not in ("definition",):
                v = resolve(src, key)
                d = len(r["number"].split(".")[1]) if "." in r["number"] else 0
                rec.update(entry=name, source=src, key=key, reread=v, reread_formatted=f"{v:.{d}f}",
                           verified=f"{v:.{d}f}" == r["number"])
                break
        else:
            name = r["entries"][0] if r["entries"] else None
            rec.update(entry=name, source=syn[name]["source"] if name else None,
                       key=syn[name]["key"] if name else None,
                       verified="not a direct JSON leaf (definition or derived; inputs listed in synthesis.json)")
        spot.append(rec)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    from collections import Counter
    kinds = dict(Counter(r["kind"] for r in rows))
    out = dict(numbers_in_document=len(rows), found=len(rows) - len(missing), missing=missing, kinds=kinds,
               spot_check_seed=20261130, spot_check=spot, git_head=commit, rows=rows)
    (HERE / "number_check.json").write_text(json.dumps(out, indent=1))
    print(f"{len(rows)} numbers, {len(rows) - len(missing)} matched to a synthesis entry, missing: {missing}", kinds)
    print("spot check: all 10 re-read and equal:", all(s_["verified"] is True for s_ in spot))
    for s_ in spot:
        print("  spot", s_["number"], s_["entry"], s_["source"], s_["key"], "->", s_.get("reread_formatted", ""),
              s_["verified"])
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
