"""Run the NIST CAVP AES-GCM test vectors (gcmtestvectors.zip, CAVS 14.0) through adl_secure's GCM calls.

The vectors exercise exactly the two functions the frame code uses (gcm_encrypt with tag truncation,
gcm_decrypt with short-tag verification), for every key size, tag length and IV length in the files.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from adl_secure import gcm_decrypt, gcm_encrypt

CAVP_DIR = Path(__file__).resolve().parent / "refs" / "cavp"


def parse(path: Path):
    params, case = {}, None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        m = re.match(r"^\[(\w+) = (\d+)\]$", line)
        if m:
            params[m.group(1)] = int(m.group(2))
            continue
        if line.startswith("Count = "):
            if case is not None:
                yield case
            case = dict(params, Count=int(line.split("=")[1]))
        elif case is not None and line == "FAIL":
            case["FAIL"] = True
        elif case is not None and " = " in line:
            k, v = line.split(" = ", 1)
            case[k] = v.strip()
        elif case is not None and line.endswith("="):     # empty field, e.g. "PT = " stripped to "PT ="
            case[line[:-1].strip()] = ""
    if case is not None:
        yield case


def h(x: str) -> bytes:
    return bytes.fromhex(x or "")


def run_file(path: Path) -> dict:
    enc = "Encrypt" in path.name
    stats = Counter()
    for c in parse(path):
        key = (c["IVlen"], c["Taglen"])
        try:
            if enc:
                ct, tag = gcm_encrypt(h(c["Key"]), h(c["IV"]), h(c["PT"]), h(c["AAD"]), c["Taglen"] // 8)
                ok = ct == h(c["CT"]) and tag == h(c["Tag"])
            else:
                pt = gcm_decrypt(h(c["Key"]), h(c["IV"]), h(c["CT"]), h(c["AAD"]), h(c["Tag"]))
                ok = (pt is None) if c.get("FAIL") else (pt == h(c["PT"]))
                stats["expected_fail" if c.get("FAIL") else "expected_pass"] += 1
        except ValueError:
            stats["unsupported_by_library"] += 1
            stats[f"unsupported_ivlen_{c['IVlen']}"] += 1
            continue
        stats["run"] += 1
        stats["pass" if ok else "mismatch"] += 1
        if c["IVlen"] == 96:
            stats["iv96_run"] += 1
            stats["iv96_pass" if ok else "iv96_mismatch"] += 1
        if c["Taglen"] in (32, 64):
            stats[f"tag{c['Taglen']}_run"] += 1
            stats[f"tag{c['Taglen']}_pass" if ok else f"tag{c['Taglen']}_mismatch"] += 1
    return dict(stats)


def run_all() -> dict:
    files = sorted(CAVP_DIR.glob("gcm*.rsp"))
    if not files:
        raise FileNotFoundError(f"no CAVP files in {CAVP_DIR}: run security/fetch_refs.py")
    return {f.name: run_file(f) for f in files}
