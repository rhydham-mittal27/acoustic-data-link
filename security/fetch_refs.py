"""Download the standards and the CAVP vectors used by E1 into security/refs/ and check their SHA-256
against data/e1_results.json.   uv run python security/fetch_refs.py"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    refs = json.loads((HERE / "data" / "e1_results.json").read_text())["refs"]
    out = HERE / "refs"
    out.mkdir(exist_ok=True)
    for name, r in refs.items():
        p = out / name
        if not p.exists():
            req = urllib.request.Request(r["url"], headers={"User-Agent": "Mozilla/5.0"})
            p.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        print(name, "OK" if h == r["sha256"] else f"SHA-256 MISMATCH {h}")
    with zipfile.ZipFile(out / "gcmtestvectors.zip") as z:
        z.extractall(out / "cavp")


if __name__ == "__main__":
    main()
