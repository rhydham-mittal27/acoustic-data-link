"""SHA-256 checksums of the raw phone recordings (C5 acceptance: raw WAVs kept, with a checksum file).

    uv run python experiment-3/c5/checksums.py           # write data/c5/SHA256SUMS
    uv run python experiment-3/c5/checksums.py --verify  # check the recordings against it

The WAVs stay local (git-ignored); SHA256SUMS is committed, so any later copy can be checked.
Format: '<sha256>  <file name>', the same as the sha256sum tool.
"""
from __future__ import annotations

import sys

from common import DATA, RAW, sha256

SUMS = DATA / "SHA256SUMS"


def main():
    files = sorted(RAW.glob("*.wav"))
    if "--verify" in sys.argv:
        bad = 0
        for line in SUMS.read_text().splitlines():
            h, name = line.split("  ", 1)
            ok = (RAW / name).exists() and sha256(RAW / name) == h
            bad += not ok
            print(("OK      " if ok else "CHANGED ") + name)
        print("all recordings intact" if not bad else f"{bad} file(s) missing or changed")
        return
    if not files:
        print(f"no recordings in {RAW}")
        return
    SUMS.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    print(f"{len(files)} files -> {SUMS}")


if __name__ == "__main__":
    main()
