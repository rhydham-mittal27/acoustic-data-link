"""Finish a large download with several parallel HTTP range requests (standard library only).

    uv run python tools/parallel_download.py URL FILE TOTAL_BYTES [--parts 8]

FILE may already hold the first part of the download (as left by an interrupted curl -C -). The remaining
byte range is split into --parts pieces, each fetched by its own connection into FILE.partNN, resuming and
retrying on errors; when all pieces are complete they are appended to FILE in order. Progress and errors go
to FILE.log. Requires a server that honours Range requests (checked: it must answer 206 Partial Content).
"""
from __future__ import annotations

import sys
import threading
import time
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0"}


def log(path: Path, msg: str):
    with open(path, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def fetch(url: str, part: Path, start: int, end: int, logf: Path):
    """Download bytes start..end (inclusive) into part, resuming from its current size."""
    want = end - start + 1
    delay = 2
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return
        req = urllib.request.Request(url, headers=UA | {"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise RuntimeError(f"server answered {r.status}, not 206 Partial Content")
                with open(part, "ab") as f:
                    while chunk := r.read(1 << 16):
                        f.write(chunk)
            delay = 2
        except Exception as e:                              # network drop, DNS failure, timeout: retry
            log(logf, f"{part.name}: {type(e).__name__}: {e}; retry in {delay}s")
            time.sleep(delay)
            delay = min(60, delay * 2)


def main():
    url, file, total = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    n = int(sys.argv[sys.argv.index("--parts") + 1]) if "--parts" in sys.argv else 8
    logf = Path(str(file) + ".log")
    done = file.stat().st_size if file.exists() else 0
    rest = total - done
    edges = [done + rest * i // n for i in range(n + 1)]
    parts = [Path(f"{file}.part{i:02d}") for i in range(n)]
    log(logf, f"have {done} of {total} bytes; {n} parallel ranges")
    th = [threading.Thread(target=fetch, args=(url, p, edges[i], edges[i + 1] - 1, logf)) for i, p in enumerate(parts)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    with open(file, "ab") as out:
        for p in parts:
            out.write(p.read_bytes())
    for p in parts:
        p.unlink()
    log(logf, f"complete: {file.stat().st_size} bytes")


if __name__ == "__main__":
    main()
