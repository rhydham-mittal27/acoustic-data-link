"""Fetch the GNU Fortran runtime DLLs that aubellhop's pre-compiled bellhop.exe needs (prompt D1).

    uv run python get_runtime.py          # from experiment-4/

bellhop.exe in the aubellhop 0.2.1 Windows wheel imports libgcc_s_seh-1.dll and libgfortran-5.dll,
which a plain Windows 11 does not have (exit code 0xC0000135, STATUS_DLL_NOT_FOUND). This script
downloads the MSYS2 packages that contain them, checks each file against the SHA-256 recorded when
the packages were first downloaded and their GPG signatures verified (toolchain.tex), and unpacks
only the DLLs into experiment-4/runtime/ (git-ignored). Nothing is installed system-wide: bh.py adds
that folder to PATH only for the Bellhop process.
"""
from __future__ import annotations

import hashlib
import io
import pathlib
import tarfile
import urllib.request

import zstandard

HERE = pathlib.Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
REPO = "https://repo.msys2.org/mingw/mingw64/"
PACKAGES = {   # file name -> SHA-256 of the signature-verified download (30 Nov 2026)
    "mingw-w64-x86_64-libgfortran-16.2.0-7-any.pkg.tar.zst":
        "983ff313b84dc53d903d7f62d8bf56f5b4f045ac8d3aa3470b26d29578e8625d",
    "mingw-w64-x86_64-libquadmath-16.2.0-7-any.pkg.tar.zst":
        "3f01a34d40f535a38164660b93feeed7acbd5b481ad9246b85a9af28c5e11a81",
    "mingw-w64-x86_64-libgcc-16.2.0-7-any.pkg.tar.zst":
        "6d1311b397ba33be542fd46bae3de60338bfd967e95e221847f01269e98983b8",
    "mingw-w64-x86_64-libwinpthread-14.0.0.r598.ge3d18511f-1-any.pkg.tar.zst":
        "942a62a3ecafbb4f5a80016685a0e3002a8de903012eed49c213e4f5b693668a",
}


def main():
    RUNTIME.mkdir(exist_ok=True)
    for name, sha in PACKAGES.items():
        data = urllib.request.urlopen(REPO + name, timeout=60).read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise SystemExit(f"{name}: SHA-256 mismatch ({got}); refusing to unpack")
        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            for m in t.getmembers():
                if m.isfile() and m.name.lower().endswith(".dll"):
                    dll = pathlib.PurePosixPath(m.name).name        # flattened: no path traversal
                    (RUNTIME / dll).write_bytes(t.extractfile(m).read())
                    print(f"{dll:22s} from {name}")
    print(f"runtime ready: {RUNTIME}")


if __name__ == "__main__":
    main()
