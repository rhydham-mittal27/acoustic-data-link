"""Import aubellhop with its bellhop.exe able to find the GNU Fortran runtime (experiment-4/runtime).

    import bh
    arr = bh.aubellhop.compute_arrivals(bh.aubellhop.Environment())

Only this Python process (and the bellhop.exe it starts) sees runtime/ on PATH. The rest of PATH is
reduced to the Windows system folders so that no other program's copy of a DLL (for example the
one shipped with Git) is picked up by accident.
"""
from __future__ import annotations

import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
NEEDED = ["libgfortran-5.dll", "libquadmath-0.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll"]

missing = [d for d in NEEDED if not (RUNTIME / d).exists()]
if missing:
    raise SystemExit(f"missing {missing} in {RUNTIME}: run  uv run python get_runtime.py")
_win = os.environ.get("SystemRoot", r"C:\Windows")
os.environ["PATH"] = os.pathsep.join([str(RUNTIME), str(pathlib.Path(sys.executable).parent),
                                      os.path.join(_win, "System32"), _win])

import aubellhop  # noqa: E402

EXE = pathlib.Path(aubellhop.__file__).parent / "bin" / "bellhop.exe"
