"""Read-only access to the frozen SiFi Experiment 2 code (tag baseline-exp2).

* ``mf``: broadcast_mfsk.py, loaded without writing bytecode into the read-only tree.
* ``build_recording``, ``channel``, ``SPEEDS``, ``MESSAGES``, ``SR``, ``AMP``: taken
  verbatim from experiment-2/run_tests.py by parsing its source (the module itself
  is never imported, because importing it creates folders).
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

SIFI = Path(r"C:\Users\Rhydham\Desktop\projects\SiFi")
WAVS = SIFI / "experiment-2" / "wav"
RESULTS = SIFI / "experiment-2" / "data"

_old = sys.dont_write_bytecode
sys.dont_write_bytecode = True
try:
    _spec = importlib.util.spec_from_file_location("sifi_broadcast_mfsk", SIFI / "broadcast_mfsk.py")
    mf = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(mf)
finally:
    sys.dont_write_bytecode = _old

_src = (SIFI / "experiment-2" / "run_tests.py").read_text(encoding="utf-8")
_ns: dict = {"np": np, "fftconvolve": fftconvolve, "mf": mf}
for node in ast.parse(_src).body:
    keep = (isinstance(node, ast.FunctionDef) and node.name in ("channel", "build_recording")) or (
        isinstance(node, ast.Assign) and any(getattr(t, "id", "") in ("SR", "AMP", "SPEEDS", "MESSAGES", "CONDITIONS")
                                             for t in node.targets))
    if keep:
        exec(compile(ast.Module([node], []), "run_tests.py", "exec"), _ns)

build_recording = _ns["build_recording"]
channel = _ns["channel"]
SR, AMP, SPEEDS, MESSAGES, CONDITIONS = (_ns[k] for k in ("SR", "AMP", "SPEEDS", "MESSAGES", "CONDITIONS"))
