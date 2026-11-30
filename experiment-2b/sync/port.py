"""Moved to sifi_eval.browser_port (prompt B4). Re-exported so B2 scripts keep working."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sifi_eval.browser_port import *  # noqa: E402,F401,F403
from sifi_eval.browser_port import HOP, CHUNK, P, Receiver, template  # noqa: E402,F401
