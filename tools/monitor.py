"""Live monitor for long Acoustic Data Link runs (tkinter + matplotlib).

    uv run python tools/monitor.py            # C4 (default)

Reads only the checkpoint files a run writes (one JSON per finished task), so it never slows
the run. Shows progress, rates, ETA (per stage and total), CPU/RAM, worker count, a progress
graph with the projected finish, and the results arriving (BER / FER against JSR).
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import time
import tkinter as tk
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

def _root() -> Path:
    """Repository root. Frozen .exe: search upward from the exe, then the known research folder."""
    import sys
    if getattr(sys, "frozen", False):
        for p in Path(sys.executable).resolve().parents:
            if (p / "experiment-3").is_dir():
                return p
        return Path.home() / "Desktop" / "researches" / "acoustic-data-link"
    return Path(__file__).resolve().parents[1]


ROOT = _root()
C4 = ROOT / "experiment-3" / "data" / "c4" / "cache"
WORKERS = 10
STAGES = [  # name, cache dir, total tasks, prior seconds per task (one worker) before any data
    dict(name="Part A: theory check (AWGN)", dir=C4 / "awgn", total=90, prior=300.0),
    dict(name="Part B: rooms (coded frames)", dir=C4 / "rooms", total=4 * 8 * 11, prior=45.0),
]
REFRESH_MS = 5000


# ------------------------------------------------------------------ system stats (Windows, no deps)
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memory():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30, m.ullTotalPhys / 2**30


class CPU:
    def __init__(self):
        self.prev = self._times()

    @staticmethod
    def _times():
        idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
        return idle.value, kern.value, user.value

    def percent(self):
        cur = self._times()
        di, dk, du = (c - p for c, p in zip(cur, self.prev))
        self.prev = cur
        tot = dk + du
        return 100.0 * (1 - di / tot) if tot else 0.0


def python_workers():
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq python.exe", "/NH"], capture_output=True,
                             text=True, creationflags=0x08000000).stdout
        return sum(1 for line in out.splitlines() if line.lower().startswith("python.exe"))
    except Exception:
        return -1


# ------------------------------------------------------------------ progress maths
def finished(stage):
    d = stage["dir"]
    if not d.exists():
        return []
    return sorted(p.stat().st_mtime for p in d.glob("*.json"))


def rate(times, window=12):
    """Tasks per second from the most recent completions (needs >= 3)."""
    if len(times) < 3:
        return None
    t = times[-window:]
    span = t[-1] - t[0]
    if span <= 0:
        return None
    return (len(t) - 1) / span


def fmt(sec):
    if sec is None:
        return "estimating..."
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


# ------------------------------------------------------------------ live results
def awgn_results():
    out = {}
    for p in sorted((C4 / "awgn").glob("*.json")) if (C4 / "awgn").exists() else []:
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        key = f"{r['modem']} {r['jammer']}"
        b = r.get("ber_synced")
        out.setdefault(key, []).append((r["jsr_db"], b if b else None, r["ber"]))
    return out


def room_results(jammer="bandnoise"):
    out = {}
    for p in sorted((C4 / "rooms").glob("*.json")) if (C4 / "rooms").exists() else []:
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        if r["jammer"] != jammer:
            continue
        n = len(r["rows"])
        fer = 1 - sum(q["exact"] for q in r["rows"]) / n
        out.setdefault(r["modem"], []).append((r["jsr_db"], fer))
    return out


# ------------------------------------------------------------------ GUI
class Monitor(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ADL run monitor - C4 jamming")
        import sys
        ico = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "assets" / "adl_monitor.ico"
        if ico.exists():
            try:
                self.iconbitmap(default=str(ico))
            except tk.TclError:
                pass
        self.geometry("1180x780")
        self.cpu = CPU()
        self.t_start = time.time()
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self.labels, self.bars = [], []
        for s in STAGES:
            f = ttk.Frame(top)
            f.pack(fill="x", pady=2)
            ttk.Label(f, text=s["name"], width=30, font=("Segoe UI", 10, "bold")).pack(side="left")
            b = ttk.Progressbar(f, length=420, maximum=s["total"])
            b.pack(side="left", padx=6)
            l = ttk.Label(f, text="", font=("Consolas", 10))
            l.pack(side="left")
            self.bars.append(b)
            self.labels.append(l)
        self.total_lbl = ttk.Label(top, text="", font=("Segoe UI", 13, "bold"), foreground="#1F3A5F")
        self.total_lbl.pack(anchor="w", pady=(8, 2))
        self.sys_lbl = ttk.Label(top, text="", font=("Consolas", 10))
        self.sys_lbl.pack(anchor="w")
        ctl = ttk.Frame(top)
        ctl.pack(anchor="w", pady=4)
        ttk.Label(ctl, text="Rooms graph jammer:").pack(side="left")
        self.jam = tk.StringVar(value="bandnoise")
        ttk.Combobox(ctl, textvariable=self.jam, width=12, state="readonly",
                     values=["tone", "multitone", "bandnoise", "sweep_fast", "sweep_slow", "pulsed10",
                             "pulsed50", "noisex"]).pack(side="left", padx=4)
        self.fig = Figure(figsize=(11.5, 5.4), dpi=100)
        self.ax1 = self.fig.add_subplot(1, 3, 1)
        self.ax2 = self.fig.add_subplot(1, 3, 2)
        self.ax3 = self.fig.add_subplot(1, 3, 3)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.after(200, self.refresh)

    def refresh(self):
        now = time.time()
        remaining_total = 0.0
        unknown = False
        hist = []
        for i, s in enumerate(STAGES):
            t = finished(s)
            done = len(t)
            hist.append(t)
            self.bars[i]["value"] = done
            left = s["total"] - done
            r = rate(t)
            if left == 0:
                eta = 0.0
                txt = f"{done}/{s['total']}  done"
            elif r:
                eta = left / r
                txt = f"{done}/{s['total']}  {100 * done / s['total']:.0f}%  {r * 60:.1f} tasks/min  ETA {fmt(eta)}"
            else:
                eta = left * s["prior"] / WORKERS
                txt = f"{done}/{s['total']}  waiting / warming up  (prior ETA {fmt(eta)})"
            remaining_total += eta
            self.labels[i].config(text=txt)
        finish = datetime.now() + timedelta(seconds=remaining_total)
        self.total_lbl.config(text=f"Total remaining: {fmt(remaining_total)}   ->   finishes around "
                                   f"{finish:%H:%M} (local time)")
        free, total = memory()
        self.sys_lbl.config(text=f"CPU {self.cpu.percent():5.1f}%   RAM free {free:4.1f} / {total:4.1f} GB   "
                                 f"python processes {python_workers()}   monitor open {fmt(now - self.t_start)}   "
                                 f"updated {datetime.now():%H:%M:%S}")
        self.draw(hist)
        self.after(REFRESH_MS, self.refresh)

    def draw(self, hist):
        for ax in (self.ax1, self.ax2, self.ax3):
            ax.clear()
        cols = ["#3E6D8E", "#B35900"]
        t0 = min((t[0] for t in hist if t), default=time.time())
        for (s, t, c) in zip(STAGES, hist, cols):
            if not t:
                continue
            x = [(v - t0) / 60 for v in t]
            self.ax1.plot(x, range(1, len(t) + 1), color=c, lw=1.5, label=s["name"].split(":")[0])
            r = rate(t)
            if r and len(t) < s["total"]:
                xe = x[-1] + (s["total"] - len(t)) / r / 60
                self.ax1.plot([x[-1], xe], [len(t), s["total"]], color=c, ls="--", lw=1)
            self.ax1.axhline(s["total"], color=c, lw=0.5, ls=":")
        self.ax1.set_title("tasks finished (dashed = projection)", fontsize=9)
        self.ax1.set_xlabel("minutes since first task", fontsize=8)
        self.ax1.legend(fontsize=7)
        self.ax1.grid(alpha=0.3)
        for k, pts in sorted(awgn_results().items()):
            pts.sort()
            xs = [p[0] for p in pts]
            ys = [max(p[1] if p[1] is not None else p[2], 1e-6) for p in pts]
            self.ax2.semilogy(xs, ys, marker="o", ms=3, lw=1, label=k)
        self.ax2.axhline(1e-3, color="grey", lw=0.5)
        self.ax2.set_title("Part A: uncoded BER vs JSR (live)", fontsize=9)
        self.ax2.set_xlabel("JSR (dB)", fontsize=8)
        self.ax2.set_ylim(1e-6, 1)
        self.ax2.grid(alpha=0.3, which="both")
        self.ax2.legend(fontsize=6)
        mc = {"MFSK": "#7A7A7A", "W1": "#3E6D8E", "W2": "#B35900", "W3": "#2E7D32"}
        for m, pts in sorted(room_results(self.jam.get()).items()):
            pts.sort()
            self.ax3.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, color=mc.get(m), label=m)
        self.ax3.set_title(f"Part B: frame error rate vs JSR - {self.jam.get()} (live)", fontsize=9)
        self.ax3.set_xlabel("JSR at Bob (dB)", fontsize=8)
        self.ax3.set_ylim(-0.02, 1.02)
        self.ax3.grid(alpha=0.3)
        if self.ax3.lines:
            self.ax3.legend(fontsize=7)
        else:
            self.ax3.text(0.5, 0.5, "starts after Part A", ha="center", transform=self.ax3.transAxes, color="grey")
        for ax in (self.ax1, self.ax2, self.ax3):
            ax.tick_params(labelsize=7)
        self.fig.tight_layout()
        self.canvas.draw_idle()


if __name__ == "__main__":
    Monitor().mainloop()
