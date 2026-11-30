"""Experiment X-ray: replay every finished Acoustic Data Link experiment from its result file.

    uv run python tools/xray.py

Page 1 (home): a card for every experiment. Hover a card to see its details on the right
(question, method, headline result, graphs, source); click it to open the experiment.
Page 2 (experiment): a "recording": the experiment's own result rows replayed in the order they
are stored (C4: in the order its checkpoint files were written), with several graphs building
up as the run did, plus the explainer sidebar. Every number on screen is read from the
repository's JSON files; nothing is simulated or typed in by hand.
Experiment definitions live in tools/xray_exps.py.
"""
from __future__ import annotations

import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from xray_exps import (ACCENT, AMBER, BG, EXPERIMENTS, FG, GREEN, GRID, MUTED, PANEL, PANEL2,  # noqa: E402
                       ROOT)

HOVER = "#1f2a3a"
STATUS = {"done": ("✓ FINISHED", GREEN), "running": ("● RUNNING", AMBER), "pending": ("○ PENDING", MUTED)}
LOCK = threading.Lock()


def load(e):
    """Thread-safe lazy load (live C4 entries are re-read every time)."""
    with LOCK:
        if e.status != "done":
            e.reload()
        else:
            e.ensure()


def code(e):
    return e.title.split(" · ")[0]


def name(e):
    return e.title.split(" · ", 1)[-1]


def first_sentence(s):
    i = s.find(". ")
    return s if i < 0 else s[: i + 1]


def rel(f):
    try:
        return str(Path(f).relative_to(ROOT))
    except ValueError:
        return str(f)


# ------------------------------------------------------------------ page 1: home
class Home(tk.Frame):
    COLS = 3

    def __init__(self, app):
        super().__init__(app, bg=BG)
        self.app = app
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=24, pady=(18, 6))
        tk.Label(head, text="Acoustic Data Link · Experiment X-ray", bg=BG, fg=FG,
                 font=("Segoe UI", 20, "bold")).pack(anchor="w")
        nd = sum(e.status == "done" for e in EXPERIMENTS)
        tk.Label(head, text=f"{len(EXPERIMENTS)} experiments  ·  {nd} finished  ·  "
                            f"{len(EXPERIMENTS) - nd} running or pending        hover a card for details, click to open",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=8)
        # left: scrollable card grid
        wrap = tk.Frame(body, bg=BG)
        wrap.pack(side="left", fill="both", expand=True)
        self.cv = tk.Canvas(wrap, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.cv.yview)
        self.cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.cv.pack(side="left", fill="both", expand=True)
        self.grid_f = tk.Frame(self.cv, bg=BG)
        self.win = self.cv.create_window(0, 0, window=self.grid_f, anchor="nw")
        self.grid_f.bind("<Configure>", lambda _: self.cv.configure(scrollregion=self.cv.bbox("all")))
        self.cv.bind("<Configure>", lambda ev: self.cv.itemconfigure(self.win, width=ev.width))
        self.cv.bind("<Enter>", lambda _: self.cv.bind_all("<MouseWheel>", self._wheel))
        self.cv.bind("<Leave>", lambda _: self.cv.unbind_all("<MouseWheel>"))
        self._cards()
        # right: details panel
        self.detail = tk.Frame(body, bg=PANEL, width=470)
        self.detail.pack(side="right", fill="y", padx=(12, 0))
        self.detail.pack_propagate(False)
        self.txt = tk.Text(self.detail, wrap="word", bg=PANEL, fg=FG, relief="flat", padx=18, pady=14,
                           font=("Segoe UI", 10), highlightthickness=0)
        self.txt.pack(fill="both", expand=True)
        for tag, kw in (("title", dict(font=("Segoe UI", 15, "bold"), foreground=FG, spacing3=4)),
                        ("code", dict(font=("Consolas", 10, "bold"), foreground=ACCENT)),
                        ("h", dict(font=("Segoe UI", 9, "bold"), foreground=ACCENT, spacing1=12, spacing3=3)),
                        ("res", dict(font=("Consolas", 9), foreground="#e6edf3")),
                        ("src", dict(font=("Consolas", 8), foreground=MUTED)),
                        ("hint", dict(font=("Segoe UI", 10, "italic"), foreground=MUTED, spacing1=14))):
            self.txt.tag_configure(tag, **kw)
        for st, (_, col) in STATUS.items():
            self.txt.tag_configure(st, font=("Segoe UI", 9, "bold"), foreground=col)
        self.show_intro()
        self._hover_job = None

    def _wheel(self, ev):
        self.cv.yview_scroll(int(-ev.delta / 120), "units")

    def _cards(self):
        row = 0
        group = None
        col = 0
        for c in range(self.COLS):
            self.grid_f.columnconfigure(c, weight=1, uniform="c")
        for e in EXPERIMENTS:
            if e.group != group:
                group = e.group
                if col:
                    row += 1
                col = 0
                tk.Label(self.grid_f, text=group.upper(), bg=BG, fg=ACCENT, font=("Segoe UI", 10, "bold"),
                         anchor="w").grid(row=row, column=0, columnspan=self.COLS, sticky="w", padx=8, pady=(14, 4))
                row += 1
            self._card(e).grid(row=row, column=col, sticky="nsew", padx=6, pady=6)
            col += 1
            if col == self.COLS:
                col = 0
                row += 1

    def _card(self, e):
        st, scol = STATUS[e.status]
        card = tk.Frame(self.grid_f, bg=PANEL, highlightthickness=1, highlightbackground=GRID, cursor="hand2")
        top = tk.Frame(card, bg=PANEL)
        top.pack(fill="x", padx=12, pady=(10, 0))
        tk.Label(top, text=code(e), bg=PANEL, fg=ACCENT, font=("Consolas", 11, "bold")).pack(side="left")
        tk.Label(top, text=st, bg=PANEL, fg=scol, font=("Segoe UI", 8, "bold")).pack(side="right")
        tk.Label(card, text=name(e), bg=PANEL, fg=FG, font=("Segoe UI", 11, "bold"), anchor="w", justify="left",
                 wraplength=330).pack(fill="x", padx=12, pady=(4, 2))
        tk.Label(card, text=first_sentence(e.what), bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w",
                 justify="left", wraplength=330).pack(fill="x", padx=12, pady=(0, 10))

        def paint(c):
            card.configure(bg=c, highlightbackground=ACCENT if c == HOVER else GRID)
            for w in card.winfo_children():
                w.configure(bg=c)
                for ww in w.winfo_children():
                    ww.configure(bg=c)

        def enter(_):
            paint(HOVER)
            if self._hover_job:
                self.after_cancel(self._hover_job)
            self._hover_job = self.after(120, lambda: self.show(e))

        def leave(ev):
            x, y = card.winfo_pointerxy()
            w = card.winfo_containing(x, y)
            if w is None or not str(w).startswith(str(card)):
                paint(PANEL)

        for w in [card] + list(card.winfo_children()) + [x for c in card.winfo_children() for x in c.winfo_children()]:
            w.bind("<Enter>", enter)
            w.bind("<Leave>", leave)
            w.bind("<Button-1>", lambda _, ex=e: self.app.open(ex))
        return card

    # ------------------------------------------------------- details panel
    def _put(self, *parts):
        t = self.txt
        t.configure(state="normal")
        t.delete("1.0", "end")
        for s, tag in parts:
            t.insert("end", s, tag)
        t.configure(state="disabled")

    def show_intro(self):
        self._put(("Experiment X-ray\n", "title"),
                  ("Every experiment run so far in this research, replayed from its own result file.\n\n", None),
                  ("HOW TO USE\n", "h"),
                  ("Hover a card: its question, method, headline result and graphs appear here.\n"
                   "Click a card: the recording opens, with live graphs building up as the run did, "
                   "playback controls, and an explainer sidebar.\n", None),
                  ("COLOURS\n", "h"),
                  ("✓ finished\n", "done"), ("● running now (live from checkpoints)\n", "running"),
                  ("○ waiting to start\n", "pending"))

    def show(self, e):
        self._hover_job = None
        st, _ = STATUS[e.status]
        try:
            load(e)
            res = e.result()
            f = Figure()
            e.setup(f)
            ng = len(f.axes)
            steps = e.n
        except Exception as ex:
            res, ng, steps = f"(could not load: {ex})", "?", "?"
        self._put((code(e) + "   ", "code"), (st + "\n", e.status), (name(e) + "\n", "title"),
                  ("WHAT IT ASKS\n", "h"), (e.what + "\n", None),
                  ("HOW IT WAS RUN\n", "h"), (e.how + "\n", None),
                  ("HEADLINE RESULT\n", "h"), (res + "\n", "res"),
                  ("RECORDING\n", "h"), (f"{ng} live graphs · {steps} replay steps\n", None),
                  ("SOURCE\n", "h"), ("".join(rel(x) + "\n" for x in e.files), "src"),
                  ("click the card to open the recording →", "hint"))


# ------------------------------------------------------------------ page 2: experiment
class Viewer(tk.Frame):
    FPS_MS = 70

    def __init__(self, app):
        super().__init__(app, bg=BG)
        self.app = app
        self.exp = None
        self.k = 0
        self.playing = False
        self._scrubbing = False

        nav = tk.Frame(self, bg=BG)
        nav.pack(fill="x", padx=12, pady=(10, 0))
        ttk.Button(nav, text="←  All experiments", command=app.home).pack(side="left")
        ttk.Button(nav, text="‹ Previous", command=lambda: self.step_exp(-1)).pack(side="left", padx=(12, 2))
        ttk.Button(nav, text="Next ›", command=lambda: self.step_exp(1)).pack(side="left")
        self.pos = tk.Label(nav, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9))
        self.pos.pack(side="left", padx=12)

        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True)
        right = tk.Frame(main, bg=PANEL, width=400)
        right.pack(side="right", fill="y", padx=(0, 10), pady=10)
        right.pack_propagate(False)
        mid = tk.Frame(main, bg=BG)
        mid.pack(side="left", fill="both", expand=True)

        self.head = tk.Label(mid, text="", bg=BG, fg=FG, font=("Segoe UI", 16, "bold"), anchor="w")
        self.head.pack(fill="x", padx=14, pady=(8, 0))
        self.sub = tk.Label(mid, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.sub.pack(fill="x", padx=14)
        self.fig = Figure(figsize=(11, 7.5), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.fig, master=mid)
        self.canvas.get_tk_widget().configure(bg=BG, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)
        self.ev = ttk.Label(mid, text="", style="Event.TLabel", anchor="w")
        self.ev.pack(fill="x", padx=14)
        bar = tk.Frame(mid, bg=BG)
        bar.pack(fill="x", padx=10, pady=(4, 10))
        self.play_btn = ttk.Button(bar, text="▶  Play", width=10, command=self.toggle)
        self.play_btn.pack(side="left")
        ttk.Button(bar, text="⟲  Restart", command=self.restart).pack(side="left", padx=4)
        ttk.Button(bar, text="⏭  End", command=self.to_end).pack(side="left")
        tk.Label(bar, text="  speed", bg=BG, fg=MUTED).pack(side="left")
        self.speed = tk.StringVar(value="1x")
        ttk.Combobox(bar, textvariable=self.speed, width=5, state="readonly",
                     values=["0.25x", "0.5x", "1x", "2x", "4x", "8x"]).pack(side="left", padx=4)
        self.scrub = ttk.Scale(bar, from_=0, to=1, orient="horizontal", command=self.on_scrub)
        self.scrub.pack(side="left", fill="x", expand=True, padx=10)
        self.count = tk.Label(bar, text="", bg=BG, fg=MUTED, font=("Consolas", 9), width=18)
        self.count.pack(side="left")

        tk.Label(right, text="X-RAY", bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=12,
                                                                                              pady=(12, 4))
        self.txt = tk.Text(right, wrap="word", bg=PANEL, fg=FG, relief="flat", padx=14, pady=6,
                           font=("Segoe UI", 10), highlightthickness=0)
        self.txt.pack(fill="both", expand=True, padx=4, pady=(0, 8))
        self.txt.tag_configure("h", foreground=ACCENT, font=("Segoe UI", 9, "bold"), spacing1=12, spacing3=3)
        self.txt.tag_configure("res", font=("Consolas", 9), foreground="#e6edf3")
        self.txt.tag_configure("src", font=("Consolas", 8), foreground=MUTED)
        self.txt.tag_configure("st", foreground=AMBER, font=("Segoe UI", 9, "bold"))
        self.txt.configure(state="disabled")
        self.after(self.FPS_MS, self.tick)

    def step_exp(self, d):
        if self.exp:
            i = (EXPERIMENTS.index(self.exp) + d) % len(EXPERIMENTS)
            self.show(EXPERIMENTS[i])

    def show(self, e):
        self.playing = False
        try:
            load(e)
        except Exception as ex:
            self.head.config(text=e.title)
            self.sub.config(text=f"could not load: {ex}")
            return
        self.exp = e
        self.fig.clf()
        e.setup(self.fig)
        try:                                   # lay out once, on the full result, then keep it fixed
            e.draw(e.n)
            self.fig.tight_layout(pad=1.2)
        except Exception:
            pass
        self.head.config(text=e.title)
        st = {"done": "recording of a finished run", "running": "LIVE: run in progress, replaying what is finished",
              "pending": "not started yet"}[e.status]
        self.sub.config(text=f"{st}   ·   {len(self.fig.axes)} graphs   ·   {e.n} steps")
        self.pos.config(text=f"experiment {EXPERIMENTS.index(e) + 1} of {len(EXPERIMENTS)}")
        self.scrub.configure(to=e.n)
        self.k = 0
        self._acc = 0.0
        self.explain(e)
        self.render()
        self.playing = True
        self.play_btn.config(text="⏸  Pause")

    def explain(self, e):
        t = self.txt
        t.configure(state="normal")
        t.delete("1.0", "end")
        if e.status != "done":
            t.insert("end", "● " + ("RUNNING NOW" if e.status == "running" else "PENDING") + "\n", "st")
        for head, body in (("WHAT IT ASKS", e.what), ("HOW IT WAS RUN", e.how), ("HOW TO READ THE GRAPHS", e.read)):
            t.insert("end", head + "\n", "h")
            t.insert("end", body + "\n")
        t.insert("end", "RESULT (read from the data file)\n", "h")
        try:
            t.insert("end", e.result() + "\n", "res")
        except Exception as ex:
            t.insert("end", f"(not available: {ex})\n", "res")
        t.insert("end", "SOURCE\n", "h")
        for f in e.files:
            t.insert("end", rel(f) + "\n", "src")
        t.configure(state="disabled")

    # ---------------------------------------------------------- transport
    def stop(self):
        self.playing = False
        self.play_btn.config(text="▶  Play")

    def toggle(self):
        if not self.exp:
            return
        if self.k >= self.exp.n:
            self.k = 0
        self.playing = not self.playing
        self.play_btn.config(text="⏸  Pause" if self.playing else "▶  Play")

    def restart(self):
        if self.exp:
            self.k = 0
            self.playing = True
            self.play_btn.config(text="⏸  Pause")
            self.render()

    def to_end(self):
        if self.exp:
            self.k = self.exp.n
            self.stop()
            self.render()

    def on_scrub(self, v):
        if self._scrubbing or not self.exp:
            return
        self.k = int(float(v))
        self.stop()
        self.render()

    def tick(self):
        now = time.perf_counter()
        dt = now - getattr(self, "_last", now)
        self._last = now
        if self.playing and self.exp and self.winfo_ismapped():
            # wall-clock pacing: slow frames (busy CPU, 9-panel figures) skip steps instead of
            # stretching the replay
            sp = float(self.speed.get().rstrip("x"))
            self._acc = getattr(self, "_acc", 0.0) + self.exp.n / self.exp.seconds * sp * min(dt, 1.0)
            adv = int(self._acc)
            if adv:
                self._acc -= adv
                self.k = min(self.exp.n, self.k + adv)
                self.render()
            if self.k >= self.exp.n:
                self.playing = False
                self.play_btn.config(text="▶  Replay")
        self.after(self.FPS_MS, self.tick)

    def render(self):
        e = self.exp
        for ax in self.fig.axes:
            ax.clear()
        try:
            e.draw(self.k)
        except Exception as ex:
            self.ev.config(text=f"draw error: {ex}")
        self.canvas.draw_idle()
        self._scrubbing = True
        self.scrub.set(self.k)
        self._scrubbing = False
        self.count.config(text=f"{self.k:>6} / {e.n}")
        try:
            self.ev.config(text="  " + (e.event(self.k) if self.k else "ready"))
        except Exception as ex:
            self.ev.config(text=f"  {ex}")


# ------------------------------------------------------------------ app
class XRay(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ADL experiment X-ray")
        self.geometry("1680x980")
        self.configure(bg=BG)
        self._style()
        self.page_home = Home(self)
        self.page_view = Viewer(self)
        self.home()
        self.bind("<Escape>", lambda _: self.home())
        # warm the cache in the background so hovering is instant
        threading.Thread(target=self._preload, daemon=True).start()

    def _preload(self):
        for e in EXPERIMENTS:
            if e.status == "done":
                try:
                    load(e)
                except Exception:
                    pass

    def home(self):
        self.page_view.stop()
        self.page_view.pack_forget()
        self.page_home.pack(fill="both", expand=True)
        self.title("ADL experiment X-ray")

    def open(self, e):
        self.page_home.pack_forget()
        self.page_view.pack(fill="both", expand=True)
        self.title(f"ADL experiment X-ray — {e.title}")
        self.update_idletasks()
        self.page_view.show(e)

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, fieldbackground=PANEL2, bordercolor=GRID,
                    lightcolor=GRID, darkcolor=GRID, troughcolor=PANEL2, focuscolor=ACCENT)
        s.configure("Event.TLabel", background=PANEL2, foreground="#e6edf3", font=("Consolas", 9), padding=6)
        s.configure("TButton", background=PANEL2, foreground=FG, padding=6, borderwidth=0)
        s.map("TButton", background=[("active", "#2d3748")])
        s.configure("TCombobox", foreground=FG, background=PANEL2, arrowcolor=FG)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)])
        self.option_add("*TCombobox*Listbox.background", PANEL2)
        self.option_add("*TCombobox*Listbox.foreground", FG)
        s.configure("Horizontal.TScale", background=BG, troughcolor=PANEL2)
        s.configure("Vertical.TScrollbar", background=PANEL2, troughcolor=BG, arrowcolor=MUTED)


if __name__ == "__main__":
    try:                                       # keep the window responsive while long runs use every core
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)
    except Exception:
        pass
    XRay().mainloop()
