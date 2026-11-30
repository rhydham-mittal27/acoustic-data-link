"""Experiment definitions for tools/xray.py: one class per finished experiment.

Each class reads its repository result file(s), replays the stored rows in order, and draws
several panels from them. Nothing is simulated or typed in: every plotted value comes from JSON.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

ROOT = Path(__file__).resolve().parents[1]
E2 = ROOT / "experiment-2b" / "data"
E3 = ROOT / "experiment-3" / "data"
sys.path.insert(0, str(ROOT / "experiment-3" / "jam"))

# ------------------------------------------------------------------ theme
BG, PANEL, PANEL2, FG, MUTED = "#0d1117", "#161b22", "#1c2330", "#d7dce4", "#8b949e"
ACCENT, GREEN, RED, AMBER, GRID = "#6cb6ff", "#3fb950", "#f85149", "#d29922", "#30363d"
MODEM_C = {"MFSK": "#a5adb8", "W1": "#6cb6ff", "W2": "#f0883e", "W3": "#56d364"}
KIND_C = {"sim": "#d2a8ff", "mit": "#6cb6ff", "but": "#f0883e", "legacy": "#f85149"}
SERIES = ["#6cb6ff", "#f0883e", "#56d364", "#d2a8ff", "#ff7b72", "#e3b341", "#79c0ff", "#a5adb8"]

matplotlib.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": FG,
    "axes.titlecolor": FG, "text.color": FG, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "grid.alpha": 0.8, "legend.facecolor": PANEL2, "legend.edgecolor": GRID,
    "legend.labelcolor": FG, "font.size": 7, "axes.titlesize": 8, "axes.titleweight": "bold",
    "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
})


def jload(p):
    return json.loads(Path(p).read_text())


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def measured(r):
    """The 'measured IRs, 1-5 m' set used by B3/C2 (experiment-2b/fec/ablate.py)."""
    return r["kind"] in ("mit", "but") and 1.0 <= r["distance_m"] <= 5.0


def style(ax, title="", xl="", yl="", grid=True):
    ax.set_title(title, loc="left")
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    if grid:
        ax.grid(True, lw=0.5)
    for s in ax.spines.values():
        s.set_color(GRID)


def pct(x):
    return f"{100 * x:.1f}%"


def finite(v):
    return v is not None and v == v


def waiting(ax, msg="appears when the replay ends"):
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=MUTED, transform=ax.transAxes)


def panels(fig, r, c, n=None):
    return [fig.add_subplot(r, c, i + 1) for i in range(n or r * c)]


DIST_BINS = [(1, 2), (2, 3), (3, 4), (4, 5)]


def dbin(d):
    for i, (lo, hi) in enumerate(DIST_BINS):
        if lo <= d < hi or (i == len(DIST_BINS) - 1 and d == hi):
            return i
    return None


# ------------------------------------------------------------------ experiment base
class Exp:
    group = ""
    title = ""
    status = "done"
    files: list = []
    what = how = read = ""
    seconds = 18.0                         # length of a replay at 1x

    def __init__(self):
        self.loaded = False
        self.n = 1

    def ensure(self):
        if not self.loaded:
            self.load()
            self.loaded = True

    def reload(self):
        self.loaded = False
        self.ensure()

    def load(self):
        pass

    def setup(self, fig):
        self.ax = panels(fig, 1, 2)

    def draw(self, k):
        pass

    def event(self, k):
        return ""

    def result(self):
        return ""


# ------------------------------------------------------------------ A3
class A3(Exp):
    group, title = "A  Freeze the baseline", "A3 · Reproduce Experiment 2"
    files = [E2 / "sifi_eval" / f"a3_{c}.json" for c in ("noise", "heavy_noise", "room")]
    what = ("Can the old Experiment 2 result be reproduced exactly from frozen code? Experiment 2 "
            "sent short texts with the browser MFSK modem through three simulated channels: "
            "plain noise, heavy noise and a reverberant room, at 8 tone/gap speeds.")
    how = ("The frozen SiFi code (tag baseline-exp2) is driven through the sifi_eval harness. "
           "32 frames per channel (8 speeds × 4 frames), same seeds as the original, audio "
           "quantised to int16. A frame counts as exact only if every character is right.")
    read = ("Top left: one tile per frame (green exact, amber detected but wrong, red missed). "
            "Top right: exact share with 95% Wilson interval. Bottom left: exact frames per "
            "tone/gap speed (fast speeds on the right). Bottom right: exact frames per message.")

    def load(self):
        self.cond = [(n, jload(f)) for n, f in zip(("noise", "heavy noise", "room"), self.files)]
        self.flat = [(ci, j, r) for ci, (_, d) in enumerate(self.cond) for j, r in enumerate(d["rows"])]
        self.speeds = sorted({(r["tone"], r["gap"]) for _, _, r in self.flat}, reverse=True)
        self.msgs = sorted({r["sent"] for _, _, r in self.flat})
        self.n = len(self.flat)

    def setup(self, fig):
        self.ax = panels(fig, 2, 2)

    def draw(self, k):
        a, b, c, d = self.ax
        style(a, "frames as they were decoded", "frame", "", grid=False)
        xs, ys, cs = [], [], []
        for i, (ci, j, r) in enumerate(self.flat):
            xs.append(j)
            ys.append(2 - ci)
            cs.append(GRID if i >= k else (GREEN if r["ok"] else AMBER if r["detected"] else RED))
        a.scatter(xs, ys, c=cs, marker="s", s=45)
        a.set_yticks([2, 1, 0], [x[0] for x in self.cond])
        a.set_ylim(-0.8, 2.8)
        a.set_xlim(-1, 32)
        style(b, "exact frames so far (95% interval)", "", "share exact")
        for ci, (name, _) in enumerate(self.cond):
            seen = [r for (cc, j, r) in self.flat[:k] if cc == ci]
            ok = sum(r["ok"] for r in seen)
            p = ok / len(seen) if seen else 0
            lo, hi = wilson(ok, len(seen))
            b.bar(ci, p, color=ACCENT, width=0.6)
            if seen:
                b.errorbar(ci, p, yerr=[[p - lo], [hi - p]], color=FG, capsize=5)
                b.text(ci, min(1.05, hi + 0.04), f"{ok}/{len(seen)}", ha="center")
        b.set_xticks(range(3), [x[0] for x in self.cond])
        b.set_ylim(0, 1.15)
        style(c, "exact frames by tone/gap speed (ms)", "", "exact frames")
        x = np.arange(len(self.speeds))
        for ci, (name, _) in enumerate(self.cond):
            v = [sum(1 for (cc, j, r) in self.flat[:k] if cc == ci and (r["tone"], r["gap"]) == s and r["ok"])
                 for s in self.speeds]
            c.bar(x + (ci - 1) * 0.27, v, 0.25, color=SERIES[ci], label=name)
        c.set_xticks(x, [f"{t}/{g}" for t, g in self.speeds])
        c.set_ylim(0, 4.5)
        c.legend()
        style(d, "exact frames by message", "", "exact frames")
        for ci, (name, _) in enumerate(self.cond):
            v = [sum(1 for (cc, j, r) in self.flat[:k] if cc == ci and r["sent"] == m and r["ok"]) for m in self.msgs]
            d.bar(np.arange(len(self.msgs)) + (ci - 1) * 0.27, v, 0.25, color=SERIES[ci], label=name)
        d.set_xticks(range(len(self.msgs)), [m[:14] for m in self.msgs], rotation=15)

    def event(self, k):
        ci, j, r = self.flat[k - 1]
        res = "exact" if r["ok"] else ("detected, wrong text" if r["detected"] else "not detected")
        return (f"{self.cond[ci][0]}  frame {j + 1}/32  tone {r['tone']} ms gap {r['gap']} ms  "
                f"sent '{r['sent']}' -> got '{r['received']}'  ({res})")

    def result(self):
        out = []
        for name, d in self.cond:
            lo, hi = d["exact_ci95"]
            out.append(f"{name}: {d['exact']}/{d['frames']} exact  [{pct(lo)}, {pct(hi)}], "
                       f"false accepts {d['false_accepts']}")
        return "\n".join(out) + "\n\nSo the old result reproduces: works in noise, total failure in the room."


# ------------------------------------------------------------------ B1
class Bank(Exp):
    group, title = "B  Fix the baseline", "B1 · Channel bank acoustics"
    files = [E2 / "bank_index.json"]
    what = ("Before testing any modem, how hard are the rooms we test in? The channel bank holds "
            "every room impulse response (IR) used later: simulated shoebox rooms, the MIT IR "
            "Survey and the BUT ReverbDB recordings.")
    how = ("Each IR is normalised to unit energy, then its reverberation time T60 and its "
           "direct-to-reverberant ratio (DRR) are measured. Rooms are split into tuning and test "
           "sets by room, so a test room is never seen while tuning.")
    read = ("Top left: T60 vs DRR (right = long echo, low = direct sound buried: hard). Top "
            "middle: DRR vs distance. Top right: count per source and split. Bottom: T60 and "
            "DRR distributions per source, and T60 per BUT room.")

    def load(self):
        self.ch = jload(self.files[0])["channels"]
        self.n = len(self.ch)
        self.but_rooms = sorted({r["room"] for r in self.ch if r["kind"] == "but"})

    def setup(self, fig):
        self.ax = panels(fig, 2, 3)

    def draw(self, k):
        a, b, c, d, e, f = self.ax
        sub = self.ch[:k]
        style(a, "T60 vs DRR", "T60 (s)", "DRR (dB)")
        style(b, "DRR vs distance", "distance (m)", "DRR (dB)")
        for kind, col in KIND_C.items():
            pts = [r for r in sub if r["kind"] == kind and finite(r["t60_s"]) and finite(r["drr_db"])]
            if pts:
                a.scatter([r["t60_s"] for r in pts], [r["drr_db"] for r in pts], s=5, color=col, alpha=0.7,
                          label=f"{kind} ({len(pts)})", lw=0)
                q = [r for r in pts if finite(r["distance_m"])]
                b.scatter([r["distance_m"] for r in q], [r["drr_db"] for r in q], s=5, color=col, alpha=0.7, lw=0)
        if sub:
            a.legend(loc="upper right")
        style(c, "IRs by source and split", "", "count")
        kinds = list(KIND_C)
        bottom = np.zeros(len(kinds))
        for st, col in (("tuning", ACCENT), ("test", AMBER), (None, MUTED)):
            v = np.array([sum(1 for r in sub if r["kind"] == kd and r.get("set") == st) for kd in kinds])
            c.bar(kinds, v, bottom=bottom, color=col, label=st or "unsplit")
            bottom += v
        c.legend()
        style(d, "T60 distribution", "T60 (s)", "IRs")
        style(e, "DRR distribution", "DRR (dB)", "IRs")
        for kind, col in KIND_C.items():
            t = [r["t60_s"] for r in sub if r["kind"] == kind and finite(r["t60_s"])]
            g = [r["drr_db"] for r in sub if r["kind"] == kind and finite(r["drr_db"])]
            if len(t) > 1:
                d.hist(t, bins=np.linspace(0, 3, 31), color=col, alpha=0.55, label=kind)
                e.hist(g, bins=np.linspace(-25, 25, 26), color=col, alpha=0.55)
        if sub:
            d.legend()
        style(f, "BUT rooms: T60 per room", "", "T60 (s)")
        data = [[r["t60_s"] for r in sub if r["room"] == rm and finite(r["t60_s"])] for rm in self.but_rooms]
        if any(data):
            f.boxplot([x if x else [np.nan] for x in data], tick_labels=[rm.replace("VUT_FIT_", "") for rm in self.but_rooms],
                      patch_artist=True, boxprops=dict(facecolor="#5a3a1f", color=KIND_C["but"]),
                      medianprops=dict(color=FG), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                      flierprops=dict(markeredgecolor=MUTED, markersize=2))
            f.tick_params(axis="x", rotation=30)

    def event(self, k):
        r = self.ch[k - 1]
        return (f"{r['id']}  ({r['kind']}, room {r['room']}, {r['distance_m']} m)  "
                f"T60 {r['t60_s']} s  DRR {r['drr_db']} dB  set {r.get('set')}")

    def result(self):
        out = [f"{len(self.ch)} impulse responses."]
        for kd in KIND_C:
            t = [r["t60_s"] for r in self.ch if r["kind"] == kd and finite(r["t60_s"])]
            d = [r["drr_db"] for r in self.ch if r["kind"] == kd and finite(r["drr_db"])]
            if t:
                out.append(f"{kd}: {len(t)} IRs, median T60 {np.median(t):.2f} s, median DRR {np.median(d):.1f} dB")
        out.append(f"flagged suspect: {sum(bool(r.get('suspect')) for r in self.ch)}")
        return "\n".join(out)


# ------------------------------------------------------------------ B2
class PortCheck(Exp):
    group, title = "B  Fix the baseline", "B2 · Browser receiver vs Python port"
    files = [E2 / "sync" / "port_check.json"]
    what = ("To study the sync failure in Python, the browser receiver was ported. Does the port "
            "make the same decisions as the original JavaScript page on the same recordings?")
    how = ("The three A3 recordings were decoded by both. Every field where they differ "
           "(here only the sync score) is recorded per frame.")
    read = ("Top left: each frame's sync score, port vs page (diagonal = identical). Top right: "
            "decisions per receiver. Bottom left: the difference port − page per frame. Bottom "
            "right: difference against tone length.")

    def load(self):
        self.d = jload(self.files[0])
        self.steps = []
        for c in ("noise", "heavy_noise", "room"):
            diffs = self.d[c]["field_differences"] or [None]
            self.steps += [(c, x) for x in diffs]
        self.n = len(self.steps)

    def setup(self, fig):
        self.ax = panels(fig, 2, 2)

    def draw(self, k):
        a, b, c, d = self.ax
        style(a, "sync score per frame: port vs page", "page (JavaScript)", "port (Python)")
        a.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
        style(c, "difference port − page, frame by frame", "frame (replay order)", "Δ sync")
        style(d, "difference vs tone length", "tone (ms)", "Δ sync")
        for ci, (cn, col) in enumerate((("noise", ACCENT), ("heavy_noise", AMBER))):
            pts = [x for (cc, x) in self.steps[:k] if cc == cn and x]
            if pts:
                a.scatter([x["page"] for x in pts], [x["port"] for x in pts], s=18, color=col, label=cn.replace("_", " "))
                c.plot(range(len(pts)), [x["port"] - x["page"] for x in pts], marker="o", ms=3, color=col)
                d.scatter([x["tone"] + (ci - 0.5) for x in pts], [x["port"] - x["page"] for x in pts], s=14, color=col)
        c.axhline(0, color=MUTED, lw=0.6)
        d.axhline(0, color=MUTED, lw=0.6)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        if k:
            a.legend(loc="upper left")
        style(b, "decisions (shown once a channel starts)", "", "frames")
        seen = []
        for cc, _ in self.steps[:k]:
            if cc not in seen:
                seen.append(cc)
        for i, cc in enumerate(seen):
            q = self.d[cc]
            for j, (lab, col) in enumerate((("port_detected", ACCENT), ("page_detected", "#3b6ea8"),
                                            ("port_ok", GREEN), ("page_ok", "#2a7a3a"))):
                b.bar(i + (j - 1.5) * 0.2, q[lab], width=0.18, color=col, label=lab if i == 0 else None)
        b.set_xticks(range(len(seen)), [x.replace("_", " ") for x in seen])
        b.set_ylim(0, 38)
        if seen:
            b.legend()

    def event(self, k):
        c, x = self.steps[k - 1]
        if x is None:
            return f"{c}: no field differs between port and page"
        return f"{c}: '{x['sent']}' tone {x['tone']} gap {x['gap']}  sync page {x['page']} vs port {x['port']}"

    def result(self):
        return "\n".join(f"{c}: port {q['port_ok']}/{q['n_frames']} ok, page {q['page_ok']}/{q['n_frames']} ok, "
                         f"identical decisions {q['identical_decisions']}" for c, q in
                         ((c, self.d[c]) for c in ("noise", "heavy_noise", "room"))) + \
            "\n\nOnly the sync score differs slightly; ok/detected decisions match on every frame."


class Ablation(Exp):
    group, title = "B  Fix the baseline", "B2 · Why the chirp sync failed"
    files = [E2 / "sync" / "diagnosis.json"]
    what = ("In the A3 room every frame was missed. Which part of the room channel kills the "
            "chirp sync: noise, reverberation or fading?")
    how = ("The room channel was rebuilt piece by piece and the preamble's normalised "
           "cross-correlation (NCC) at the true start was measured for 32 frames per variant, "
           "against the page's fixed threshold. Block maxima of the statistic were also taken "
           "in the room recording and in 10 minutes of white noise.")
    read = ("Top left: median NCC per channel variant with min–max whiskers (below the dashed "
            "threshold the receiver never fires). Top right: the two parts of NCC: matched-filter "
            "output vs window energy. Bottom left: peak timing error. Bottom right: block maxima "
            "of the statistic: at the chirps, elsewhere in the room, and in pure noise.")
    seconds = 12

    def load(self):
        self.d = jload(self.files[0])
        self.items = list(self.d["ablation"].items())
        self.sub = 10
        self.n = len(self.items) * self.sub

    def setup(self, fig):
        self.ax = panels(fig, 2, 2)

    def frac(self, i, k):
        return min(1.0, max(0.0, (k - i * self.sub) / self.sub))

    def draw(self, k):
        a, b, c, d = self.ax
        style(a, "preamble correlation at the true start", "NCC", "")
        thr = self.d["threshold"]
        names = [n for n, _ in self.items]
        short = [n.replace(" (= Exp. 2 room)", "*").replace("reverb", "rev") for n in names]
        for i, (name, v) in enumerate(self.items):
            f = self.frac(i, k)
            if f <= 0:
                continue
            y = len(self.items) - 1 - i
            a.barh(y, v["ncc_median"] * f, color=GREEN if v["ncc_median"] >= thr else RED, height=0.55)
            if f >= 1:
                a.plot([v["ncc_min"], v["ncc_max"]], [y, y], color=FG, lw=1.5)
                a.text(min(v["ncc_max"] + 0.02, 0.98), y, f"{v['above_threshold']}/{v['n']}", va="center")
        a.axvline(thr, color=AMBER, ls="--", lw=1)
        a.set_yticks(range(len(self.items)), short[::-1])
        a.set_xlim(0, 1.2)
        style(b, "matched filter vs window energy (medians)", "", "")
        x = np.arange(len(self.items))
        fs = [self.frac(i, k) for i in range(len(self.items))]
        b.bar(x - 0.2, [v["matched_filter_at_start_median"] * f for (_, v), f in zip(self.items, fs)], 0.4,
              color=ACCENT, label="matched filter at start")
        b.bar(x + 0.2, [v["sqrt_window_energy_median"] * f for (_, v), f in zip(self.items, fs)], 0.4,
              color=AMBER, label="sqrt window energy")
        b.set_xticks(x, short, rotation=25, ha="right")
        b.legend()
        style(c, "peak timing error (samples)", "", "samples")
        c.bar(x - 0.2, [v["peak_offset_samples_median_abs"] * f for (_, v), f in zip(self.items, fs)], 0.4,
              color=ACCENT, label="median |offset|")
        c.bar(x + 0.2, [v["peak_offset_samples_max_abs"] * f for (_, v), f in zip(self.items, fs)], 0.4,
              color=RED, label="max |offset|")
        c.set_xticks(x, short, rotation=25, ha="right")
        c.legend()
        style(d, "block maxima of the statistic", "", "max NCC")
        bm = self.d["block_maxima"]
        if k >= self.n:
            labs = list(bm)
            d.bar(labs, [bm[l]["max"] for l in labs], color=[GREEN, MUTED, ACCENT])
            for i, l in enumerate(labs):
                d.text(i, bm[l]["max"] + 0.004, f"n={bm[l]['n']}", ha="center")
            d.axhline(thr, color=AMBER, ls="--", lw=1)
            d.set_ylim(0, max(thr, max(bm[l]["max"] for l in labs)) * 1.2)
        else:
            waiting(d)

    def event(self, k):
        name, v = self.items[min(len(self.items) - 1, (k - 1) // self.sub)]
        return f"{name}: median NCC {v['ncc_median']:.3f} ({v['above_threshold']}/{v['n']} above {self.d['threshold']})"

    def result(self):
        bm = self.d["block_maxima"]
        return "\n".join(f"{n}: median NCC {v['ncc_median']:.3f}, {v['above_threshold']}/{v['n']} above"
                         for n, v in self.items) + "\n\nblock maxima: " + ", ".join(
            f"{l} {bm[l]['max']:.3f}" for l in bm)


class SyncVariants(Exp):
    group, title = "B  Fix the baseline", "B2 · Sync redesign V0–V7"
    files = [E2 / "sync" / "variants.json"]
    what = ("Eight sync designs, each changing one thing at a time: a calibrated threshold, CFAR "
            "normalisation, longer or repeated chirps, up/down chirp, a pseudo-noise preamble.")
    how = ("Every threshold is set from one hour of noise-only audio so there is at most one "
           "false alarm per hour, then counted on a second independent hour. Detection "
           "probability P_D is measured on the tuning rooms at 0, 5 and 10 dB SNR.")
    read = ("Top row: P_D vs SNR for simulated, MIT and BUT rooms, one line per variant. Bottom "
            "left: false alarms in the test hour (target 1/h). Bottom middle: spurious detections "
            "in BUT rooms. Bottom right: heat map of every P_D value.")
    seconds = 20

    def load(self):
        self.d = jload(self.files[0])
        self.v = self.d["variants"]
        self.snrs = self.d["snrs_db"]
        self.sets = ("sim", "mit", "but")
        self.steps = [(vi, s, e) for vi in range(len(self.v)) for s in self.sets for e in self.snrs]
        self.n = len(self.steps)

    def setup(self, fig):
        self.ax = panels(fig, 2, 3)

    def draw(self, k):
        done = set(self.steps[:k])
        for ai, s in enumerate(self.sets):
            a = self.ax[ai]
            style(a, f"P_D, {s} rooms", "SNR (dB)", "P_D")
            for vi, v in enumerate(self.v):
                pts = [(e, v["tuning"][f"{s}@{e:g}dB"]["pd"]) for e in self.snrs if (vi, s, e) in done]
                if pts:
                    a.plot(*zip(*pts), marker="o", ms=3, color=SERIES[vi], label=v["id"])
            a.set_ylim(0, 1.03)
            if ai == 0 and k:
                a.legend(ncol=4, loc="lower right")
        shown = sorted({vi for vi, _, _ in self.steps[:k]})
        a = self.ax[3]
        style(a, "false alarms, independent test hour", "", "events / hour")
        a.bar([self.v[i]["id"] for i in shown], [self.v[i]["fa_test_hour"] for i in shown],
              color=[SERIES[i] for i in shown])
        a.axhline(self.d["target_fa_per_hour"], color=AMBER, ls="--", lw=1)
        a.set_ylim(0, max([5] + [v["fa_test_hour"] + 1 for v in self.v]))
        a = self.ax[4]
        style(a, "spurious detections in BUT rooms", "SNR (dB)", "count")
        for vi in shown:
            v = self.v[vi]
            pts = [(e, v["tuning"][f"but@{e:g}dB"]["spurious"]) for e in self.snrs if (vi, "but", e) in done]
            if pts:
                a.plot(*zip(*pts), marker="o", ms=3, color=SERIES[vi])
        a = self.ax[5]
        style(a, "all P_D values", "", "", grid=False)
        cols = [f"{s}@{e:g}" for s in self.sets for e in self.snrs]
        M = np.full((len(self.v), len(cols)), np.nan)
        for (vi, s, e) in self.steps[:k]:
            M[vi, cols.index(f"{s}@{e:g}")] = self.v[vi]["tuning"][f"{s}@{e:g}dB"]["pd"]
        a.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] == M[i, j]:
                    a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5,
                           color="black" if M[i, j] > 0.6 else FG)
        a.set_xticks(range(len(cols)), cols, rotation=60, fontsize=5)
        a.set_yticks(range(len(self.v)), [v["id"] for v in self.v])

    def event(self, k):
        vi, s, e = self.steps[k - 1]
        v = self.v[vi]
        t = v["tuning"][f"{s}@{e:g}dB"]
        return f"{v['id']} ({v['change']}) — {s} @ {e:g} dB: {t['hits']}/{t['n']} detected"

    def result(self):
        out = ["P_D at 5 dB  (sim / MIT / BUT), test-hour false alarms:"]
        for v in self.v:
            p = [v["tuning"][f"{s}@5dB"]["pd"] for s in self.sets]
            out.append(f"{v['id']}: {pct(p[0])} / {pct(p[1])} / {pct(p[2])}, FA {v['fa_test_hour']}/h")
        out.append("\nBUT rooms stay hardest for every design (see the miss analyses).")
        return "\n".join(out)


class ExtraFA(Exp):
    group, title = "B  Fix the baseline", "B2 · False alarms on extra noise hours"
    files = [E2 / "sync" / "variants.json"]
    what = ("One test hour is a small sample. Does the chosen sync (V7) really keep to about one "
            "false alarm per hour of pure noise?")
    how = ("Three more independent hours of noise-only audio (new seeds) were run through V7 "
           "with its threshold frozen, and every false alarm was counted.")
    read = ("Left: false alarms in each hour, with the running average rate; dashed = 1/h "
            "target. Right: cumulative false alarms against the target's expected count.")
    seconds = 8

    def load(self):
        d = jload(self.files[0])
        self.vv = next(v for v in d["variants"] if v.get("fa_extra_hours"))
        ex = self.vv["fa_extra_hours"]
        self.hours = [("test seed " + str(d["test_seed"]), self.vv["fa_test_hour"])] + \
            [(f"seed {s}", c) for s, c in zip(ex["seeds"], ex["counts"])]
        self.target = d["target_fa_per_hour"]
        self.n = len(self.hours)

    def draw(self, k):
        a, b = self.ax
        style(a, f"{self.vv['id']}: false alarms per hour of noise", "", "events")
        h = self.hours[:k]
        a.bar([x[0] for x in h], [x[1] for x in h], color=ACCENT)
        if h:
            run = np.cumsum([x[1] for x in h]) / np.arange(1, len(h) + 1)
            a.plot([x[0] for x in h], run, color=GREEN, marker="o", label="running rate")
            a.legend()
        a.axhline(self.target, color=AMBER, ls="--")
        a.set_ylim(0, 4)
        a.set_xlim(-0.6, len(self.hours) - 0.4)
        style(b, "cumulative false alarms", "hours of noise", "events")
        hrs = np.arange(0, self.n + 1)
        b.plot(hrs, hrs * self.target, color=AMBER, ls="--", label="target rate")
        if h:
            b.step(np.arange(0, len(h) + 1), np.concatenate([[0], np.cumsum([x[1] for x in h])]), where="post",
                   color=GREEN, lw=2, label="measured")
        b.legend()
        b.set_xlim(0, self.n)
        b.set_ylim(0, self.n + 1)

    def event(self, k):
        return f"{self.hours[k - 1][0]}: {self.hours[k - 1][1]} false alarms"

    def result(self):
        a = self.vv["fa_all_test_hours"]
        return f"{a['events']} false alarms in {a['hours']} hours = {a['rate_per_hour']:.2f} per hour (target {self.target})."


class Miss(Exp):
    group = "B  Fix the baseline"
    what = ("Why does the sync still miss frames in BUT rooms? Is the preamble not detected at "
            "all, or detected at the wrong time?")
    how = ("For every tuning trial at 5 dB: was there a hit within 2 ms of the true start? If "
           "not, where was the nearest detection, and where was the strongest echo (tap) "
           "relative to the first arrival?")
    read = ("Top left: hits/misses per room source. Top right: for misses, how late the "
            "strongest echo came after the direct sound. Bottom left: how far the nearest "
            "detection was from the true start. Bottom middle: miss rate by distance. Bottom "
            "right: how many would count as hits under looser scoring rules (from the summary).")
    seconds = 16

    def __init__(self, vid):
        super().__init__()
        self.vid = vid
        self.title = f"B2 · Miss analysis ({vid})"
        self.files = [E2 / "sync" / f"miss_analysis_{vid}.json"]

    def load(self):
        self.d = jload(self.files[0])
        self.rows = self.d["rows"]
        self.n = len(self.rows)

    def setup(self, fig):
        self.ax = panels(fig, 2, 3, 5)

    def draw(self, k):
        a, b, c, d, e = self.ax
        sub = self.rows[:k]
        kinds = ("sim", "mit", "but")
        style(a, "trials so far", "", "trials")
        h = [sum(1 for r in sub if r["kind"] == kd and r["hit"]) for kd in kinds]
        m = [sum(1 for r in sub if r["kind"] == kd and not r["hit"]) for kd in kinds]
        a.bar(kinds, h, color=GREEN, label="hit")
        a.bar(kinds, m, bottom=h, color=RED, label="miss")
        a.legend()
        style(b, "misses: strongest echo after first arrival", "ms", "misses")
        v = [r["peak_minus_first_arrival_ms"] for r in sub if not r["hit"] and finite(r.get("peak_minus_first_arrival_ms"))]
        if v:
            b.hist(np.clip(v, 0, 100), bins=np.arange(0, 102, 4), color=AMBER)
        b.set_xlim(0, 100)
        style(c, "misses: nearest detection to true start", "ms", "misses")
        v = [abs(r["nearest_event_ms"]) for r in sub if not r["hit"] and finite(r.get("nearest_event_ms"))]
        if v:
            c.hist(np.clip(v, 0, 100), bins=np.arange(0, 102, 4), color=RED)
        c.set_xlim(0, 100)
        style(d, "miss rate by distance (measured rooms)", "distance (m)", "miss rate")
        for kd in ("mit", "but"):
            xs, ys = [], []
            for i, (lo, hi) in enumerate(DIST_BINS):
                q = [r for r in sub if r["kind"] == kd and finite(r["distance_m"]) and dbin(r["distance_m"]) == i]
                if q:
                    xs.append((lo + hi) / 2)
                    ys.append(sum(not r["hit"] for r in q) / len(q))
            if xs:
                d.plot(xs, ys, marker="o", color=KIND_C[kd], label=kd)
        d.set_ylim(-0.02, 1)
        if k:
            d.legend()
        style(e, "hits under different scoring rules", "", "share of trials")
        if k >= self.n:
            S = self.d["summary"]
            x = np.arange(3)
            for i, (lab, f) in enumerate((("strict (2 ms)", lambda s: (s["n"] - s["misses"]) / s["n"]),
                                         ("at first arrival", lambda s: s["hits_if_scored_at_first_arrival"] / s["n"]),
                                         ("20 ms tolerance", lambda s: s["hits_if_tolerance_20ms"] / s["n"]))):
                e.bar(x + (i - 1) * 0.27, [f(S[kd]) for kd in kinds], 0.25, color=SERIES[i], label=lab)
            e.set_xticks(x, kinds)
            e.set_ylim(0, 1.1)
            e.legend()
        else:
            waiting(e)

    def event(self, k):
        r = self.rows[k - 1]
        return (f"{r['id']}: {'hit' if r['hit'] else 'MISS'}  nearest detection {r['nearest_event_ms']} ms, "
                f"strongest tap {r['peak_minus_first_arrival_ms']} ms after first arrival")

    def result(self):
        out = []
        for kd, s in self.d["summary"].items():
            out.append(f"{kd}: {s['misses']}/{s['n']} missed; misses with strongest tap after first "
                       f"arrival {s['misses_where_strongest_tap_is_after_first_arrival']}; hits if 20 ms "
                       f"tolerance {s['hits_if_tolerance_20ms']}/{s['n']}")
        return "\n".join(out)


# ------------------------------------------------------------------ B3
def fam(c):
    return "+".join([x for x, on in (("RS", c["rs"]), ("CC", c["conv"]), ("IL", c["interleave"])) if on]) or "none"


class FECAblation(Exp):
    group, title = "B  Fix the baseline", "B3 · FEC / interleaving ablation"
    files = [E2 / "fec" / "ablation.json", E2 / "fec" / "choice.json"]
    what = ("Which error-correction set-up makes the MFSK modem survive real rooms? 76 "
            "configurations: Reed-Solomon, convolutional code, interleaving, tone banks, tone "
            "and gap lengths.")
    how = ("Each configuration decodes the same 400 tuning trials at 5 dB. The rule fixed in "
           "advance: pick the highest Wilson lower bound of exact frames on measured rooms "
           "1–5 m; near-ties go to the higher goodput.")
    read = ("Top left: each configuration as a dot (newest ringed): up = more exact frames, "
            "right = more useful bit/s. Top middle: current top 8. Top right: MIT vs BUT exact "
            "share per configuration. Bottom: exact share grouped by code family, by number of "
            "tone banks, and by tone/gap length.")
    seconds = 20

    def load(self):
        self.r = jload(self.files[0])["results"]
        self.chosen = jload(self.files[1])["chosen"]["name"]
        self.fams = sorted({fam(x["config"]) for x in self.r})
        self.n = len(self.r)

    def setup(self, fig):
        self.ax = panels(fig, 2, 3)

    def group_box(self, ax, sub, key, labels, title):
        style(ax, title, "", "exact share (measured)")
        data = [[x["summary"]["measured_1to5m"]["p"] for x in sub if key(x["config"]) == g] for g in labels]
        if any(data):
            ax.boxplot([d if d else [np.nan] for d in data], tick_labels=[str(g) for g in labels], patch_artist=True,
                       boxprops=dict(facecolor="#1f3a5f", color=ACCENT), medianprops=dict(color=FG),
                       whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                       flierprops=dict(markeredgecolor=MUTED, markersize=2))
            for i, d in enumerate(data):
                ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), d, s=6,
                           color=AMBER, zorder=3)
        ax.set_ylim(-0.02, 1.02)

    def draw(self, k):
        a, b, c, d, e, f = self.ax
        sub = self.r[:k]
        style(a, "configurations tested", "goodput (bit/s)", "exact share (measured 1-5 m)")
        for i, fm in enumerate(self.fams):
            pts = [(x["summary"]["measured_1to5m"]["goodput_bps"], x["summary"]["measured_1to5m"]["p"])
                   for x in sub if fam(x["config"]) == fm]
            if pts:
                a.scatter(*zip(*pts), s=14, color=SERIES[i], label=fm)
        if sub:
            s = sub[-1]["summary"]["measured_1to5m"]
            a.scatter([s["goodput_bps"]], [s["p"]], s=100, facecolors="none", edgecolors=FG)
            a.legend(loc="lower right")
        a.set_ylim(-0.02, 1.02)
        style(b, "top 8 so far (Wilson lower bound)", "lower bound", "")
        top = sorted(sub, key=lambda x: x["summary"]["measured_1to5m"]["ci95"][0])[-8:]
        b.barh(range(len(top)), [x["summary"]["measured_1to5m"]["ci95"][0] for x in top],
               color=[GREEN if x["config"]["name"] == self.chosen else ACCENT for x in top])
        b.set_yticks(range(len(top)), [x["config"]["name"] for x in top], fontsize=5)
        b.set_xlim(0, 1)
        style(c, "MIT vs BUT rooms", "MIT exact share", "BUT exact share")
        c.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=0.7)
        for i, fm in enumerate(self.fams):
            pts = [(x["summary"]["mit"]["p"], x["summary"]["but_all"]["p"]) for x in sub if fam(x["config"]) == fm]
            if pts:
                c.scatter(*zip(*pts), s=12, color=SERIES[i])
        c.set_xlim(0, 1.02)
        c.set_ylim(0, 1.02)
        self.group_box(d, sub, fam, self.fams, "by code family")
        self.group_box(e, sub, lambda cf: cf["banks"], sorted({x["config"]["banks"] for x in self.r}), "by tone banks")
        self.group_box(f, sub, lambda cf: f"{cf['tone_ms']}/{cf['gap_ms']}",
                       sorted({f"{x['config']['tone_ms']}/{x['config']['gap_ms']}" for x in self.r}), "by tone/gap (ms)")

    def event(self, k):
        x = self.r[k - 1]
        s = x["summary"]["measured_1to5m"]
        return f"{x['config']['name']}: {s['exact']}/{s['n']} exact, goodput {s['goodput_bps']:.1f} bit/s"

    def result(self):
        c = next(x for x in self.r if x["config"]["name"] == self.chosen)["summary"]["measured_1to5m"]
        return (f"Chosen: {self.chosen}\n{c['exact']}/{c['n']} exact on measured tuning rooms "
                f"({pct(c['p'])}, lower bound {pct(c['ci95'][0])}), goodput {c['goodput_bps']:.1f} bit/s.")


class FECTest(Exp):
    group, title = "B  Fix the baseline", "B3 · Final test on unseen rooms (once)"
    files = [E2 / "fec" / "test_result.json"]
    what = ("Hypothesis H1: with the chosen FEC, more than 90% of frames arrive exact in measured "
            "rooms at 1–5 m. Tested once, on rooms never used for tuning.")
    how = ("982 test trials (simulated, MIT and BUT rooms) decoded with the frozen configuration. "
           "No changes were allowed after looking at these numbers.")
    read = ("Top left: running exact share on measured 1–5 m rooms with 95% band, vs the 90% "
            "line. Top middle: outcomes per source. Top right: why frames failed. Bottom: exact "
            "share by distance, per BUT room, and airtime of exact frames.")

    def load(self):
        self.d = jload(self.files[0])
        self.rows = self.d["rows"]
        self.n = len(self.rows)
        m = np.array([measured(r) for r in self.rows])
        e = np.array([bool(r["exact"]) for r in self.rows])
        self.cm, self.ce = np.cumsum(m), np.cumsum(m & e)
        self.reasons = [x for x, _ in Counter(r["reason"] for r in self.rows).most_common() if x != "exact"]

    def setup(self, fig):
        self.ax = panels(fig, 2, 3)

    def draw(self, k):
        a, b, c, d, e, f = self.ax
        style(a, "exact share, measured rooms 1-5 m", "measured frames seen", "share exact")
        if k:
            n = self.cm[:k]
            idx = np.where(n > 0)[0]
            if len(idx):
                nn, kk = n[idx], self.ce[:k][idx]
                band = np.array([wilson(int(x), int(y)) for x, y in zip(kk[::5], nn[::5])])
                a.fill_between(nn[::5], band[:, 0], band[:, 1], color=ACCENT, alpha=0.25)
                a.plot(nn, kk / nn, color=ACCENT)
        a.axhline(0.9, color=AMBER, ls="--", lw=1)
        a.text(5, 0.905, "H1 line 90%", color=AMBER)
        a.set_ylim(0.5, 1.0)
        a.set_xlim(0, self.cm[-1])
        sub = self.rows[:k]
        kinds = ("sim", "mit", "but")
        style(b, "outcomes by room source", "", "frames")
        ok = [sum(1 for r in sub if r["kind"] == kd and r["exact"]) for kd in kinds]
        bad = [sum(1 for r in sub if r["kind"] == kd and not r["exact"]) for kd in kinds]
        b.bar(kinds, ok, color=GREEN, label="exact")
        b.bar(kinds, bad, bottom=ok, color=RED, label="failed")
        b.legend()
        style(c, "why frames failed", "", "frames")
        cnt = Counter(r["reason"] for r in sub)
        c.bar(self.reasons, [cnt.get(x, 0) for x in self.reasons], color=[RED, AMBER, SERIES[3], MUTED][:len(self.reasons)])
        c.tick_params(axis="x", rotation=15)
        style(d, "exact share by distance", "distance (m)", "share exact")
        for kd in kinds:
            xs, ys, lo, hi = [], [], [], []
            for i, (l, h) in enumerate(DIST_BINS):
                q = [r for r in sub if r["kind"] == kd and dbin(r["distance_m"]) == i]
                if q:
                    kk = sum(r["exact"] for r in q)
                    w = wilson(kk, len(q))
                    xs.append((l + h) / 2)
                    ys.append(kk / len(q))
                    lo.append(w[0])
                    hi.append(w[1])
            if xs:
                d.plot(xs, ys, marker="o", color=KIND_C[kd], label=kd)
                d.fill_between(xs, lo, hi, color=KIND_C[kd], alpha=0.12)
        d.set_ylim(0, 1.05)
        if k:
            d.legend()
        style(e, "BUT test rooms", "", "share exact")
        rooms = Counter()
        okr = Counter()
        for r in sub:
            if r["kind"] == "but":
                rm = r["id"].split("_")[1]
                rooms[rm] += 1
                okr[rm] += r["exact"]
        if rooms:
            names = sorted(rooms)
            e.bar(names, [okr[x] / rooms[x] for x in names], color=KIND_C["but"])
            for i, x in enumerate(names):
                e.text(i, okr[x] / rooms[x] + 0.02, f"{okr[x]}/{rooms[x]}", ha="center", fontsize=6)
        e.set_ylim(0, 1.12)
        style(f, "airtime per frame", "seconds", "frames")
        at = [r["airtime_s"] for r in sub if finite(r.get("airtime_s"))]
        if at:
            f.hist(at, bins=30, color=ACCENT)

    def event(self, k):
        r = self.rows[k - 1]
        return f"{r['id']} ({r['kind']}, {r['distance_m']} m): {r['reason']}"

    def result(self):
        h = self.d["h1"]
        s = self.d["summary"]["measured_1to5m"]
        return (f"Measured 1-5 m: {s['exact']}/{s['n']} = {pct(s['p'])}  [{pct(s['ci95'][0])}, {pct(s['ci95'][1])}]\n"
                f"H1 as written ({h['as_written']['rule']}): holds = {h['as_written']['holds']}\n"
                f"Simulated rooms separately: {pct(h['p1_simulated_separately']['p'])}\n"
                "So H1 fails narrowly: 88.8%, not above 90%.")


# ------------------------------------------------------------------ B4
class Chrome(Exp):
    group, title = "B  Fix the baseline", "B4 · Real Chrome page vs Python decoder"
    files = [E2 / "sifi_eval" / "chrome_vs_port.json"]
    what = ("The harness decodes in Python. Does the real receiver page running in Chrome agree "
            "with it on the same audio?")
    how = ("The same probe recording was played into the page through Playwright and decoded by "
           "the Python port; the decisions are compared frame by frame.")
    read = ("Left: sync score per frame for page and port, decoded text above (green = exact). "
            "Right: the page's tone confidence per frame (median and minimum).")
    seconds = 6

    def load(self):
        self.d = jload(self.files[0])
        self.n = len(self.d["page"])

    def draw(self, k):
        a, b = self.ax
        style(a, "sync score per frame", "", "sync")
        for i in range(k):
            pg, pt = self.d["page"][i], self.d["port"][i]
            a.bar(i - 0.18, pg["sync"], 0.34, color=ACCENT, label="Chrome page" if i == 0 else None)
            a.bar(i + 0.18, pt["sync"], 0.34, color=AMBER, label="Python port" if i == 0 else None)
            a.text(i, max(pg["sync"], pt["sync"]) + 0.03, f"'{pg['text']}'\n'{pt['text']}'", ha="center",
                   color=GREEN if pg["ok"] and pt["ok"] else RED, fontsize=6)
        labs = [f"frame {i + 1}\n{self.d['page'][i]['tone']}/{self.d['page'][i]['gap']} ms" for i in range(self.n)]
        a.set_xlim(-0.6, self.n - 0.4)
        a.set_ylim(0, 1.1)
        a.set_xticks(range(self.n), labs)
        if k:
            a.legend(loc="upper right")
        style(b, "page: tone confidence", "", "confidence")
        for i in range(k):
            pg = self.d["page"][i]
            b.bar(i - 0.18, pg.get("medConf", 0), 0.34, color=GREEN, label="median" if i == 0 else None)
            b.bar(i + 0.18, pg.get("minConf", 0), 0.34, color=SERIES[3], label="minimum" if i == 0 else None)
        b.set_xlim(-0.6, self.n - 0.4)
        b.set_xticks(range(self.n), labs)
        if k:
            b.legend()

    def event(self, k):
        pg, pt = self.d["page"][k - 1], self.d["port"][k - 1]
        return f"frame {k}: page '{pg['text']}' (sync {pg['sync']}), port '{pt['text']}' (sync {pt['sync']})"

    def result(self):
        return (f"Identical decisions: {self.d['identical_decisions']}\n"
                f"Time offset between page and port clocks: {self.d['offset_s']:.3f} s\n"
                f"Page errors: {len(self.d['page_errors'])}")


class Example(Exp):
    group, title = "B  Fix the baseline", "B4 · Example harness run"
    files = [E2 / "sifi_eval" / "example_b3.json"]
    what = "A demonstration of the new evaluation harness on the B3 modem at three SNRs."
    how = ("40 frames per point; SNR is measured inside the occupied band and converted to "
           "Eb/N0; intervals are Wilson 95%.")
    read = ("Top: frame error rate and goodput. Bottom: bit error rate (decoded, and counting "
            "erased frames), and the harness's own SNR self-check error.")
    seconds = 6

    def load(self):
        self.d = jload(self.files[0])
        self.p = self.d["points"]
        self.n = len(self.p)

    def setup(self, fig):
        self.ax = panels(fig, 2, 2)

    def draw(self, k):
        a, b, c, d = self.ax
        style(a, "frame error rate", "Eb/N0 (dB)", "FER")
        style(b, "goodput", "Eb/N0 (dB)", "bit/s")
        style(c, "bit error rate (upper 95% bound)", "Eb/N0 (dB)", "BER")
        style(d, "SNR self-check: max abs error", "Eb/N0 (dB)", "dB")
        sub = self.p[:k]
        if sub:
            x = [p["ebn0_db"] for p in sub]
            a.errorbar(x, [p["fer"] for p in sub], yerr=[[p["fer"] - p["fer_ci95"][0] for p in sub],
                                                         [p["fer_ci95"][1] - p["fer"] for p in sub]],
                       marker="o", color=ACCENT, capsize=4)
            b.errorbar(x, [p["goodput_bps"] for p in sub],
                       yerr=[[p["goodput_bps"] - p["goodput_ci95_bps"][0] for p in sub],
                             [p["goodput_ci95_bps"][1] - p["goodput_bps"] for p in sub]],
                       marker="o", color=GREEN, capsize=4)
            c.plot(x, [p["ber_decoded_ci95"][1] for p in sub], marker="o", color=ACCENT, label="decoded (upper)")
            c.plot(x, [p["ber_with_erasures_ci95"][1] for p in sub], marker="s", color=AMBER, label="with erasures (upper)")
            c.legend()
            d.bar([f"{v:.1f}" for v in x], [p.get("snr_check_max_abs_error_db", 0) for p in sub], color=SERIES[3])
        a.set_ylim(-0.05, 1.05)

    def event(self, k):
        p = self.p[k - 1]
        return f"Eb/N0 {p['ebn0_db']:.1f} dB: {p['exact']}/{p['frames']} exact, goodput {p['goodput_bps']:.1f} bit/s"

    def result(self):
        return "\n".join(self.event(i + 1) for i in range(self.n))


# ------------------------------------------------------------------ C1
class Design(Exp):
    group, title = "C  Spread spectrum", "C1 · Processing-gain check"
    files = [ROOT / "experiment-3" / "design_numbers.json"]
    what = ("Spread spectrum trades bandwidth for robustness: each bit is spread over many chips. "
            "The theory says the gain is 10·log10(chip rate / bit rate). Does a simulation agree?")
    how = ("Monte Carlo: bits spread with an m-sequence, buried in noise at a chip SNR of "
           "-10 dB, despread; the output SNR is measured. Also tabulated from the same file: "
           "each design's gain and needs, clock drift over a frame, and what an energy "
           "detector could see.")
    read = ("Top left: theory vs measured gain. Top middle: per design, spreading gain vs the "
            "Eb/N0 needed for BER 1e-3. Top right: in-band SNR each design needs (negative = "
            "below the noise). Bottom left: raw bit rate. Bottom middle: clock drift over one "
            "frame in chips. Bottom right: SNR an energy detector needs vs listening time.")
    seconds = 10

    def load(self):
        self.d = jload(self.files[0])
        self.n = 30

    def setup(self, fig):
        self.ax = panels(fig, 2, 3)

    def draw(self, k):
        a, b, c, d, e, f = self.ax
        g = k / self.n
        mc = self.d["processing_gain_monte_carlo"]
        style(a, "processing gain", "", "dB")
        a.bar(["theory", "measured"], [mc["theory_gain_db"] * g, mc["measured_gain_db"] * g], color=[MUTED, ACCENT])
        if g >= 1:
            a.text(0, mc["theory_gain_db"] + 0.4, f"{mc['theory_gain_db']:.2f}", ha="center")
            a.text(1, mc["measured_gain_db"] + 0.4, f"{mc['measured_gain_db']:.2f}", ha="center")
        a.set_ylim(0, 26)
        ds = list(self.d["designs"].items())
        names = [n.replace("_", "\n") for n, _ in ds]
        x = np.arange(len(ds))
        style(b, "gain vs need", "", "dB")
        b.bar(x - 0.2, [v["spreading_gain_db"] * g for _, v in ds], 0.4, color=ACCENT, label="spreading gain")
        b.bar(x + 0.2, [v["ebn0_required_db"] * g for _, v in ds], 0.4, color=AMBER, label="Eb/N0 needed")
        b.set_xticks(x, names, fontsize=5)
        b.legend()
        b.set_ylim(0, 28)
        style(c, "in-band SNR needed", "", "dB")
        c.bar(x, [v["snr_occupied_required_db"] * g for _, v in ds], color=GREEN)
        c.axhline(0, color=MUTED, lw=0.6)
        c.set_xticks(x, names, fontsize=5)
        style(d, "raw bit rate", "", "bit/s")
        d.bar(x, [v["raw_bit_rate_bps"] * g for _, v in ds], color=SERIES[3])
        d.set_xticks(x, names, fontsize=5)
        style(e, "clock drift over one frame", "clock error", "chips")
        dr = self.d["clock"]["drift_over_frame_chips"]
        e.bar(list(dr), [v * g for v in dr.values()], color=[GREEN if v < 0.5 else RED for v in dr.values()])
        e.axhline(0.5, color=AMBER, ls="--", lw=0.8)
        style(f, "energy detector: SNR needed (P_D 0.5)", "listening time", "SNR (dB)")
        ed = self.d.get("energy_detector", {}).get("snr_detectable_db", {})
        if ed:
            f.plot(list(ed), [v * g for v in ed.values()], marker="o", color=RED)

    def event(self, k):
        mc = self.d["processing_gain_monte_carlo"]
        return f"{mc['n_bits']} bits at chip SNR {mc['chip_snr_db']} dB -> output SNR {mc['output_snr_db']:.2f} dB"

    def result(self):
        mc = self.d["processing_gain_monte_carlo"]
        return (f"Measured gain {mc['measured_gain_db']:.2f} dB vs theory {mc['theory_gain_db']:.2f} dB "
                f"({mc['n_bits']} bits).\n" + "\n".join(
                    f"{n}: gain {v['spreading_gain_db']:.1f} dB, needs {v['ebn0_required_db']:.1f} dB"
                    for n, v in self.d["designs"].items()))


# ------------------------------------------------------------------ C2
class AWGN(Exp):
    group, title = "C  Spread spectrum", "C2 · AWGN gate vs theory"
    files = [E3 / "awgn_ber.json"]
    what = ("Before the rooms: are the three new modems built correctly? In plain white noise "
            "each must match its textbook bit error curve.")
    how = ("Uncoded 500-bit frames, one correlator, at least 100 errors or 400 000 bits per "
           "point. Pass rule: Eb/N0 at BER 1e-3 within 0.5 dB of theory.")
    read = ("Top left: measured BER (dots, 95% intervals) vs theory (dashed) as each point "
            "finishes. Top right: measured ÷ theory (1 = perfect). Bottom left: bits simulated "
            "per point. Bottom right: the gate: gap to theory at BER 1e-3 vs the ±0.5 dB limit.")

    def load(self):
        self.d = jload(self.files[0])["modems"]
        self.pts = [(m, p) for m, v in self.d.items() for p in v["points"]]
        self.n = len(self.pts)

    def setup(self, fig):
        self.ax = panels(fig, 2, 2)

    def draw(self, k):
        a, b, c, d = self.ax
        style(a, "bit error rate in white noise", "Eb/N0 (dB)", "BER")
        style(b, "measured / theory", "Eb/N0 (dB)", "ratio")
        style(c, "bits simulated per point", "Eb/N0 (dB)", "bits")
        a.set_yscale("log")
        c.set_yscale("log")
        b.set_yscale("log")
        for m, v in self.d.items():
            x = [p["ebn0_db"] for p in v["points"]]
            a.plot(x, [p["theory"] for p in v["points"]], ls="--", lw=1, color=MODEM_C[m])
            sub = [p for (mm, p) in self.pts[:k] if mm == m]
            pos = [p for p in sub if p["ber"] > 0]
            if pos:
                a.errorbar([p["ebn0_db"] for p in pos], [p["ber"] for p in pos],
                           yerr=[[p["ber"] - max(p["ci95"][0], 1e-7) for p in pos], [p["ci95"][1] - p["ber"] for p in pos]],
                           fmt="o", ms=3, color=MODEM_C[m], capsize=2, label=m)
                b.plot([p["ebn0_db"] for p in pos], [p["ber"] / p["theory"] for p in pos], marker="o", ms=3,
                       color=MODEM_C[m])
            if sub:
                c.plot([p["ebn0_db"] for p in sub], [p["bits"] for p in sub], marker="o", ms=3, color=MODEM_C[m])
        a.axhline(1e-3, color=MUTED, lw=0.6)
        a.set_ylim(1e-5, 1)
        b.axhline(1, color=MUTED, lw=0.6)
        b.set_ylim(0.1, 10)
        if k:
            a.legend()
        style(d, "gate: gap to theory at BER 1e-3", "", "dB")
        done = [m for m in self.d if all((m, p) in [(mm, pp) for mm, pp in self.pts[:k]] for p in self.d[m]["points"])]
        d.bar(done, [self.d[m]["gap_db"] for m in done], color=[MODEM_C[m] for m in done])
        d.axhspan(-0.5, 0.5, color=GREEN, alpha=0.1)
        d.axhline(0.5, color=AMBER, ls="--", lw=0.8)
        d.axhline(-0.5, color=AMBER, ls="--", lw=0.8)
        d.set_ylim(-0.8, 0.8)
        d.set_xlim(-0.6, 2.6)

    def event(self, k):
        m, p = self.pts[k - 1]
        return f"{m} at {p['ebn0_db']} dB: {p['errors']} errors in {p['bits']} bits (BER {p['ber']:.2e}, theory {p['theory']:.2e})"

    def result(self):
        return "\n".join(f"{m}: needs {v['ebn0_at_ber1e3_measured']:.2f} dB vs theory "
                         f"{v['ebn0_at_ber1e3_theory']:.2f} dB (gap {v['gap_db']:+.2f}) pass={v['within_0p5_db']}"
                         for m, v in self.d.items())


class Rake(Exp):
    group, title = "C  Spread spectrum", "C2 · RAKE finger choice"
    files = [E3 / "rake_choice.json"]
    what = ("A RAKE receiver adds up several echoes (fingers) of the signal. How many fingers "
            "should each modem use in real rooms?")
    how = "400 tuning trials at Eb/N0 16 dB for L = 1, 2, 4, 8; the lowest FER on measured rooms wins, ties go to fewer."
    read = ("Top left: FER per number of fingers (ringed = chosen). Top right: goodput. Bottom "
            "left: erased frames (sync lost or CRC failed). Bottom right: simulated vs measured rooms.")
    seconds = 8

    def load(self):
        self.d = jload(self.files[0])
        self.steps = [(m, L) for m, v in self.d["choice"].items() for L in v["fer_by_L"]]
        self.n = len(self.steps)

    def setup(self, fig):
        self.ax = panels(fig, 2, 2)

    def s(self, m, L):
        return self.d["summary"][f"{m}|L{L}|16"]

    def draw(self, k):
        a, b, c, d = self.ax
        mods = list(self.d["choice"])
        Ls = list(self.d["choice"][mods[0]]["fer_by_L"])
        style(a, "FER by RAKE fingers (measured 1-5 m)", "", "FER")
        style(b, "goodput (measured 1-5 m)", "", "bit/s")
        style(c, "erased frames (measured 1-5 m)", "", "frames")
        style(d, "FER: simulated vs measured rooms", "measured FER", "simulated FER")
        d.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=0.6)
        for (m, L) in self.steps[:k]:
            v = self.d["choice"][m]
            x = mods.index(m) + (Ls.index(L) - 1.5) * 0.2
            chosen = str(v["L"]) == L
            lab = f"L={L}" if mods.index(m) == 0 else None
            s = self.s(m, L)
            a.bar(x, v["fer_by_L"][L], 0.18, color=SERIES[Ls.index(L)], edgecolor=FG if chosen else "none", lw=2, label=lab)
            b.bar(x, s["measured_1to5m"]["goodput_bps"], 0.18, color=SERIES[Ls.index(L)])
            c.bar(x, s["measured_1to5m"]["erasures"], 0.18, color=SERIES[Ls.index(L)])
            d.scatter(s["measured_1to5m"]["fer"], s["sim_1to5m"]["fer"], color=MODEM_C[m], s=20 + 10 * Ls.index(L))
        for ax in (a, b, c):
            ax.set_xticks(range(len(mods)), mods)
        a.set_ylim(0, 0.7)
        d.set_xlim(0, 0.7)
        d.set_ylim(0, 0.7)
        if k:
            a.legend()

    def event(self, k):
        m, L = self.steps[k - 1]
        return f"{m}, L={L}: FER {self.d['choice'][m]['fer_by_L'][L]:.3f}"

    def result(self):
        return "\n".join(f"{m}: L = {v['L']}" for m, v in self.d["choice"].items()) + f"\nrule: {self.d['rule']}"


class Rooms(Exp):
    group = "C  Spread spectrum"
    seconds = 24

    def __init__(self, test):
        super().__init__()
        self.test = test
        self.title = "C2 · Spread spectrum vs MFSK, test rooms (once)" if test else "C2 · Spread spectrum vs MFSK, tuning rooms"
        self.files = [E3 / ("rooms_test.json" if test else "rooms_tuning.json")]
        self.what = ("Hypothesis H2: at the same goodput (~13 bit/s) and the same Eb/N0 per payload bit, "
                     "a spread-spectrum modem beats the 96-MFSK in real rooms." +
                     (" This is the one-shot test on unseen rooms." if test else
                      " This is the tuning run used to set things up."))
        self.how = ("Every modem sends coded 66-bit frames through the same room responses at Eb/N0 "
                    "8–32 dB. A frame counts only if all bits are right. Scored on measured rooms "
                    "1–5 m." + (" Pre-declared decision point: 28 dB, challenger W1." if test else ""))
        self.read = ("Top left: FER vs Eb/N0 per modem (lower = better), with 95% bands. Top "
                     "middle: share of frames erased (no sync / CRC fail). Top right: every frame "
                     "so far. Bottom left/middle: FER in MIT rooms and in BUT rooms separately. "
                     "Bottom right: FER vs distance at 28 dB.")

    def load(self):
        self.d = jload(self.files[0])
        rows = self.d["rows"]
        self.rows = rows
        self.n = len(rows)
        self.grid = self.d["grid"]
        self.mods = ["MFSK", "W1", "W2", "W3"]
        m = np.array([measured(r) for r in rows])
        ex = np.array([bool(r["exact"]) for r in rows])
        er = np.array([bool(r["erased"]) for r in rows])
        kind = np.array([r["kind"] for r in rows])
        mod = np.array([r["modem"] for r in rows])
        eb = np.array([r["ebn0_db"] for r in rows])
        dist = np.array([dbin(r["distance_m"]) if 1 <= r["distance_m"] <= 5 else -1 for r in rows])
        cs = np.cumsum
        self.cum = {}
        for mo in self.mods:
            for e in self.grid:
                g = (mod == mo) & (eb == e)
                self.cum[(mo, e)] = (cs(g & m), cs(g & m & ex), cs(g & m & er))
                for kd in ("mit", "but"):
                    gk = g & (kind == kd) & m
                    self.cum[(mo, e, kd)] = (cs(gk), cs(gk & ex))
            for i in range(len(DIST_BINS)):
                g = (mod == mo) & (eb == 28.0) & (dist == i) & np.isin(kind, ["mit", "but"])
                self.cum[(mo, "d", i)] = (cs(g), cs(g & ex))
            self.cum[mo] = (cs((mod == mo) & ex), cs((mod == mo) & er), cs((mod == mo) & ~ex & ~er))

    def setup(self, fig):
        self.ax = panels(fig, 2, 3)

    def curve(self, ax, i, key, band=False):
        for mo in self.mods:
            pts = []
            for e in self.grid:
                n, kk = self.cum[key(mo, e)][:2]
                if i >= 0 and n[i] > 0:
                    lo, hi = wilson(int(n[i] - kk[i]), int(n[i]))
                    pts.append((e, 1 - kk[i] / n[i], lo, hi))
            if pts:
                x, y, lo, hi = zip(*pts)
                ax.plot(x, y, marker="o", ms=3, color=MODEM_C[mo], label=mo)
                if band:
                    ax.fill_between(x, lo, hi, color=MODEM_C[mo], alpha=0.12)
        ax.set_ylim(-0.02, 1.02)

    def draw(self, k):
        a, b, c, d, e, f = self.ax
        i = k - 1
        style(a, "FER, measured rooms 1-5 m", "Eb/N0 per payload bit (dB)", "FER")
        self.curve(a, i, lambda mo, e: (mo, e), band=True)
        if self.test:
            a.axvline(self.d["h2"]["point_ebn0_db"], color=AMBER, ls=":", lw=1)
        if k:
            a.legend()
        style(b, "erased share, measured 1-5 m", "Eb/N0 (dB)", "erased")
        for mo in self.mods:
            pts = [(e, self.cum[(mo, e)][2][i] / self.cum[(mo, e)][0][i]) for e in self.grid
                   if i >= 0 and self.cum[(mo, e)][0][i] > 0]
            if pts:
                b.plot(*zip(*pts), marker="o", ms=3, color=MODEM_C[mo])
        b.set_ylim(-0.02, 1.02)
        style(c, "every frame so far", "", "frames")
        if i >= 0:
            ok = [self.cum[mo][0][i] for mo in self.mods]
            erz = [self.cum[mo][1][i] for mo in self.mods]
            wr = [self.cum[mo][2][i] for mo in self.mods]
            c.bar(self.mods, ok, color=GREEN, label="exact")
            c.bar(self.mods, erz, bottom=ok, color=RED, label="erased")
            c.bar(self.mods, wr, bottom=np.add(ok, erz), color=AMBER, label="wrong bits")
            c.legend()
        style(d, "FER, MIT rooms", "Eb/N0 (dB)", "FER")
        self.curve(d, i, lambda mo, e: (mo, e, "mit"))
        style(e, "FER, BUT rooms", "Eb/N0 (dB)", "FER")
        self.curve(e, i, lambda mo, e: (mo, e, "but"))
        style(f, "FER vs distance at 28 dB", "distance (m)", "FER")
        for mo in self.mods:
            pts = []
            for j, (lo, hi) in enumerate(DIST_BINS):
                n, kk = self.cum[(mo, "d", j)]
                if i >= 0 and n[i] > 0:
                    pts.append(((lo + hi) / 2, 1 - kk[i] / n[i]))
            if pts:
                f.plot(*zip(*pts), marker="o", ms=3, color=MODEM_C[mo])
        f.set_ylim(-0.02, 1.02)

    def event(self, k):
        r = self.rows[k - 1]
        res = "exact" if r["exact"] else ("erased" if r["erased"] else f"{r['bit_errors']} bit errors")
        return f"{r['modem']} @ {r['ebn0_db']:g} dB  room {r['id']} ({r['distance_m']} m): {res}"

    def result(self):
        out = []
        for e in self.grid:
            row = []
            for mo in self.mods:
                key = next(kk for kk in self.d["summary"] if kk.startswith(mo + "|") and kk.endswith(f"|{e:g}"))
                row.append(f"{mo} {pct(self.d['summary'][key]['measured_1to5m']['fer'])}")
            out.append(f"{e:g} dB: " + ", ".join(row))
        if self.test:
            h = self.d["h2"]
            c, mf = h["challenger_measured"], h["mfsk_measured"]
            out.append(f"\nH2 at {h['point_ebn0_db']:g} dB: {h['challenger']} FER {pct(c['fer'])} "
                       f"[{pct(c['fer_ci95'][0])}, {pct(c['fer_ci95'][1])}] vs MFSK {pct(mf['fer'])} "
                       f"[{pct(mf['fer_ci95'][0])}, {pct(mf['fer_ci95'][1])}] -> {h['verdict']}")
        return "FER (measured 1-5 m):\n" + "\n".join(out)


class Speed(Exp):
    group, title = "C  Spread spectrum", "C2 · Real-time speed"
    files = [E3 / "speed.json"]
    what = "Can each receiver decode a frame faster than the frame takes to play?"
    how = "Median over 20 repetitions of encoding and decoding one frame on the author's laptop."
    read = ("Left: decode time vs frame length (log scale). Middle: encode time. Right: "
            "real-time factor (decode time ÷ audio length; below 1 = real time).")
    seconds = 8

    def load(self):
        self.d = jload(self.files[0])
        self.n = 30

    def setup(self, fig):
        self.ax = panels(fig, 1, 3)

    def draw(self, k):
        a, b, c = self.ax
        g = k / self.n
        ms = list(self.d["modems"])
        M = self.d["modems"]
        x = np.arange(len(ms))
        style(a, "decode time vs audio length", "", "seconds")
        a.bar(x - 0.2, [M[m]["audio_s"] * g + 1e-9 for m in ms], 0.4, color=MUTED, label="frame audio")
        a.bar(x + 0.2, [M[m]["decode_s_median"] * g + 1e-9 for m in ms], 0.4, color=[MODEM_C[m] for m in ms], label="decode")
        a.set_yscale("log")
        a.set_ylim(0.01, 10)
        a.set_xticks(x, ms)
        a.legend()
        style(b, "encode time", "", "ms")
        b.bar(ms, [M[m]["encode_s_median"] * 1000 * g for m in ms], color=[MODEM_C[m] for m in ms])
        style(c, "real-time factor", "", "decode / audio")
        c.bar(ms, [M[m]["realtime_factor"] * g for m in ms], color=[MODEM_C[m] for m in ms])

    def result(self):
        return f"machine: {self.d['machine']}\n" + "\n".join(
            f"{m}: decode {v['decode_s_median'] * 1000:.0f} ms for {v['audio_s']:.2f} s of audio "
            f"(real-time factor {v['realtime_factor']:.3f})" for m, v in self.d["modems"].items())


# ------------------------------------------------------------------ C3
DETS = ["energy_wide", "energy_band", "flatness", "kurtosis", "cyclo_chip", "cyclo_carrier", "cnn"]
C3MODS = ["MFSK", "W1", "W2", "W3"]


class CNNTrain(Exp):
    group, title = "C  Spread spectrum", "C3 · CNN detector training"
    files = [E3 / "c3" / "train.json"]
    what = ("Willie, the eavesdropper, gets a small neural network (CNN) trained to spot each "
            "waveform in room noise: one network per waveform.")
    how = ("Spectrogram windows from tuning rooms only: 1400 with the signal, 1400 noise only. "
           "12 epochs each, PyTorch on CPU, about 6 000 parameters per network.")
    read = ("Left: training loss per epoch (lower = better at telling signal from noise). "
            "Middle: loss drop per epoch. Right: data and network size.")
    seconds = 10

    def load(self):
        self.d = jload(self.files[0])
        self.steps = [(m, e) for m in C3MODS for e in range(self.d["models"][m]["epochs"])]
        self.n = len(self.steps)

    def setup(self, fig):
        self.ax = panels(fig, 1, 3)

    def draw(self, k):
        a, b, c = self.ax
        style(a, "training loss", "epoch", "loss")
        style(b, "improvement per epoch", "epoch", "Δ loss")
        for m in C3MODS:
            ep = [e for (mm, e) in self.steps[:k] if mm == m]
            L = self.d["models"][m]["loss"]
            if ep:
                a.plot([e + 1 for e in ep], [L[e] for e in ep], marker="o", ms=3, color=MODEM_C[m], label=m)
                if len(ep) > 1:
                    b.plot([e + 1 for e in ep[1:]], [L[e - 1] - L[e] for e in ep[1:]], marker="o", ms=3, color=MODEM_C[m])
        a.set_xlim(0.5, 12.5)
        b.axhline(0, color=MUTED, lw=0.6)
        if k:
            a.legend()
        style(c, "training data and networks", "", "")
        labs = ["signal windows", "noise windows", "tuning silences", "parameters"]
        vals = [self.d["n_train_h1"], self.d["n_train_h0"], self.d["silence_files"]["tuning"],
                self.d["models"]["W1"]["params"]]
        g = k / self.n
        c.barh(labs, [v * g for v in vals], color=[GREEN, MUTED, ACCENT, AMBER])
        for i, v in enumerate(vals):
            if g >= 1:
                c.text(v, i, f" {v}", va="center")

    def event(self, k):
        m, e = self.steps[k - 1]
        return f"{m} network, epoch {e + 1}: loss {self.d['models'][m]['loss'][e]:.4f}"

    def result(self):
        return "\n".join(f"{m}: final loss {v['loss'][-1]:.4f}, {v['params']} parameters, {v['size_bytes']} bytes"
                         for m, v in self.d["models"].items())


class Calib(Exp):
    group, title = "C  Spread spectrum", "C3 · Detector thresholds (false-alarm check)"
    files = [E3 / "c3" / "thresholds.json", E3 / "c3" / "test.json"]
    what = ("Every detector needs a threshold so that it cries wolf on only 1% of noise-only "
            "windows (P_FA = 0.01). Do the thresholds hold on rooms they never saw?")
    how = ("Thresholds were set on 10 000 noise windows from tuning rooms (those windows are "
           "not stored, so they are not replayed). This replay runs the 3 000 noise-only "
           "windows from the test rooms against the frozen thresholds.")
    read = ("Top left: realised false-alarm rate per waveform and detector (target 1%). Top "
            "right: running false-alarm rate of each W1 detector. Bottom: score distributions "
            "of noise windows for the W1 CNN and the cyclostationary chip-rate detector, with "
            "thresholds. Far right: false alarms per test room.")

    def load(self):
        self.thr = jload(self.files[0])["thresholds"]
        self.h0 = jload(self.files[1])["h0"]
        self.n = len(self.h0)
        self.cum = {}
        for m in C3MODS:
            for d in DETS:
                v = np.array([r[m][d] for r in self.h0], dtype=float)
                self.cum[(m, d)] = np.cumsum(v > self.thr[m][d])
        self.cnn = np.array([r["W1"]["cnn"] for r in self.h0], dtype=float)
        self.cyc = np.array([r["W1"]["cyclo_chip"] for r in self.h0], dtype=float)
        self.room = [r["room"] for r in self.h0]
        self.rooms = sorted(set(self.room))
        self.any_fa = np.array([any(r[m][d] > self.thr[m][d] for m in C3MODS for d in DETS) for r in self.h0])

    def setup(self, fig):
        self.ax = panels(fig, 2, 3, 5)

    def draw(self, k):
        a, b, c, d, e = self.ax
        style(a, "realised false-alarm rate so far", "", "", grid=False)
        M = np.array([[self.cum[(m, x)][k - 1] / k if k else 0 for x in DETS] for m in C3MODS])
        a.imshow(M, cmap="magma", vmin=0, vmax=0.03, aspect="auto")
        for i in range(len(C3MODS)):
            for j in range(len(DETS)):
                a.text(j, i, f"{100 * M[i, j]:.1f}%", ha="center", va="center", fontsize=6,
                       color="black" if M[i, j] > 0.015 else FG)
        a.set_xticks(range(len(DETS)), [x.replace("_", "\n") for x in DETS], fontsize=5)
        a.set_yticks(range(len(C3MODS)), C3MODS)
        style(b, "W1 detectors: running false-alarm rate", "noise windows", "P_FA")
        if k > 1:
            x = np.arange(1, k + 1)
            for j, det in enumerate(DETS):
                b.plot(x, self.cum[("W1", det)][:k] / x, color=SERIES[j], lw=1, label=det)
            b.legend(ncol=2)
        b.axhline(0.01, color=AMBER, ls="--", lw=0.8)
        b.set_ylim(0, 0.05)
        style(c, "W1 CNN score on noise", "score", "windows")
        if k:
            c.hist(self.cnn[:k], bins=50, color=ACCENT)
        c.axvline(self.thr["W1"]["cnn"], color=AMBER, ls="--")
        style(d, "W1 cyclostationary (chip rate) on noise", "score", "windows")
        if k:
            d.hist(self.cyc[:k], bins=50, color=SERIES[4])
        d.axvline(self.thr["W1"]["cyclo_chip"], color=AMBER, ls="--")
        style(e, "windows with any false alarm, per room", "", "share")
        if k:
            cnt = Counter(self.room[:k])
            fa = Counter(rm for rm, f in zip(self.room[:k], self.any_fa[:k]) if f)
            names = [rm for rm in self.rooms if cnt[rm]]
            e.bar([x.replace("VUT_FIT_", "") for x in names], [fa[x] / cnt[x] for x in names], color=RED)

    def event(self, k):
        r = self.h0[k - 1]
        return f"noise window {k} from room {r['room']}: W1 CNN score {r['W1']['cnn']:.2f} (threshold {self.thr['W1']['cnn']:.2f})"

    def result(self):
        out = [f"Realised P_FA on {self.n} test noise windows (target 1%):"]
        for m in C3MODS:
            out.append(m + ": " + ", ".join(f"{d} {pct(self.cum[(m, d)][-1] / self.n)}" for d in DETS))
        out.append("kurtosis has no usable threshold (NaN in thresholds.json), so it never fires.")
        return "\n".join(out)


class Detect(Exp):
    group, title = "C  Spread spectrum", "C3 · Detectability: Willie vs every waveform"
    files = [E3 / "c3" / "summary.json", E3 / "c3" / "test.json", E3 / "c3" / "thresholds.json"]
    what = ("Hypothesis H3: the spread-spectrum waveforms are hard to detect. Whenever Bob can "
            "still decode, can Willie, listening in the same room, notice the transmission?")
    how = ("Test rooms only, used once. 250 signal windows per waveform and power, plus 3 000 "
           "noise-only windows. Seven detectors: energy (2), spectral flatness, kurtosis, "
           "cyclostationary at chip rate and carrier, and the CNN. P_D measured at P_FA = 1%.")
    read = ("Four panels (one per waveform): Willie's detection probability vs Bob's Eb/N0 per "
            "detector, filling in window by window; dashed white = Bob's frame error rate. If "
            "detector lines are high where Bob's FER is low, Willie wins. Also: the CNN on all "
            "waveforms, best AUC, the Rustle-style error (0 = Willie perfect, 1 = blind), "
            "Willie's SNR, and CNN scores: signal vs noise at the current power.")
    seconds = 26

    def load(self):
        self.S = jload(self.files[0])
        te = jload(self.files[1])
        self.thr = jload(self.files[2])["thresholds"]
        self.grid = te["grid"]
        self.per = te["n_h1_per_point"]
        self.hit, self.rooms, self.cnn, self.snr = {}, {}, {}, {}
        for m in C3MODS:
            for e in self.grid:
                rows = te["h1"][m][str(e)]
                self.rooms[(m, e)] = [r["ir"] for r in rows]
                self.cnn[(m, e)] = np.array([r["cnn"] for r in rows], dtype=float)
                self.snr[(m, e)] = np.array([r["snr_willie_db"] for r in rows], dtype=float)
                for d in DETS:
                    self.hit[(m, e, d)] = np.cumsum(np.array([r[d] for r in rows], dtype=float) > self.thr[m][d])
        self.h0cnn = np.array([r["W3"]["cnn"] for r in te["h0"]], dtype=float)
        self.n = len(self.grid) * self.per

    def setup(self, fig):
        self.ax = panels(fig, 3, 3)

    def pd_series(self, m, d, ei, j):
        xs, ys = [], []
        for i, e in enumerate(self.grid):
            if i < ei:
                xs.append(e)
                ys.append(self.hit[(m, e, d)][-1] / self.per)
            elif i == ei and j > 0:
                xs.append(e)
                ys.append(self.hit[(m, e, d)][j - 1] / j)
        return xs, ys

    def draw(self, k):
        ei, j = divmod(k, self.per)
        slots = [0, 1, 3, 4]
        for si, m in zip(slots, C3MODS):
            a = self.ax[si]
            style(a, f"{m}: Willie P_D at 1% false alarms", "Bob Eb/N0 (dB)", "P_D")
            for di, d in enumerate(DETS):
                xs, ys = self.pd_series(m, d, ei, j)
                if xs:
                    a.plot(xs, ys, marker="o", ms=2, lw=1.4 if d == "cnn" else 0.8, color=SERIES[di],
                           label=d if si == 0 else None)
            bx = [e for i, e in enumerate(self.grid) if i < ei or (i == ei and j > 0)]
            if bx:
                a.plot(bx, [self.S["modems"][m]["bob"][f"{e:.1f}"]["fer"] for e in bx], ls="--", color=FG, lw=1)
            a.set_ylim(-0.03, 1.03)
            a.set_xlim(self.grid[0] - 1, self.grid[-1] + 1)
        if k:
            self.ax[0].legend(ncol=2, loc="center left", fontsize=5)
        a = self.ax[2]
        style(a, "CNN P_D, all waveforms", "Bob Eb/N0 (dB)", "P_D")
        for m in C3MODS:
            xs, ys = self.pd_series(m, "cnn", ei, j)
            if xs:
                a.plot(xs, ys, marker="o", ms=2.5, color=MODEM_C[m], label=m)
        a.set_ylim(-0.03, 1.03)
        if k:
            a.legend()
        done = self.grid[:ei]
        a = self.ax[5]
        style(a, "best AUC per finished point", "Bob Eb/N0 (dB)", "AUC")
        for m in C3MODS:
            if done:
                a.plot(done, [max(v["auc"] for v in self.S["modems"][m]["points"][f"{e:.1f}"]["detectors"].values())
                              for e in done], marker="o", ms=2.5, color=MODEM_C[m])
        a.axhline(0.5, color=MUTED, ls="--", lw=0.6)
        a.set_ylim(0.4, 1.02)
        a = self.ax[6]
        style(a, "Rustle-style error (best detector)", "Bob Eb/N0 (dB)", "P_M + P_FA")
        for m in C3MODS:
            if done:
                a.plot(done, [min(v["rustle_error"] for v in self.S["modems"][m]["points"][f"{e:.1f}"]["detectors"].values())
                              for e in done], marker="o", ms=2.5, color=MODEM_C[m])
        a.set_ylim(-0.03, 1.03)
        a = self.ax[7]
        style(a, "Willie's in-band SNR", "Bob Eb/N0 (dB)", "Willie SNR (dB)")
        for m in C3MODS:
            xs, ys = [], []
            for i, e in enumerate(self.grid):
                if i < ei:
                    xs.append(e)
                    ys.append(float(np.mean(self.snr[(m, e)])))
                elif i == ei and j > 0:
                    xs.append(e)
                    ys.append(float(np.mean(self.snr[(m, e)][:j])))
            if xs:
                a.plot(xs, ys, marker="o", ms=2.5, color=MODEM_C[m])
        a = self.ax[8]
        e = self.grid[min(ei, len(self.grid) - 1)]
        jj = j if ei < len(self.grid) else self.per
        style(a, f"W3 CNN score at {e:g} dB: signal vs noise", "score", "density")
        a.hist(self.h0cnn, bins=50, color=MUTED, alpha=0.6, density=True, label="noise only")
        if jj:
            a.hist(self.cnn[("W3", e)][:jj], bins=30, color=MODEM_C["W3"], alpha=0.7, density=True, label="W3 present")
        a.axvline(self.thr["W3"]["cnn"], color=AMBER, ls="--")
        a.legend()

    def event(self, k):
        ei, j = divmod(k - 1, self.per)
        e = self.grid[ei]
        return f"Bob Eb/N0 {e:g} dB, window {j + 1}/{self.per}: room {self.rooms[('W1', e)][j]}"

    def result(self):
        out = []
        for m in C3MODS:
            r = []
            for e in self.grid:
                p = self.S["modems"][m]["points"][f"{e:.1f}"]
                bob = self.S["modems"][m]["bob"][f"{e:.1f}"]["fer"]
                r.append(f"{e:g} dB: Bob FER {pct(bob)}, best {p['best_detector']} P_D {pct(p['detectors'][p['best_detector']]['pd'])}")
            out.append(m + "\n  " + "\n  ".join(r))
        return "\n".join(out) + "\n\nThe CNN detects every waveform wherever Bob can decode: H3 does not hold."


# ------------------------------------------------------------------ C4 (live from checkpoints)
C4 = E3 / "c4" / "cache"
JKINDS = ["tone", "multitone", "bandnoise", "sweep_fast", "sweep_slow", "pulsed10", "pulsed50", "noisex"]


def cached(d):
    fs = sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime) if d.exists() else []
    out = []
    for p in fs:
        try:
            out.append(jload(p))
        except Exception:
            pass
    return out


class JamAWGN(Exp):
    group, title, status = "C  Spread spectrum", "C4 · Jamming theory check", "running"
    files = [C4 / "awgn"]
    what = ("A jammer tries to drown the link. Theory predicts how much stronger than the signal "
            "a jammer must be (JSR) to cause errors. Do the modems behave as theory says?")
    how = ("No room, negligible background noise, uncoded 500-bit frames, one correlator. W1 and "
           "W3 against a tone at the carrier; W1, W2 and W3 against noise filling the band. JSR "
           "0–34 dB in 2 dB steps; 100 errors or 200 000 bits per point. Erased frames (sync "
           "lost) count as all bits wrong.")
    read = ("Top left: BER vs JSR as checkpoints were written (true run order); dashed = theory; "
            "points at the bottom edge = zero errors. Top right: BER on frames that kept sync "
            "only (the demodulator alone). Bottom left: share of frames that lost sync. Bottom "
            "right: bits simulated per point. STILL RUNNING: re-select to load new points.")

    def load(self):
        try:
            import analyze_c4 as A
            self.theory = A.theory
        except Exception:
            self.theory = None
        self.pts = cached(self.files[0])
        self.n = max(1, len(self.pts))

    def setup(self, fig):
        self.ax = panels(fig, 2, 2)

    KEYS = [("W1", "tone"), ("W3", "tone"), ("W1", "bandnoise"), ("W3", "bandnoise"), ("W2", "bandnoise")]

    def series(self, k, w, kd, f):
        return sorted((p["jsr_db"], f(p)) for p in self.pts[:k] if p["modem"] == w and p["jammer"] == kd)

    def draw(self, k):
        a, b, c, d = self.ax
        style(a, f"BER vs JSR ({len(self.pts)}/90 points)", "JSR (dB)", "BER")
        style(b, "BER on synced frames only", "JSR (dB)", "BER")
        style(c, "frames that lost sync", "JSR (dB)", "share")
        style(d, "bits simulated per point", "JSR (dB)", "bits")
        for ax in (a, b, d):
            ax.set_yscale("log")
        js = np.arange(0, 35, 0.5)
        for i, (w, kd) in enumerate(self.KEYS):
            col = SERIES[i]
            if self.theory:
                y = [self.theory(w, kd, j) for j in js]
                a.plot(js, np.clip(np.nan_to_num(y, nan=0.5), 1e-6, 1), ls="--", lw=0.9, color=col)
                b.plot(js, np.clip(np.nan_to_num(y, nan=0.5), 1e-6, 1), ls="--", lw=0.6, color=col)
            s = self.series(k, w, kd, lambda p: p["ber"])
            if s:
                a.plot([x[0] for x in s], [max(x[1], 1.2e-6) for x in s], marker="o", ms=3, lw=1, color=col,
                       label=f"{w} vs {kd}")
            s = self.series(k, w, kd, lambda p: p["ber_synced"])
            s = [x for x in s if x[1] is not None]
            if s:
                b.plot([x[0] for x in s], [max(x[1], 1.2e-6) for x in s], marker="o", ms=3, lw=1, color=col)
            s = self.series(k, w, kd, lambda p: p["erased_frames"] / p["frames"])
            if s:
                c.plot(*zip(*s), marker="o", ms=3, color=col)
            s = self.series(k, w, kd, lambda p: p["bits"])
            if s:
                d.plot(*zip(*s), marker="o", ms=3, color=col)
        for ax in (a, b):
            ax.axhline(1e-3, color=MUTED, lw=0.6)
            ax.set_ylim(1e-6, 1)
        for ax in (a, b, c, d):
            ax.set_xlim(-1, 35)
        c.set_ylim(-0.03, 1.03)
        if k and self.pts:
            a.legend()
        if not self.pts:
            waiting(a, "no points finished yet")

    def event(self, k):
        if not self.pts:
            return "waiting for the first checkpoint"
        p = self.pts[k - 1]
        return (f"{p['modem']} vs {p['jammer']} at JSR {p['jsr_db']:g} dB: {p['errors']} errors in {p['bits']} bits, "
                f"{p['erased_frames']}/{p['frames']} frames lost sync")

    def result(self):
        return (f"{len(self.pts)} of 90 points finished. Final numbers and the margin vs C1's "
                "prediction come in the C4 report once the run ends.")


class JamRooms(Exp):
    group, title, status = "C  Spread spectrum", "C4 · Jamming in rooms (8 jammers)", "pending"
    files = [C4 / "rooms"]
    what = ("The real test: coded frames from all four modems in 100 measured rooms, against eight "
            "jammers (tone, 4 tones, band noise, fast/slow sweep, pulsed noise 10% / 50%, "
            "recorded military noise). The jammer sits next to Alice, so it passes through the same room.")
    how = "JSR −10 to 30 dB in 4 dB steps, background Eb/N0 32 dB per payload bit, tuning rooms only."
    read = ("One panel per jammer: frame error rate vs JSR per modem (the further right a curve "
            "stays low, the harder that modem is to jam). Last panel: JSR each modem survives "
            "(FER ≤ 50%) per jammer. Fills in as the run writes checkpoints.")

    def load(self):
        self.pts = cached(self.files[0])
        self.n = max(1, len(self.pts))

    def setup(self, fig):
        self.ax = panels(fig, 3, 3)

    @staticmethod
    def fer(p):
        return 1 - sum(r["exact"] for r in p["rows"]) / len(p["rows"])

    def draw(self, k):
        for a, kd in zip(self.ax, JKINDS):
            style(a, kd, "JSR (dB)", "FER")
            for m in C3MODS:
                sub = sorted((p["jsr_db"], self.fer(p)) for p in self.pts[:k] if p["jammer"] == kd and p["modem"] == m)
                if sub:
                    a.plot(*zip(*sub), marker="o", ms=2.5, color=MODEM_C[m], label=m)
            a.set_ylim(-0.03, 1.03)
            a.set_xlim(-12, 32)
        a = self.ax[8]
        style(a, "highest JSR with FER ≤ 50%", "", "JSR (dB)")
        x = np.arange(len(JKINDS))
        for mi, m in enumerate(C3MODS):
            v = []
            for kd in JKINDS:
                ok = [p["jsr_db"] for p in self.pts[:k] if p["jammer"] == kd and p["modem"] == m and self.fer(p) <= 0.5]
                v.append(max(ok) if ok else np.nan)
            a.bar(x + (mi - 1.5) * 0.2, np.nan_to_num(np.array(v) + 12, nan=0), 0.19, bottom=-12, color=MODEM_C[m])
        a.set_xticks(x, JKINDS, rotation=45, fontsize=5)
        a.set_ylim(-12, 32)
        if not self.pts:
            waiting(self.ax[0], "starts after the\ntheory check")
        elif k:
            self.ax[0].legend()

    def event(self, k):
        if not self.pts:
            return "not started yet"
        p = self.pts[k - 1]
        ok = sum(r["exact"] for r in p["rows"])
        return f"{p['modem']} vs {p['jammer']} at JSR {p['jsr_db']:g} dB: {ok}/{len(p['rows'])} frames exact"

    def result(self):
        return f"{len(self.pts)} of 352 points finished."


EXPERIMENTS = [A3(), Bank(), PortCheck(), Ablation(), SyncVariants(), ExtraFA(), Miss("V1"), Miss("V7"),
               FECAblation(), FECTest(), Chrome(), Example(), Design(), AWGN(), Rake(), Rooms(False),
               Speed(), Rooms(True), CNNTrain(), Calib(), Detect(), JamAWGN(), JamRooms()]
