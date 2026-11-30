"""Local HTML progress monitor for long jobs (downloads, simulations). Standard library only.

    uv run python tools/progress_server.py --file PATH --size BYTES [--log LOG] [--title TEXT] [--port 8765]

Open http://127.0.0.1:8765 in a browser. The page polls /status every 2 s and shows the file's size against
the expected size (progress, speed, ETA, finish time, a live speed chart) and the last lines of an optional
log file. Read-only: it only stats/reads the given paths, and listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>ADL progress</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0d1117;--panel:#161b22;--line:#30363d;--fg:#d7dce4;--mut:#8b949e;--acc:#6cb6ff;--ok:#3fb950;--warn:#d29922}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 "Segoe UI",system-ui,sans-serif;
padding:28px max(16px,4vw)}h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mut);margin-bottom:22px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin-bottom:16px}
.bar{height:22px;background:#0b0f14;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.fill{height:100%;width:0;background:linear-gradient(90deg,#3e6d8e,var(--acc));transition:width .6s}
.big{font-size:34px;font-weight:600;font-variant-numeric:tabular-nums}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin-top:16px}
.k{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.06em}.v{font-size:20px;font-variant-numeric:tabular-nums}
canvas{width:100%;height:170px;display:block}pre{margin:0;color:#c9d1d9;font:12px/1.5 Consolas,monospace;white-space:pre-wrap;max-height:260px;overflow:auto}
.done{color:var(--ok)}.stall{color:var(--warn)}
</style></head><body>
<h1 id="title">Progress</h1><div class="sub" id="path"></div>
<div class="card"><div style="display:flex;justify-content:space-between;align-items:baseline">
<div class="big" id="pct">0%</div><div id="state" class="k">waiting</div></div>
<div class="bar" style="margin-top:10px"><div class="fill" id="fill"></div></div>
<div class="grid"><div><div class="k">done</div><div class="v" id="done">-</div></div>
<div><div class="k">speed</div><div class="v" id="speed">-</div></div>
<div><div class="k">time left</div><div class="v" id="eta">-</div></div>
<div><div class="k">finishes at</div><div class="v" id="fin">-</div></div>
<div><div class="k">elapsed</div><div class="v" id="el">-</div></div></div></div>
<div class="card"><div class="k" style="margin-bottom:8px">speed over time (MB/s)</div><canvas id="cv"></canvas></div>
<div class="card" id="logcard" hidden><div class="k" style="margin-bottom:8px">log</div><pre id="log"></pre></div>
<script>
const $=id=>document.getElementById(id);let hist=[];
function fmt(s){if(s==null||!isFinite(s))return"-";s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60;
return h?`${h}h ${String(m).padStart(2,"0")}m`:`${m}m ${String(x).padStart(2,"0")}s`}
function draw(){const c=$("cv"),r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=r.width*d;c.height=r.height*d;
const g=c.getContext("2d");g.scale(d,d);g.clearRect(0,0,r.width,r.height);if(hist.length<2)return;
const mx=Math.max(...hist.map(h=>h[1]),0.05)*1.15,t0=hist[0][0],t1=hist[hist.length-1][0]||1;
g.strokeStyle="#30363d";g.lineWidth=1;for(let i=0;i<=4;i++){const y=r.height-i*r.height/4;g.beginPath();g.moveTo(0,y);g.lineTo(r.width,y);g.stroke();
g.fillStyle="#8b949e";g.font="11px Segoe UI";g.fillText((mx*i/4).toFixed(2),4,y-3)}
g.strokeStyle="#6cb6ff";g.lineWidth=2;g.beginPath();hist.forEach((h,i)=>{const x=(h[0]-t0)/Math.max(1,t1-t0)*r.width,y=r.height-h[1]/mx*r.height;
i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke()}
async function tick(){try{const s=await (await fetch("/status",{cache:"no-store"})).json();
$("title").textContent=s.title;$("path").textContent=s.file;document.title=`${s.pct.toFixed(1)}% · ${s.title}`;
$("pct").textContent=s.pct.toFixed(1)+"%";$("fill").style.width=Math.min(100,s.pct)+"%";
$("done").textContent=s.unit=="files"?`${s.bytes} / ${s.total} files`:`${(s.bytes/1048576).toFixed(1)} / ${(s.total/1048576).toFixed(0)} MB`;
$("speed").textContent=s.rate>0?(s.unit=="files"?`${(s.rate*60).toFixed(1)} files/min`:`${(s.rate/1048576).toFixed(2)} MB/s`):"-";$("eta").textContent=fmt(s.eta);
$("fin").textContent=s.eta!=null?new Date(Date.now()+s.eta*1000).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"}):"-";
$("el").textContent=fmt(s.elapsed);const st=$("state");
if(s.pct>=100){st.textContent="complete";st.className="k done"}else if(s.stalled){st.textContent="no progress for "+fmt(s.stalled);st.className="k stall"}
else{st.textContent="running";st.className="k"}hist=s.history;draw();
if(s.log!=null){$("logcard").hidden=false;$("log").textContent=s.log}}catch(e){$("state").textContent="monitor offline"}}
tick();setInterval(tick,2000);addEventListener("resize",draw);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--log")
    ap.add_argument("--title", default="Download")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--count-glob", help="count matching files instead of bytes (FILE is then the base directory)")
    a = ap.parse_args()
    path, log = Path(a.file), Path(a.log) if a.log else None
    t_start = time.time()
    samples = deque(maxlen=900)                     # (t, bytes), sampled on each poll
    state = dict(last_change=time.time(), last_bytes=-1)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/status"):
                now = time.time()
                if a.count_glob:
                    b = sum(1 for _ in path.glob(a.count_glob))                     # files done, out of --size
                else:
                    b = path.stat().st_size if path.exists() else 0
                b += sum(q.stat().st_size for q in path.parent.glob(path.name + '.part*'))  # parallel pieces
                samples.append((now, b))
                if b != state["last_bytes"]:
                    state["last_bytes"], state["last_change"] = b, now
                win = [s for s in samples if now - s[0] <= 30] or list(samples)
                rate = (win[-1][1] - win[0][1]) / (win[-1][0] - win[0][0]) if len(win) > 1 and win[-1][0] > win[0][0] else 0.0
                hist, prev = [], None
                for s in samples:
                    if prev and s[0] > prev[0]:
                        hist.append([s[0] - t_start, (s[1] - prev[1]) / (s[0] - prev[0]) / 1048576])
                    prev = s
                tail = None
                if log and log.exists():
                    tail = "".join(log.read_text(errors="replace").splitlines(keepends=True)[-25:])
                body = dict(title=a.title, file=str(path), bytes=b, total=a.size, unit=('files' if a.count_glob else 'MB'), pct=100.0 * b / a.size if a.size else 0,
                            rate=rate, eta=(a.size - b) / rate if rate > 0 and b < a.size else (0 if b >= a.size else None),
                            elapsed=now - t_start, stalled=(now - state["last_change"]) if now - state["last_change"] > 20 else 0,
                            history=hist[-300:], log=tail)
                self._send(json.dumps(body).encode(), "application/json")
            else:
                self._send(PAGE.encode(), "text/html; charset=utf-8")

    print(f"monitor on http://127.0.0.1:{a.port}  ({path})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
