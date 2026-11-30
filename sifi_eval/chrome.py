"""Run the real browser receiver (SiFi si-fi-receiver/mfsk.html) in headless Chrome on a
waveform, and compare its decisions with the Python port on the same waveform.

The page is served read-only from the SiFi repository (http.server only reads files).
The waveform is written as a 16-bit WAV in a temporary directory and played to the page
through Chrome's fake microphone, exactly as experiment-2/run_tests.py did.
"""
from __future__ import annotations

import functools
import http.server
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

from .sifi_ref import SIFI

PAGE_DIR = SIFI / "si-fi-receiver"


def write_wav(path: Path, x: np.ndarray, fs: int = 48000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((np.asarray(x) * 32767).astype("<i2").tobytes())


def run_page(wav_path: Path, seconds: float, port: int = 8790) -> tuple[list, int, list]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    handler = functools.partial(Quiet, directory=str(PAGE_DIR))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as p:
            br = p.chromium.launch(channel="chrome", headless=True, args=[
                "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={wav_path}%noloop"])
            pg = br.new_page()
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/mfsk.html")
            pg.click("#startBtn")
            time.sleep(seconds + 3)
            res = pg.evaluate("window.__sifi.results.map(({t, tones, ...r}) => r)")
            sr = pg.evaluate("window.__sifi.sr")
            br.close()
    finally:
        srv.shutdown()
    return res, sr, errs


def compare(waveform: np.ndarray, fs: int = 48000) -> dict:
    """Decisions of Chrome (page) and of the Python port on the same int16-quantised waveform.

    Frames are matched in order; positions are compared after removing the median offset
    between the page clock and the WAV (the page starts capturing at an unknown time)."""
    from .browser_port import Receiver
    from .harness import quantize_int16
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "probe.wav"
        write_wav(wav, waveform, fs)
        page, sr, errs = run_page(wav, len(waveform) / fs)
    page = sorted(page, key=lambda r: r["pos"])
    port = Receiver().run(quantize_int16(waveform))
    offs = [a["pos"] - b["pos"] for a, b in zip(page, port)]
    off = float(np.median(offs)) if offs else 0.0
    same = (len(page) == len(port) and
            all(a["ok"] == b["ok"] and a["text"] == b["text"] and abs(a["pos"] - off - b["pos"]) < 0.002
                for a, b in zip(page, port)))
    return dict(page_sample_rate=sr, page_errors=errs, page=page, port=port, offset_s=off,
                identical_decisions=same)
