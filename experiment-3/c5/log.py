"""C5 step 5: the session log (A4 rules H1-H5), filled in by the author, one question at a time.

    uv run python experiment-3/c5/log.py room          # tape-measured room, furniture
    uv run python experiment-3/c5/log.py devices       # laptop, phone model and OS, apps, browser
    uv run python experiment-3/c5/log.py limit         # H1: the author's volume limit at 1 m
    uv run python experiment-3/c5/log.py session NAME  # NAME = sweep_1m | level | d1_A ... d5_B | noise_hour
    uv run python experiment-3/c5/log.py show

Writes data/c5/log.json. Press Enter to keep a value already entered. Times default to now.
Every session asks the safety questions of A4 (own devices only, who is present, no other
people's devices as targets) and refuses to log a session that breaks the volume limit.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

from common import DATA

LOG = DATA / "log.json"


def load():
    return json.loads(LOG.read_text()) if LOG.exists() else dict(room={}, devices={}, limits={}, sessions={})


def save(d):
    DATA.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(d, indent=1, ensure_ascii=False))


def ask(prompt, old=None, kind=str):
    while True:
        s = input(f"{prompt}" + (f" [{old}]" if old not in (None, "") else "") + ": ").strip()
        if not s and old not in (None, ""):
            return old
        if not s and kind is str:
            return ""
        try:
            return kind(s)
        except ValueError:
            print("  please enter a number")


def yes(prompt, old=None):
    while True:
        s = input(f"{prompt} (y/n)" + (f" [{'y' if old else 'n'}]" if old is not None else "") + ": ").strip().lower()
        if not s and old is not None:
            return old
        if s in ("y", "n"):
            return s == "y"


def xyz(prompt, old=None):
    s = ask(prompt + " as x,y,z in metres from the room corner", ",".join(map(str, old)) if old else None)
    return [float(v) for v in s.split(",")] if s else None


def room(d):
    r = d["room"]
    for k, p in (("length_m", "room length (tape)"), ("width_m", "room width (tape)"), ("height_m", "ceiling height")):
        r[k] = ask(f"{p}, m", r.get(k), float)
    for k, p in (("floor", "floor (tiles, wood, carpet ...)"), ("walls", "walls (painted plaster, ...)"),
                 ("furniture", "furniture (bed, table, shelves, curtains ...)"), ("windows_doors", "windows / doors (open or closed)")):
        r[k] = ask(p, r.get(k))


def devices(d):
    v = d["devices"]
    for k, p in (("laptop", "laptop model (playback)"), ("laptop_os", "laptop OS and version"),
                 ("laptop_audio_enhancements_off", "Windows audio enhancements switched off? (yes/no)"),
                 ("player", "player app used for the WAVs"),
                 ("phone", "phone model (H4)"), ("phone_os", "phone OS and version (H4)"),
                 ("recorder_app", "recorder app"), ("recording_format", "recording format (WAV, sample rate, mono/stereo)"),
                 ("noise_suppression", "recorder noise suppression / AGC setting"),
                 ("browser", "browser and version (live decode, if used)"),
                 ("slm_app", "sound-level-meter app (name, version)")):
        v[k] = ask(p, v.get(k))


def limit(d):
    li = d["limits"]
    li["volume_limit_dba_at_1m"] = ask("H1 maximum sound level at 1 m, dB(A), approximate (author's choice)",
                                       li.get("volume_limit_dba_at_1m"), float)
    li["max_session_minutes"] = ask("H2 maximum session length, minutes (author's choice)", li.get("max_session_minutes"), float)


def session(d, name):
    if not d["limits"].get("volume_limit_dba_at_1m"):
        print("set the volume limit first:  log.py limit")
        return
    s = d["sessions"].get(name, {})
    now = datetime.now()
    s["date"] = ask("date", s.get("date") or now.strftime("%Y-%m-%d"))
    s["start"] = ask("start time", s.get("start") or now.strftime("%H:%M"))
    s["end"] = ask("end time", s.get("end") or now.strftime("%H:%M"))
    s["temperature_c"] = ask("room temperature, deg C (approximate)", s.get("temperature_c"), float)
    if name != "noise_hour":
        s["volume_setting"] = ask("laptop volume setting (%)", s.get("volume_setting"), float)
        s["measured_dba_at_1m"] = ask("sound level at 1 m from the SLM app, dB(A) (approximate)",
                                      s.get("measured_dba_at_1m"), float)
        if s["measured_dba_at_1m"] > d["limits"]["volume_limit_dba_at_1m"]:
            print(f"  ABOVE the volume limit {d['limits']['volume_limit_dba_at_1m']} dB(A): lower the volume and "
                  "redo this session. Not logged.")
            return
        s["speaker_xyz"] = xyz("laptop speaker position", s.get("speaker_xyz"))
        s["phone_xyz"] = xyz("phone microphone position", s.get("phone_xyz"))
        s["position_description"] = ask("position (e.g. facing each other, phone on the shelf ...)",
                                        s.get("position_description"))
    s["people_present"] = ask("who was in the room (e.g. 'author only')", s.get("people_present"))
    s["pets_present"] = yes("any pets in the room?", s.get("pets_present"))
    s["own_devices_only"] = yes("were only the author's own devices used?", s.get("own_devices_only"))
    s["no_other_devices_targeted"] = yes("no other people's devices nearby as targets?", s.get("no_other_devices_targeted"))
    s["recording_file"] = ask("phone recording file name", s.get("recording_file") or f"{name}.wav")
    s["notes"] = ask("notes (anything unusual: noise, interruptions)", s.get("notes"))
    if not (s["own_devices_only"] and s["no_other_devices_targeted"]):
        print("  This breaks the C5 rules (own devices only, no other people's devices as targets). Not logged.")
        return
    d["sessions"][name] = s


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    d = load()
    cmd = sys.argv[1]
    if cmd == "show":
        print(json.dumps(d, indent=1, ensure_ascii=False))
        return
    {"room": room, "devices": devices, "limit": limit}.get(cmd, lambda _: None)(d)
    if cmd == "session":
        session(d, sys.argv[2])
    save(d)
    print(f"saved {LOG}")


if __name__ == "__main__":
    main()
