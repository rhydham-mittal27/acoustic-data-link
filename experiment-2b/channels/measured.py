"""Measured impulse responses: MIT IR Survey and BUT ReverbDB.

MIT IR Survey (Traer and McDermott, PNAS 2016), official zip from
https://mcdermottlab.mit.edu/Reverb/IR_Survey.html. The page states no licence,
so files are used locally only and never redistributed. Files are 32 kHz mono;
they are resampled to 48 kHz with scipy.signal.resample_poly(3, 2). A 32 kHz
recording contains nothing above 16 kHz, so these IRs are NOT valid for bands
above 16 kHz (e.g. near-ultrasound). All were recorded at 1.5 m.

Split unit ("room") for MIT: the location label in the file name, i.e. the
name without the hNNN_ prefix and the _Ntxts suffix (e.g. MITCampus_StudentLounge).
Files with the same label are grouped, which may merge different spaces with the
same name but can never leak one space into both sets.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FS = 48000
EXP = Path(__file__).resolve().parents[1]
MIT_DIR = EXP / "data" / "raw" / "mit" / "Audio"
MIT_FS = 32000
MIT_DISTANCE_M = 1.5

# First label token marking spaces that are not rooms (outdoors or vehicles).
MIT_NOT_ROOM = {
    "Outside", "Outdoor", "OutsideStreetsOfBoston", "StreetsOfCambridge", "StreetsOfBoston",
    "StreetsOfcambridge", "Campground", "ParkingLot", "Car", "Train",
    "2ndFloorBalconyOfWoodenHouse", "BackPorchOfSuburbanHome", "PorchOfSuburbanHouse",
    "SuburbanBackyard",
}

# e.g. h001_Bedroom_65txts; irregular names exist (..._stxts, no suffix at all)
_NAME = re.compile(r"^h(\d{3})_(.+?)(?:_([^_]*)txts)?$")


def mit_entries(mit_dir: Path = MIT_DIR) -> list[dict]:
    out = []
    for p in sorted(mit_dir.glob("h*.wav")):
        m = _NAME.match(p.stem)
        if not m:
            raise ValueError(f"unexpected MIT file name: {p.name}")
        label = m.group(2)
        out.append(dict(id=f"mit_h{m.group(1)}", path=p, label=label,
                        room=f"mit_{label}", is_room=label.split("_")[0] not in MIT_NOT_ROOM,
                        distance_m=MIT_DISTANCE_M))
    return out


def load_mit(path: Path) -> np.ndarray:
    h, fs = sf.read(str(path), always_2d=True)
    if fs != MIT_FS:
        raise ValueError(f"{path.name}: expected {MIT_FS} Hz, got {fs}")
    return resample_poly(h[:, 0], 3, 2)


# --- BUT ReverbDB (CC-BY 4.0) -------------------------------------------------
# https://speech.fit.vut.cz/software/but-speech-fit-reverb-database ; cite
# Szoke et al., IEEE JSTSP 2019, DOI 10.1109/JSTSP.2019.2917582.
# The released RIR files are 16 kHz (file names "..._FS16kHz", WAV header 16000 Hz),
# although mic_meta.txt lists a 48 kHz recording rate. They therefore contain
# nothing above 8 kHz. Resampled to 48 kHz with resample_poly(3, 1).
# Split unit ("room"): the environment name, e.g. VUT_FIT_L207.
BUT_DIR = EXP / "data" / "raw" / "but" / "extracted"
BUT_FS = 16000


def read_meta(path: Path) -> dict:
    meta = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("$") and "\t" in line:
            k, v = line[1:].split("\t", 1)
            meta[k.strip()] = v.strip()
    return meta


def _f(meta: dict, key: str) -> float:
    return float(meta[key])


def but_entries(but_dir: Path = BUT_DIR) -> list[dict]:
    """One entry per RIR file, with speaker-microphone distance from metadata coordinates."""
    out = []
    # Rooms are VUT_FIT_* and Hotel_SkalskyDvur_*. Some positions were measured
    # repeatedly (.v00 ... .v08); only the first take (.v00) is used, so each
    # microphone/speaker position contributes exactly one IR.
    for wav in sorted(but_dir.glob("*/MicID*/SpkID*/*/RIR/*.v00.wav")):
        meta_p = wav.parent.parent / "mic_meta.txt"
        meta = read_meta(meta_p)
        mid = meta["EnvMicID"]
        mic = np.array([_f(meta, f"EnvMic{mid}{c}") for c in ("Depth", "Width", "Height")])
        spk = np.array([_f(meta, f"EnvSpk1{c}") for c in ("Depth", "Width", "Height")])
        rel = wav.relative_to(but_dir).parts          # room, MicIDxx, SpkID.., NN, RIR, file
        room = rel[0]
        short = room.replace("VUT_FIT_", "").replace("Hotel_SkalskyDvur_", "Hotel_")
        cid = "but_" + "_".join([short, rel[1], rel[2], rel[3]])
        out.append(dict(id=cid, path=wav, room=f"but_{room}", label=room,
                        env_type=meta.get("EnvType", ""), is_room=True,
                        distance_m=float(np.linalg.norm(mic - spk)),
                        meta_rt20_s=float(meta.get(f"EnvMic{mid}RelRT20", "nan"))))
    return out


def load_but(path: Path) -> np.ndarray:
    h, fs = sf.read(str(path), always_2d=True)
    if fs != BUT_FS:
        raise ValueError(f"{path.name}: expected {BUT_FS} Hz, got {fs}")
    return resample_poly(h[:, 0], 3, 1)
