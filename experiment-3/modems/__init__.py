"""Experiment 3 modems (prompt C2): W1 m-sequence DSSS, W2 chirp BOK, W3 keyed noise-like DSSS.

All follow the sifi_eval modem interface: name, fs, band_hz, n_bits, encode(bits), decode(waveform).
"""
from .bok import BOK
from .dsss import DSSS


def W1(**kw):
    return DSSS(keyed=False, **kw)


def W2(**kw):
    return BOK(**kw)


def W3(**kw):
    return DSSS(keyed=True, **kw)
