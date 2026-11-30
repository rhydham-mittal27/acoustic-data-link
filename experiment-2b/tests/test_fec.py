"""Round-trip and error-correction tests for the B3 modem."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from fec import modem as m

MSGS = ["HELLO WORLD", "The quick brown fox jumps over the lazy dog.", "AAAA bbbb LLLL ~~~~"]
CONFIGS = [m.Config(mode="char"), m.Config(mode="char", hdr_rs=True)] + [
    m.Config(rs=rs, conv=cc, interleave=il, banks=b, hdr_rs=hr)
    for rs, cc, il, b, hr in itertools.product([False, True], [False, True], [False, True], [1, 3, 6],
                                               [False, True])]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.name)
def test_clean_roundtrip(cfg):
    for msg in MSGS:
        x = np.concatenate([np.zeros(1000), m.build_frame(msg, cfg), np.zeros(1000)])
        ok, text, reason, _ = m.decode_frame(x, 1000, cfg)
        assert ok and text == msg, (cfg.name, reason)


def test_banks1_equals_step_coding():
    cfg = m.Config(banks=1)
    tones = m.tone_sequence("HELLO WORLD", cfg)
    for j, v in enumerate(m.payload_symbols("HELLO WORLD", cfg)):
        assert tones[4 + j] == (tones[3 + j] + 1 + v) % 96


@pytest.mark.parametrize("banks", [3, 6])
def test_bank_cycling_never_reuses_recent_tone(banks):
    tones = m.tone_sequence(MSGS[1], m.Config(banks=banks, hdr_rs=True))
    for i in range(len(tones)):
        assert tones[i] not in tones[max(0, i - banks + 1):i]


def _with_wrong_tones(msg, cfg, positions):
    """Frame with the given tone symbols (absolute index) replaced by a far-away tone."""
    x = m.build_frame(msg, cfg)
    tones = m.tone_sequence(msg, cfg)
    st, du = m.symbol_times(len(tones) - cfg.n_header, cfg)
    for k in positions:
        a, n = int(round(st[k] * m.SR)), int(round(du[k] * m.SR))
        t = np.arange(n) / m.SR
        x[a:a + n] = m.AMP * np.sin(2 * np.pi * (m.FMIN + ((tones[k] + 48) % 96) * m.DF) * t)
    return np.concatenate([np.zeros(1000), x, np.zeros(1000)]), tones, st, du


def _decoded_payload_symbols(x, cfg, tones, st, du):
    prev, got = tones[cfg.n_header - 1], []
    for k in range(cfg.n_header, len(tones)):
        ign = m.ignore_s(du[k])
        a = 1000 + int(round((st[k] + ign) * m.SR))
        w = x[a: a + int(round((du[k] - ign) * m.SR))]
        c = m.candidates(k, prev, cfg)
        j = int(np.argmax(m.tone_powers(w)[c]))
        prev = int(c[j])
        got.append(j)
    return got


@pytest.mark.parametrize("banks,expected", [(1, [5, 6]), (3, [5])])
def test_error_propagation(banks, expected):
    """Step coding (banks=1): one wrong tone -> two wrong symbols. Bank cycling: one."""
    cfg = m.Config(banks=banks)
    x, tones, st, du = _with_wrong_tones("HELLO WORLD", cfg, [cfg.n_header + 5])
    got = _decoded_payload_symbols(x, cfg, tones, st, du)
    sent = m.payload_symbols("HELLO WORLD", cfg)
    assert [j for j, (a, b) in enumerate(zip(sent, got)) if a != b] == expected


def test_rs_corrects_wrong_tones():
    cfg = m.Config(rs=True, banks=1)
    x, *_ = _with_wrong_tones("HELLO WORLD", cfg, [4 + 11])
    ok, text, *_ = m.decode_frame(x, 1000, cfg)
    assert ok and text == "HELLO WORLD"


def test_header_rs_corrects_one_wrong_header_tone():
    cfg = m.Config(hdr_rs=True, banks=3)
    x, *_ = _with_wrong_tones("HELLO WORLD", cfg, [2])
    ok, text, reason, _ = m.decode_frame(x, 1000, cfg)
    assert ok and text == "HELLO WORLD", reason


def test_uncoded_fails_on_one_wrong_tone():
    cfg = m.Config()
    x, *_ = _with_wrong_tones("HELLO WORLD", cfg, [4 + 3])
    assert not m.decode_frame(x, 1000, cfg)[0]
