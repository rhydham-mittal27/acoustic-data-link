"""Unit tests for the Experiment 3 modems (prompt C2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modems import W1, W2, W3  # noqa: E402
from modems import common as cm  # noqa: E402

from sifi_eval import snr as S  # noqa: E402

FS = 48000


def _frame(m, b):
    return np.concatenate([np.zeros(14400), m.encode(b), np.zeros(24000)])


# ------------------------------------------------------------------ zero BER without noise
@pytest.mark.parametrize("make", [W1, W2, W3], ids=["W1", "W2", "W3"])
@pytest.mark.parametrize("coded", [False, True])
def test_zero_ber_without_noise(make, coded):
    m = make(coded=coded, n_bits=66 if coded else 300)
    for seed in range(3):
        b = np.random.default_rng(seed).integers(0, 2, m.n_bits).astype(np.uint8)
        d = m.decode(_frame(m, b))
        assert d is not None and np.array_equal(d, b)


@pytest.mark.parametrize("make", [W1, W3], ids=["W1", "W3"])
@pytest.mark.parametrize("ppm", [-80, 40, 80])
def test_clock_offset_corrected(make, ppm):
    m = make(coded=True)
    b = np.random.default_rng(1).integers(0, 2, m.n_bits).astype(np.uint8)
    tx = m.encode(b)
    e = ppm * 1e-6
    t = np.arange(int(len(tx) * (1 + e))) / (1 + e)
    d = m.decode(np.concatenate([np.zeros(14400), np.interp(t, np.arange(len(tx)), tx), np.zeros(24000)]))
    assert d is not None and np.array_equal(d, b)


# ------------------------------------------------------------------ codes
@pytest.mark.parametrize("deg", [6, 7, 9])
def test_mseq_autocorrelation_is_two_valued(deg):
    c = cm.mseq(deg)
    n = 2 ** deg - 1
    r = cm.periodic_xcorr(c, c)
    assert len(c) == n and r[0] == pytest.approx(n)
    np.testing.assert_allclose(r[1:], -1.0, atol=1e-9)


def test_gold_cross_correlation_is_three_valued():
    """Degree 7 (odd): t = 2^((n+1)/2) + 1 = 17, values {-1, -t, t-2} = {-1, -17, 15}."""
    g = gold_codes = cm.gold_family(7)
    assert gold_codes.shape == (129, 127)
    vals = set()
    for i in range(0, 129, 8):
        for j in range(i + 1, 129, 7):
            vals |= set(np.round(cm.periodic_xcorr(g[i], g[j])).astype(int).tolist())
    assert vals <= {-1, -17, 15}


def test_keyed_chips_are_uncorrelated():
    """Different bits' keyed sequences: cross-correlation ~ N(0, N); same key -> same chips."""
    n = 63
    a = np.stack([cm.keyed_chips(7, k, n) for k in range(2000)])
    x = np.sum(a[:-1] * a[1:], axis=1)
    assert abs(np.mean(x)) < 4 * np.sqrt(n / len(x))
    assert np.var(x) == pytest.approx(n, rel=0.15)
    np.testing.assert_array_equal(cm.keyed_chips(7, 5, n), cm.keyed_chips(7, 5, n))
    assert not np.array_equal(cm.keyed_chips(7, 5, n), cm.keyed_chips(8, 5, n))


# ------------------------------------------------------------------ processing gain in AWGN
def test_processing_gain_within_1db():
    """Chip-level SNR in vs bit decision SNR out, W3 with a single correlator (L = 1).

    In-band SNR -> chip SNR: with RRC beta = 1 the occupied band is B = 2 R_c, so
    2 E_c/N0 = 2 SNR_occ B / R_c. Output: mean^2 / var of the coherent decision statistic."""
    m = W3(coded=False, n_bits=3000, rake_l=1)
    b = np.random.default_rng(3).integers(0, 2, m.n_bits).astype(np.uint8)
    tx = m.encode(b)
    x = np.concatenate([np.zeros(14400), tx, np.zeros(24000)])
    snr_occ = -12.0
    sig = tx
    sigma = S.noise_sigma_for(snr_occ, sig, FS, m.band_hz)
    y = x + sigma * np.random.default_rng(4).standard_normal(len(x))
    soft = m.soft_values(y)
    s = 1 - 2.0 * b
    v = soft * s
    out_db = 10 * np.log10(np.mean(v) ** 2 / np.var(v))
    B = m.band_hz[1] - m.band_hz[0]
    chip_db = 10 * np.log10(2 * 10 ** (snr_occ / 10) * B / m.rc)
    gain = out_db - chip_db
    assert gain == pytest.approx(10 * np.log10(m.N), abs=1.0)


# ------------------------------------------------------------------ FEC
def test_fec_corrects_errors_and_crc_rejects_garbage():
    f = cm.FEC(66)
    b = np.random.default_rng(5).integers(0, 2, 66).astype(np.uint8)
    c = f.encode(b)
    soft = 1 - 2.0 * c
    soft[[3, 40, 90, 150]] *= -1                     # four flipped coded bits
    np.testing.assert_array_equal(f.decode(soft), b)
    assert f.decode(np.random.default_rng(6).standard_normal(f.n_coded)) is None
