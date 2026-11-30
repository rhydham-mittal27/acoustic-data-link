"""Acceptance tests for the sifi_eval harness (prompt B4)."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from sifi_eval import harness, modems, snr

FS = 48000


# ---------------------------------------------------------------- SNR is defined once
def test_snr_definition_has_formula_and_bandwidth():
    doc = inspect.getdoc(snr.snr_occupied_db)
    assert "Formula" in doc and "Bandwidth" in doc and "sigma^2 * 2 (f_hi - f_lo) / fs" in doc


def test_snr_roundtrip_and_empirical_noise_power():
    band = (900.0, 6900.0)
    t = np.arange(FS) / FS
    s = 0.05 * np.sin(2 * np.pi * 3000 * t)
    sigma = snr.noise_sigma_for(7.0, s, FS, band)
    assert snr.snr_occupied_db(s, sigma, FS, band) == pytest.approx(7.0, abs=1e-9)
    n = sigma * np.random.default_rng(3).standard_normal(20 * FS)
    measured = snr.band_power(n, FS, band)
    assert measured == pytest.approx(sigma ** 2 * 2 * (band[1] - band[0]) / FS, rel=0.02)
    assert snr.band_power(s, FS, band) == pytest.approx(0.05 ** 2 / 2, rel=1e-3)


# ---------------------------------------------------------------- A3 baseline through the harness
@pytest.mark.parametrize("spec,expected", [("legacy:noise", 32), ("legacy:heavy_noise", 32),
                                           ("legacy:room", 0)])
def test_reproduces_a3_baseline(spec, expected):
    r = harness.evaluate_session(modems.Exp2Browser(), spec, seed=0)
    assert r["frames"] == 32
    assert r["exact"] == expected
    assert r["false_accepts"] == 0
    assert r["spurious_frames"] == 0


# ---------------------------------------------------------------- determinism
@pytest.mark.parametrize("make_modem,specs,grid", [
    (lambda: modems.MFSK(), ["bank:sim_S_a70_d1.0", "bank:mit_h001"], [0.0, 10.0]),
    (lambda: modems.Exp2Browser(), ["awgn"], [5.0]),
    (lambda: modems.Exp2Browser(), ["legacy:room"], [None]),
])
def test_same_seed_identical_json(make_modem, specs, grid):
    a = harness.write_json(harness.evaluate(make_modem(), specs, grid, n_frames=3, seed=11), _tmp("a"))
    b = harness.write_json(harness.evaluate(make_modem(), specs, grid, n_frames=3, seed=11), _tmp("b"))
    assert a == b


def test_different_seed_changes_draws():
    r1 = harness.evaluate(modems.MFSK(), ["awgn"], [-12.0], n_frames=4, seed=1)
    r2 = harness.evaluate(modems.MFSK(), ["awgn"], [-12.0], n_frames=4, seed=2)
    assert r1["points"][0]["snr_check_max_abs_error_db"] < 1e-6
    assert harness.write_json(r1, _tmp("c")) != harness.write_json(r2, _tmp("d"))


def test_json_contains_required_fields():
    r = harness.evaluate(modems.MFSK(), ["awgn"], [20.0], n_frames=2, seed=0)
    p = r["points"][0]
    for k in ("ber_decoded", "ber_with_erasures", "fer", "fer_ci95", "goodput_bps", "goodput_ci95_bps",
              "ebn0_db", "ber_with_erasures_ci95"):
        assert k in p
    assert "commit" in r["provenance"]["git"] and r["provenance"]["versions"]["numpy"]
    assert p["exact"] == 2


def _tmp(name):
    import tempfile
    from pathlib import Path
    return Path(tempfile.gettempdir()) / f"sifi_eval_test_{name}.json"


# ---------------------------------------------------------------- browser vs port (slow, needs Chrome)
@pytest.mark.chrome
def test_chrome_and_port_agree_on_same_waveform():
    pytest.importorskip("playwright")
    from sifi_eval import chrome, sifi_ref as ref
    clean, _ = ref.build_recording([(30, 15), (12, 4)], ref.MESSAGES[:2])
    y = ref.channel(clean, False, 0.05, seed=4)
    r = chrome.compare(y)
    assert not r["page_errors"]
    assert len(r["port"]) == 4
    assert r["identical_decisions"], r
