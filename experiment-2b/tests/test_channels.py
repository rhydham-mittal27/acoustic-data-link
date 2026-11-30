"""Unit tests for the channel bank (prompt B1 required checks)."""
from __future__ import annotations

import ast

import numpy as np
import pytest

from channels import bank, device, legacy, metrics, noise, rooms

FS = 48000


def _sim_irs():
    r = rooms.simulate("S", "a40")
    return {d: bank.normalise(h) for d, h in r["irs"].items()}


@pytest.fixture(scope="module")
def sim_irs():
    return _sim_irs()


def test_impulse_in_returns_ir(sim_irs):
    for h in sim_irs.values():
        x = np.zeros(10)
        x[0] = 1.0
        y = bank.convolve(x, h)
        np.testing.assert_allclose(y[:len(h)], h, atol=1e-12)
        np.testing.assert_allclose(y[len(h):], 0.0, atol=1e-12)


def test_energy_conserved_white_input(sim_irs):
    """Unit-energy IR: output power of a long white input equals input power within 3%."""
    x = noise.white(20 * FS, seed=7)
    for h in sim_irs.values():
        assert np.sum(h ** 2) == pytest.approx(1.0, rel=1e-12)
        y = bank.convolve(x, h)[len(h):len(x)]        # steady-state part only
        ratio = np.mean(y ** 2) / np.mean(x ** 2)
        assert ratio == pytest.approx(1.0, rel=0.03)


def test_sim_deterministic():
    """Same seed -> identical IRs (randomised ISM must be seeded through pra.random)."""
    a = rooms.simulate("S", "a70")["irs"]
    b = rooms.simulate("S", "a70")["irs"]
    for d in a:
        np.testing.assert_array_equal(a[d], b[d])


def test_legacy_is_verbatim_copy():
    """legacy.channel must be character-identical to channel() in the read-only SiFi file."""
    if not legacy.SIFI_RUN_TESTS.exists():
        pytest.skip("SiFi repository not present")
    src = legacy.SIFI_RUN_TESTS.read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "channel")
    original = ast.get_source_segment(src, fn)
    import inspect
    assert inspect.getsource(legacy.channel).strip() == original.strip()


def test_legacy_deterministic():
    x = np.sin(2 * np.pi * 1000 * np.arange(FS) / FS) * 0.05
    a = legacy.channel(x, True, 0.02, seed=0)
    b = bank.apply(x, "legacy", seed=0)
    np.testing.assert_array_equal(a, b)


def test_snr_scaling():
    s = np.sin(2 * np.pi * 3000 * np.arange(FS) / FS)
    n = noise.scale_to_snr(s, noise.white(FS, 3), 10.0)
    assert 10 * np.log10(np.mean(s ** 2) / np.mean(n ** 2)) == pytest.approx(10.0, abs=1e-9)


def test_device_fir_flat_is_identity():
    fir = device.fir_from_response([0, 24000], [0.0, 0.0])
    x = noise.white(4096, 5)
    y = device.apply(x, fir)
    np.testing.assert_allclose(y[600:-600], x[600:-600], atol=1e-2)


def test_metrics_on_known_ir():
    """Exponential-decay IR with known T60 and a strong direct tap."""
    t60 = 0.5
    n = int(1.0 * FS)
    h = np.random.default_rng(0).standard_normal(n) * np.exp(-6.9 * np.arange(n) / (t60 * FS))
    h[0] = 50.0
    assert metrics.t60_s(h, FS) == pytest.approx(t60, rel=0.1)
    assert metrics.drr_db(h, FS) > 0
