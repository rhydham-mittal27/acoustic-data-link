"""E1 tests: official vectors, tamper, replay, nonce uniqueness, limits. Run: uv run pytest security/tests -q"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adl_secure as S  # noqa: E402
import cavp  # noqa: E402


def pair(tmp_path, reserve=256):
    key = os.urandom(16)                    # stands in for the key file put on both devices out of band
    return S.Sender(key, 0x0AD10001, tmp_path, reserve=reserve), \
        S.Receiver(key, 0x0AD10001, state_dir=tmp_path)


# ---------------------------------------------------------------- official vectors
@pytest.mark.skipif(not cavp.CAVP_DIR.exists(), reason="CAVP vectors not downloaded")
def test_cavp_gcm_vectors_all_pass():
    for name, st in cavp.run_all().items():
        assert st.get("mismatch", 0) == 0, name
        assert st["iv96_run"] == st["iv96_pass"] > 0, name
        assert st["tag32_pass"] > 0 and st["tag64_pass"] > 0, name


def test_sp800_38a_ctr_vector():
    """SP 800-38A F.5.1 CTR-AES128: our keystream call reproduces the published output blocks."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    ctr = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff")
    e = Cipher(algorithms.AES(key), modes.CTR(ctr)).encryptor()
    pt = bytes.fromhex("6bc1bee22e409f96e93d7e117393172a" "ae2d8a571e03ac9c9eb76fac45af8e51")
    assert (e.update(pt) + e.finalize()).hex() == "874d6191b620e3261bef6864990db6ce" "9806f66b7970fdff8617187bb9fffdff"


# ---------------------------------------------------------------- frame round trip
def test_frame_fits_budget_and_round_trips(tmp_path):
    tx, rx = pair(tmp_path)
    f = tx.seal(b"hi")
    assert len(f) * 8 == S.FRAME_BITS == 64 <= 66
    assert rx.open(f) == b"hi"
    assert S.from_bits(S.to_bits(f)) == f


def test_every_single_bit_flip_is_rejected(tmp_path):
    tx, rx = pair(tmp_path)
    f = tx.seal(b"ok")
    for i in range(S.FRAME_BITS):
        b = S.to_bits(f).copy()
        b[i] ^= 1
        assert rx.open(S.from_bits(b)) is None, f"flip of bit {i} accepted"
    assert rx.open(f) == b"ok"              # the genuine frame still opens: failures did not move the window


def test_random_forgeries_rejected(tmp_path):
    tx, rx = pair(tmp_path)
    rng = np.random.default_rng(1)
    for _ in range(2000):
        assert rx.open(rng.integers(0, 256, S.FRAME_BYTES, dtype=np.uint8).tobytes()) is None


def test_replay_rejected_and_reordering_within_window_accepted(tmp_path):
    tx, rx = pair(tmp_path)
    frames = [tx.seal(bytes([i, i])) for i in range(100)]
    assert rx.open(frames[10]) == bytes([10, 10])
    assert rx.open(frames[10]) is None                       # replay
    assert rx.open(frames[5]) == bytes([5, 5])               # older but inside the 64-frame window, new
    assert rx.open(frames[5]) is None                        # replay
    assert rx.open(frames[90]) == bytes([90, 90])
    # 70 behind the right edge, i.e. left of the window: RFC 4303 A2.2 reads it as the NEXT 2^16 subspace,
    # so it is rejected by the integrity check rather than by the replay check
    assert rx.open(frames[20]) is None
    assert rx.open(frames[60]) == bytes([60, 60])            # 30 behind: inside, first time
    assert rx.replays == 2 and rx.auth_failures == 1


def test_replay_window_survives_receiver_restart(tmp_path):
    tx, rx = pair(tmp_path)
    f = tx.seal(b"aa")
    assert rx.open(f) == b"aa"
    rx2 = S.Receiver(rx.key, rx.peer_id, state_dir=tmp_path)  # receiver reboots
    assert rx2.open(f) is None


def test_counter_reconstruction_across_16_bit_wrap(tmp_path):
    tx, rx = pair(tmp_path, reserve=4096)
    tx.counter.next = tx.counter.reserved = 2 ** 16 - 70     # receiver follows from below the wrap
    for i in range(140):
        f = tx.seal(bytes([i % 256, 0]))
        assert rx.open(f) == bytes([i % 256, 0])
    assert rx.T > 2 ** 16


def test_gap_of_many_lost_frames(tmp_path):
    tx, rx = pair(tmp_path, reserve=65536)
    assert rx.open(tx.seal(b"a0")) == b"a0"
    for _ in range(40000):                                   # 40000 frames lost
        tx.counter.take()
    assert rx.open(tx.seal(b"a1")) == b"a1"


def test_wrong_key_or_wrong_sender_rejected(tmp_path):
    tx, rx = pair(tmp_path)
    f = tx.seal(b"zz")
    assert S.Receiver(os.urandom(16), rx.peer_id).open(f) is None
    assert S.Receiver(rx.key, rx.peer_id + 1).open(f) is None


# ---------------------------------------------------------------- nonce uniqueness
def test_nonces_unique_across_crashes(tmp_path):
    """Hand out counters, 'crash' (drop the object) at random moments, restart from disk: no value repeats."""
    rng = np.random.default_rng(7)
    seen, path = set(), tmp_path / "c.json"
    c = S.PersistentCounter(path, reserve=64)
    for _ in range(20000):
        v = c.take()
        assert v not in seen
        seen.add(v)
        if rng.random() < 0.01:
            c = S.PersistentCounter(path, reserve=64)        # power loss: in-memory state is gone
    assert len(seen) == 20000


def test_crash_between_persist_and_use_does_not_repeat(tmp_path, monkeypatch):
    path = tmp_path / "c.json"
    c = S.PersistentCounter(path, reserve=8)
    used = [c.take() for _ in range(8)]                      # 1..8, block [1, 9) persisted
    c2 = S.PersistentCounter(path, reserve=8)                # crash right after the 8th value
    assert c2.take() == 9 and 9 not in used


def test_counter_exhaustion_and_decryption_limit(tmp_path):
    c = S.PersistentCounter(tmp_path / "x.json", reserve=4, start=1, limit=3)
    assert [c.take() for _ in range(3)] == [1, 2, 3]
    with pytest.raises(S.CounterExhausted):
        c.take()
    rx = S.Receiver(os.urandom(16), 1)
    rx.decryptions = S.MAX_DECRYPTIONS
    with pytest.raises(S.KeyExpired):
        rx.open(bytes([0, 1]) + bytes(6))


def test_iv_layout():
    iv = S.make_iv(0x0AD10001, 5)
    assert len(iv) == 12 and iv[:4] == bytes.fromhex("0ad10001") and int.from_bytes(iv[4:], "big") == 5


# ---------------------------------------------------------------- keyed spreading alternative
def test_keyed_chips_depend_on_key_and_index():
    k1, k2 = os.urandom(16), os.urandom(16)
    a, b, c = S.keyed_chips_aes(k1, 0, 4096), S.keyed_chips_aes(k1, 1, 4096), S.keyed_chips_aes(k2, 0, 4096)
    assert set(np.unique(a)) == {-1.0, 1.0}
    assert np.array_equal(a, S.keyed_chips_aes(k1, 0, 4096))
    for x, y in ((a, b), (a, c)):
        assert abs(np.dot(x, y)) / 4096 < 0.1
