"""ADL frame security (prompt E1): AES-GCM with a short tag, a counter nonce and a replay window.

No cryptography is implemented here. AES-GCM, including tag verification, is the `cryptography` package
(pinned 50.0.2). This module only (a) builds the 96-bit IV with the deterministic construction of
NIST SP 800-38D Sec. 8.2.1, (b) persists the counter as SP 800-38D Sec. 9.1 asks, (c) keeps the
anti-replay window of RFC 4303 Sec. 3.4.3 / Appendix A, and (d) enforces the short-tag limits of
SP 800-38D Appendix C, Table 1.

Frame (64 bits; fits the 66-bit ADL payload of B3/C2, which stays protected by its CRC-16 + FEC):

    | seq_lo (16 bits, clear, = AAD) | ciphertext (16 bits) | tag (32 bits) |

* IV (96 bits) = fixed field (32 bits: sender device id) || invocation field (64 bits: frame counter).
  This is the 32/64 split SP 800-38D Sec. 8.2.1 suggests. Only the low 16 bits of the counter are sent;
  the receiver infers the high bits from its window (RFC 4303 Appendix A2.2, with 16 instead of 32 bits).
* Tag: the leftmost 32 bits of the GCM tag, i.e. MSB_t with t = 32 (SP 800-38D Sec. 5.2.1.2 and
  Algorithm 4). The library computes the full tag and checks truncated tags (min_tag_length=4).
* Combined length of ciphertext + AAD = 4 bytes <= 2^5 bytes, so SP 800-38D Appendix C Table 1 allows at
  most 2^22 invocations of authenticated decryption per key; the receiver enforces it.
* The key is pre-shared out of band (a file on each device); nothing about keys is ever sent acoustically.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

SEQ_LO_BITS = 16
TAG_BYTES = 4                       # t = 32
PT_BYTES = 2
FRAME_BYTES = SEQ_LO_BITS // 8 + PT_BYTES + TAG_BYTES
FRAME_BITS = 8 * FRAME_BYTES        # 64
MAX_DECRYPTIONS = 2 ** 22           # SP 800-38D App. C Table 1, row 2^5 bytes (32-bit tags)
COUNTER_MAX = 2 ** 64 - 1           # invocation field is 64 bits
WINDOW = 64                         # RFC 4303 Sec. 3.4.3: 64 "SHOULD be employed as the default"


# ------------------------------------------------------------------ AES-GCM (library calls only)
def gcm_encrypt(key: bytes, iv: bytes, pt: bytes, aad: bytes, tag_bytes: int) -> tuple[bytes, bytes]:
    """AES-GCM authenticated encryption; tag = leftmost tag_bytes of the GCM tag (SP 800-38D MSB_t)."""
    enc = Cipher(algorithms.AES(key), modes.GCM(iv)).encryptor()
    enc.authenticate_additional_data(aad)
    ct = enc.update(pt) + enc.finalize()
    return ct, enc.tag[:tag_bytes]


def gcm_decrypt(key: bytes, iv: bytes, ct: bytes, aad: bytes, tag: bytes) -> bytes | None:
    """AES-GCM authenticated decryption; None (and no plaintext) if the tag does not verify."""
    dec = Cipher(algorithms.AES(key), modes.GCM(iv, tag, min_tag_length=len(tag))).decryptor()
    dec.authenticate_additional_data(aad)
    pt = dec.update(ct)
    try:
        dec.finalize()
    except InvalidTag:
        return None                 # the plaintext computed above is discarded unread
    return pt


def make_iv(fixed: int, counter: int) -> bytes:
    """SP 800-38D Sec. 8.2.1 deterministic construction: 32-bit fixed field || 64-bit invocation field."""
    if not (0 <= fixed < 2 ** 32 and 0 <= counter <= COUNTER_MAX):
        raise ValueError("fixed field or counter out of range")
    return fixed.to_bytes(4, "big") + counter.to_bytes(8, "big")


# ------------------------------------------------------------------ persistent counters
class PersistentCounter:
    """A counter whose stored value is always ahead of every value already handed out.

    SP 800-38D Sec. 9.1: "A loss of power to the module shall not cause the repetition of IVs" and
    "ensure that the invocation field value that is periodically stored in the non-volatile memory is
    always one or more values ahead of the operational value". Values are reserved in blocks of
    `reserve`: before the first value of a block is handed out, the end of the block is written to disk
    (temporary file, flush, fsync, os.replace). After a crash the counter resumes at the stored end, so a
    value is never handed out twice; at most `reserve - 1` values are skipped per crash.
    """

    def __init__(self, path: Path, reserve: int = 256, start: int = 1, limit: int = COUNTER_MAX):
        self.path, self.reserve, self.limit = Path(path), int(reserve), int(limit)
        if self.path.exists():
            self.next = int(json.loads(self.path.read_text())["reserved_up_to"])
        else:
            self.next = int(start)
        self.reserved = self.next           # nothing reserved in this process yet

    def _persist(self, value: int) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="ascii") as f:
            f.write(json.dumps({"reserved_up_to": value}))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def take(self) -> int:
        if self.next > self.limit:
            raise CounterExhausted("counter exhausted: a fresh key is needed")
        if self.next >= self.reserved:
            self.reserved = min(self.next + self.reserve, self.limit + 1)
            self._persist(self.reserved)    # written BEFORE the value is used
        v = self.next
        self.next += 1
        return v


class CounterExhausted(RuntimeError):
    pass


class KeyExpired(RuntimeError):
    pass


# ------------------------------------------------------------------ sender
class Sender:
    def __init__(self, key: bytes, device_id: int, state_dir: Path, reserve: int = 256):
        if len(key) not in (16, 24, 32):
            raise ValueError("AES key must be 128, 192 or 256 bits (SP 800-38D Sec. 5.1: at least 128)")
        self.key, self.fixed = key, int(device_id)
        # the sender never needs more frames than the receiver may decrypt (2^22): cap the counter there
        self.counter = PersistentCounter(Path(state_dir) / f"tx_counter_{device_id:08x}.json",
                                         reserve=reserve, start=1, limit=MAX_DECRYPTIONS)

    def seal(self, pt: bytes) -> bytes:
        if len(pt) != PT_BYTES:
            raise ValueError(f"plaintext must be {PT_BYTES} bytes")
        seq = self.counter.take()
        aad = (seq % 2 ** SEQ_LO_BITS).to_bytes(2, "big")
        ct, tag = gcm_encrypt(self.key, make_iv(self.fixed, seq), pt, aad, TAG_BYTES)
        return aad + ct + tag


# ------------------------------------------------------------------ receiver
@dataclass
class Receiver:
    """Anti-replay as RFC 4303 Sec. 3.4.3 / Appendix A2 (pseudo-code A2.3), with a 16-bit transmitted part.

    T is the highest authenticated full sequence number; bit i of `bitmap` means T - i was received.
    The window moves only after the tag verifies ("The receive window is updated only if the
    integrity verification succeeds"). Failed checks are dropped silently and counted
    (SP 800-38D App. C item 1)."""
    key: bytes
    peer_id: int
    window: int = WINDOW
    T: int = 0
    bitmap: int = 0
    decryptions: int = 0
    auth_failures: int = 0
    replays: int = 0
    log: list = field(default_factory=list)
    state_dir: Path | None = None       # if set: window and decryption count survive a restart

    def __post_init__(self):
        self.budget = None
        if self.state_dir is not None:
            d = Path(self.state_dir)
            self._state = d / f"rx_window_{self.peer_id:08x}.json"
            if self._state.exists():
                st = json.loads(self._state.read_text())
                self.T, self.bitmap = int(st["T"]), int(st["bitmap"])
            # decryption count, persisted ahead of use like the IV counter (conservative after a crash)
            self.budget = PersistentCounter(d / f"rx_decryptions_{self.peer_id:08x}.json", reserve=256,
                                            start=0, limit=MAX_DECRYPTIONS - 1)

    def _save(self) -> None:
        if self.state_dir is None:
            return
        tmp = self._state.with_suffix(".tmp")
        with open(tmp, "w", encoding="ascii") as f:
            f.write(json.dumps({"T": self.T, "bitmap": self.bitmap}))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._state)

    def _infer_seq(self, seq_lo: int) -> int:
        m = 2 ** SEQ_LO_BITS
        tl, th = self.T % m, self.T // m
        w = self.window
        if tl >= w - 1:                                    # Case A
            seqh = th if seq_lo >= tl - w + 1 else th + 1
        else:                                              # Case B (window straddles a wrap)
            seqh = th - 1 if seq_lo >= (tl - w + 1) % m else th
        return seqh * m + seq_lo

    def _seen(self, seq: int) -> bool:
        if seq > self.T:
            return False
        d = self.T - seq
        return d >= self.window or bool((self.bitmap >> d) & 1)   # too old counts as seen

    def open(self, frame: bytes) -> bytes | None:
        if len(frame) != FRAME_BYTES:
            return None
        aad, ct, tag = frame[:2], frame[2:2 + PT_BYTES], frame[2 + PT_BYTES:]
        seq = self._infer_seq(int.from_bytes(aad, "big"))
        if seq <= 0 or self._seen(seq):                    # replay check first (RFC 4303 Sec. 3.4.3)
            self.replays += 1
            self.log.append(("replay_or_old", seq))
            return None
        if self.budget is not None:
            try:
                self.budget.take()
            except CounterExhausted:
                raise KeyExpired("2^22 decryptions reached (SP 800-38D App. C Table 1): change the key")
        elif self.decryptions >= MAX_DECRYPTIONS:
            raise KeyExpired("2^22 decryptions reached (SP 800-38D App. C Table 1): change the key")
        self.decryptions += 1
        pt = gcm_decrypt(self.key, make_iv(self.peer_id, seq), ct, aad, tag)
        if pt is None:
            self.auth_failures += 1
            self.log.append(("auth_fail", seq))
            return None
        if seq > self.T:                                   # slide the window
            shift = seq - self.T
            self.bitmap = ((self.bitmap << shift) | 1) & ((1 << self.window) - 1)
            self.T = seq
        else:
            self.bitmap |= 1 << (self.T - seq)
        self._save()                                       # before the plaintext is released
        return pt


# ------------------------------------------------------------------ helpers
def to_bits(frame: bytes):
    import numpy as np
    return np.unpackbits(np.frombuffer(frame, dtype=np.uint8))


def from_bits(bits) -> bytes:
    import numpy as np
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


def load_key(path: Path) -> bytes:
    """The pre-shared key: a file put on both devices out of band (never sent over sound)."""
    k = Path(path).read_bytes()
    if len(k) not in (16, 24, 32):
        raise ValueError("key file must hold 16, 24 or 32 raw bytes")
    return k


def keyed_chips_aes(spread_key: bytes, index: int, n: int):
    """The keyed-spreading alternative: +/-1 chips from AES-CTR (SP 800-38A Sec. 6.5) keystream.

    Counter block = 64-bit frame index || 64-bit block number, so blocks are distinct across all frames
    (SP 800-38A: "across all of the messages that are encrypted under the given key, all of the counters
    must be distinct"). The spreading key must be a different key from the GCM key (SP 800-38D Sec. 5.1:
    the GCM key "shall be used exclusively for GCM")."""
    import numpy as np
    nbytes = (n + 7) // 8
    enc = Cipher(algorithms.AES(spread_key), modes.CTR(int(index).to_bytes(8, "big") + bytes(8))).encryptor()
    ks = enc.update(bytes(nbytes)) + enc.finalize()
    bits = np.unpackbits(np.frombuffer(ks, dtype=np.uint8))[:n]
    return bits.astype(np.float64) * 2 - 1
