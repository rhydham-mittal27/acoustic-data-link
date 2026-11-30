"""E1: produce every number in e1_report.tex.   uv run python security/e1_run.py

Outputs: security/data/e1_results.json, security/tables/e1_*.tex
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import adl_secure as S  # noqa: E402
import cavp  # noqa: E402

REFS = {
    "nist_sp800-38d.pdf": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-38d.pdf",
    "nist_sp800-38a.pdf": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-38a.pdf",
    "rfc4303.txt": "https://www.rfc-editor.org/rfc/rfc4303.txt",
    "gcmtestvectors.zip": "https://csrc.nist.gov/CSRC/media/Projects/Cryptographic-Algorithm-Validation-Program/"
                          "documents/mac/gcmtestvectors.zip",
}
ADL_BITS = 66                 # B3/C2 payload per frame
W2_GOODPUT = 13.39            # C2 nominal goodput of W2, 66-bit frames (experiment-3 tables, \gpWtwo)
SEQ_BITS = 16


def test_key(label: str) -> bytes:
    """Fixed, published TEST keys so every number here is reproducible. Never use them on real devices."""
    return hashlib.sha256(b"ADL E1 test key " + label.encode()).digest()[:16]


def ghash_blocks(aad_bytes: int, ct_bytes: int) -> int:
    """Blocks in the GHASH input A||0^v||C||0^u||len(A)||len(C) (SP 800-38D Sec. 7.1): the n of App. B."""
    return math.ceil(aad_bytes / 16) + math.ceil(ct_bytes / 16) + 1


def table_row(tag_bits: int, combined: int):
    """SP 800-38D App. C: the strictest-fitting row (max combined bytes -> max decryptions)."""
    rows = {32: [(2 ** 5, 2 ** 22), (2 ** 6, 2 ** 20), (2 ** 7, 2 ** 18), (2 ** 8, 2 ** 15), (2 ** 9, 2 ** 13),
                 (2 ** 10, 2 ** 11)],
            64: [(2 ** 15, 2 ** 32), (2 ** 17, 2 ** 29), (2 ** 19, 2 ** 26), (2 ** 21, 2 ** 23), (2 ** 23, 2 ** 20),
                 (2 ** 25, 2 ** 17)]}[tag_bits]
    for mx, inv in rows:
        if combined <= mx:
            return mx, inv
    return None, None


def budget_table():
    out = []
    for budget in (66, 88, 128, 256):
        for t in (32, 64):
            pt_bytes = (budget - SEQ_BITS - t) // 8
            if pt_bytes < 1:
                out.append(dict(budget=budget, tag=t, fits=False))
                continue
            pt = 8 * pt_bytes
            comb = 2 + pt_bytes
            n = ghash_blocks(2, pt_bytes)
            mx, inv = table_row(t, comb)
            out.append(dict(budget=budget, tag=t, fits=True, seq=SEQ_BITS, plaintext_bits=pt,
                            spare_bits=budget - SEQ_BITS - t - pt, overhead_bits=budget - pt,
                            plaintext_fraction=pt / budget, combined_bytes=comb, ghash_blocks=n,
                            forgery_per_attempt=n / 2 ** t, table_row_bytes=mx, max_decryptions=inv,
                            expected_forgeries_at_limit=inv * n / 2 ** t))
    return out


def tamper_and_replay(n_frames=200):
    key = test_key("tamper")
    with tempfile.TemporaryDirectory() as d:
        tx = S.Sender(key, 0x0AD10001, Path(d))
        rx = S.Receiver(key, 0x0AD10001, state_dir=Path(d))
        rng = np.random.default_rng(2026)
        flips = accepted_flips = 0
        replay_tries = replay_accepted = 0
        genuine_ok = 0
        for i in range(n_frames):
            f = tx.seal(rng.integers(0, 256, 2, dtype=np.uint8).tobytes())
            for k in range(S.FRAME_BITS):                      # every single-bit change of the frame
                b = S.to_bits(f).copy(); b[k] ^= 1
                flips += 1
                accepted_flips += rx.open(S.from_bits(b)) is not None
            genuine_ok += rx.open(f) is not None
            replay_tries += 1
            replay_accepted += rx.open(f) is not None          # immediate replay
        old = [tx.seal(b"zz") for _ in range(3)]
        for f in old:
            rx.open(f)
        late = 0
        for f in old:                                          # replays after the window moved on
            late += rx.open(f) is not None
        rx2 = S.Receiver(key, 0x0AD10001, state_dir=Path(d))   # receiver restart
        restart_accepted = sum(rx2.open(f) is not None for f in old)
        rand_tries = 20000
        rand_ok = sum(rx2.open(rng.integers(0, 256, S.FRAME_BYTES, dtype=np.uint8).tobytes()) is not None
                      for _ in range(rand_tries))
    return dict(frames=n_frames, single_bit_tampers=flips, tampers_accepted=int(accepted_flips),
                genuine_opened=genuine_ok, replays=replay_tries, replays_accepted=int(replay_accepted),
                late_replays=len(old), late_replays_accepted=late, after_restart_replays=len(old),
                after_restart_accepted=restart_accepted, random_frames=rand_tries, random_accepted=rand_ok)


def nonce_uniqueness(n=200000, crash_p=0.005, reserve=256):
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "c.json"
        c = S.PersistentCounter(path, reserve=reserve)
        seen, crashes, ivs = set(), 0, set()
        for _ in range(n):
            v = c.take()
            seen.add(v)
            ivs.add(S.make_iv(0x0AD10001, v))
            if rng.random() < crash_p:
                c = S.PersistentCounter(path, reserve=reserve)
                crashes += 1
        top = c.next - 1
    return dict(values=n, crashes=crashes, distinct_values=len(seen), distinct_ivs=len(ivs),
                highest_value=top, skipped=top - n)


def end_to_end(n_frames=60, ebn0_db=(8.0, 10.0, 12.0, 14.0)):
    """Sealed 64-bit frames through the C2 W2 modem (64-bit payload, CRC-16 + FEC) in AWGN."""
    for p in (ROOT / "experiment-3", ROOT):
        sys.path.insert(0, str(p))
    from modems import W2
    rk = json.loads((ROOT / "experiment-3" / "data" / "rake_choice.json").read_text())["choice"]
    w2 = W2(rake_l=rk["W2"]["L"], n_bits=S.FRAME_BITS)
    key = test_key("e2e")
    res = []
    rng = np.random.default_rng(64)
    with tempfile.TemporaryDirectory() as d:
        tx = S.Sender(key, 0x0AD10001, Path(d))
        rx = S.Receiver(key, 0x0AD10001)
        dur = None
        for e in ebn0_db:
            crc_ok = opened = wrong = 0
            for _ in range(n_frames):
                pt = rng.integers(0, 256, 2, dtype=np.uint8).tobytes()
                f = tx.seal(pt)
                x = np.asarray(w2.encode(S.to_bits(f)), dtype=float)
                dur = len(x) / w2.fs
                sig = np.sqrt(np.sum(x ** 2) / S.FRAME_BITS / (2 * 10 ** (e / 10)))   # Eb/N0 per frame bit
                pad = int(0.2 * w2.fs)
                y = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
                y = y + sig * rng.standard_normal(len(y))
                bits = w2.decode(y)
                if bits is None:
                    continue
                crc_ok += 1
                got = rx.open(S.from_bits(bits))
                opened += got == pt
                wrong += got is not None and got != pt
            res.append(dict(ebn0_db=e, frames=n_frames, crc_passed=crc_ok, opened=opened, wrong_plaintext=wrong))
    return dict(modem=w2.name, frame_seconds=dur, rows=res)


def write_tables(r):
    T = HERE / "tables"
    T.mkdir(exist_ok=True)
    lines = [r"\begin{tabular}{rrrrrrrll}", r"\toprule",
             r"budget & tag & seq & plaintext & overhead & plaintext & forgery per & max.\ decryptions & "
             r"expected forgeries\\",
             r"(bits) & (bits) & (bits) & (bits) & (bits) & share & attempt $n/2^t$ & per key (Table 1/2) & at that limit\\",
             r"\midrule"]
    for x in r["budget"]:
        if not x["fits"]:
            lines.append(f"{x['budget']} & {x['tag']} & \\multicolumn{{7}}{{l}}{{does not fit (needs at least "
                         f"{SEQ_BITS + x['tag'] + 8} bits)}}\\\\")
            continue
        e = math.log2(x["forgery_per_attempt"])
        lines.append(f"{x['budget']} & {x['tag']} & {x['seq']} & {x['plaintext_bits']} & {x['overhead_bits']} & "
                     f"{100 * x['plaintext_fraction']:.0f}\\% & $2^{{{e:.1f}}}$ & "
                     f"$2^{{{int(math.log2(x['max_decryptions']))}}}$ & {x['expected_forgeries_at_limit']:.2g}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (T / "e1_budget.tex").write_text("\n".join(lines) + "\n")
    e2e = r["end_to_end"]
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$E_b/N_0$ (dB) & frames & CRC passed & opened (correct) & opened (wrong)\\", r"\midrule"]
    for x in e2e["rows"]:
        lines.append(f"{x['ebn0_db']:g} & {x['frames']} & {x['crc_passed']} & {x['opened']} & {x['wrong_plaintext']}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (T / "e1_e2e.tex").write_text("\n".join(lines) + "\n")
    tr, nu, cv = r["tamper_replay"], r["nonce"], r["cavp_total"]
    B = chr(92)
    m = dict(eoneCavpRun=cv["run"], eoneCavpPass=cv["pass"], eoneCavpSkip=cv["unsupported"],
             eoneCavpIvNinetySix=cv["iv96_pass"], eoneCavpTagThirtyTwo=cv["tag32_pass"],
             eoneCavpTagSixtyFour=cv["tag64_pass"], eoneCavpFail=cv["expected_fail"],
             eoneTamper=tr["single_bit_tampers"], eoneTamperAcc=tr["tampers_accepted"], eoneFrames=tr["frames"],
             eoneReplays=tr["replays"], eoneReplaysAcc=tr["replays_accepted"], eoneRandom=tr["random_frames"],
             eoneRandomAcc=tr["random_accepted"], eoneNonceN=nu["values"], eoneNonceCrashes=nu["crashes"],
             eoneNonceDistinct=nu["distinct_ivs"], eoneNonceSkipped=nu["skipped"],
             eoneFrameSec=f"{e2e['frame_seconds']:.2f}",
             eoneDaysAtLimit=f"{S.MAX_DECRYPTIONS * e2e['frame_seconds'] / 86400:.0f}",
             eoneGoodputNow=f"{W2_GOODPUT:.2f}", eoneGoodputSec=f"{16 / e2e['frame_seconds']:.2f}",
             eoneCryptoVer=r["cryptography"], eoneOpenSSL=r["openssl"])
    (T / "e1_values.tex").write_text("".join(f"{B}newcommand{{{B}{k}}}{{{v}}}\n" for k, v in m.items()))


def main():
    import cryptography
    from cryptography.hazmat.backends.openssl import backend
    per_file = cavp.run_all()
    tot = {k: sum(v.get(k, 0) for v in per_file.values())
           for k in ("run", "pass", "mismatch", "iv96_pass", "tag32_pass", "tag64_pass", "expected_fail")}
    tot["unsupported"] = sum(v.get("unsupported_by_library", 0) for v in per_file.values())
    refs = {}
    for name, url in REFS.items():
        p = HERE / "refs" / name
        refs[name] = dict(url=url, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    r = dict(cryptography=cryptography.__version__, openssl=backend.openssl_version_text(),
             refs=refs, cavp=per_file, cavp_total=tot, budget=budget_table(),
             tamper_replay=tamper_and_replay(), nonce=nonce_uniqueness(), end_to_end=end_to_end())
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "e1_results.json").write_text(json.dumps(r, indent=1))
    write_tables(r)
    print(json.dumps({k: r[k] for k in ("cryptography", "openssl", "cavp_total", "tamper_replay", "nonce",
                                        "end_to_end")}, indent=1))


if __name__ == "__main__":
    main()
