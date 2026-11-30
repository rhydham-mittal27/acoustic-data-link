"""C3: detectability of W1/W2/W3 and the B3 MFSK to Willie.

    uv run python experiment-3/detect/run_c3.py train       # CNN per waveform, tuning rooms only
    uv run python experiment-3/detect/run_c3.py calibrate   # thresholds from tuning H0 windows
    uv run python experiment-3/detect/run_c3.py test        # test rooms (refuses a second run)

Pre-declared protocol (fixed before any test window was generated)
* Thresholds: per (modem, detector), the 0.99 quantile of N_CAL = 10 000 tuning H0 windows
  (P_FA = 0.01, threat model D1; proposal T4). Training H0 windows use a different seed.
* P_D: fraction of TEST H1 windows above the threshold, per transmit power (grid of C2),
  N_TEST_H1 windows per point, Wilson 95% intervals (D2). Realised P_FA on N_TEST_H0 test-room
  H0 windows (D3). ROC and AUC from test windows (D4). Rustle-style error
  min_threshold(P_miss + P_FA) on test windows (D5).
* No detector sees a test room before 'test'. Bob's FER/BER come from C2's test rows for the
  same BUT test rooms at 1-5 m (experiment-3/data/rooms_test.json).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP3))
sys.path.insert(0, str(EXP3.parent))          # repository root: sifi_eval (provenance)
OUT = EXP3 / "data" / "c3"
GRID = [8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]
MODEMS = ["MFSK", "W1", "W2", "W3"]
N_TRAIN_H1, N_TRAIN_H0 = 1400, 1400
N_CAL, N_TEST_H0, N_TEST_H1 = 10_000, 3000, 250
WORKERS, CHUNK = 6, 50
SEEDS = dict(train=11, cal=22, test=33)


def make(name, key=None):
    import rooms
    if name == "W3" and key is not None:
        from modems import W3
        return W3(coded=True, n_bits=66, key=key)
    rk = json.loads((EXP3 / "data" / "rake_choice.json").read_text())["choice"]
    return rooms.make(name, None if name == "MFSK" else rk[name]["L"])


def bands():
    return {n: tuple(make(n).band_hz) for n in MODEMS}


# --------------------------------------------------------------- workers
def _models():
    import torch
    import cnn
    torch.set_num_threads(1)          # one thread per worker process: no oversubscription
    ms = {}
    for n in MODEMS:
        p = OUT / f"cnn_{n}.pt"
        if p.exists():
            m = cnn.SmallCNN()
            m.load_state_dict(torch.load(p, weights_only=True))
            m.eval()
            ms[n] = m
    return ms


def work_train(name, kind, idx0, n, seed):
    import features as F
    import windows as W
    out_f, out_s = [], []
    b = bands()[name]
    for i in range(idx0, idx0 + n):
        rng = np.random.default_rng([seed, MODEMS.index(name), 0 if kind == "h0" else 1, i])
        if kind == "h0":
            w = W.h0_window("tuning", rng)
        else:
            key = int(rng.integers(1, 2**31 - 2)) if name == "W3" else None   # never the true key
            w = W.h1_window(make(name, key), float(rng.choice(GRID)), "tuning", rng)
        f, spec = F.handcrafted(w["x"], b)
        out_f.append(f)
        out_s.append(spec)
    return out_f, np.stack(out_s)


def work_h0(which, idx0, n, seed):
    """Score H0 windows with every modem's detectors (bands and CNNs)."""
    import cnn
    import features as F
    import windows as W
    ms, bd = _models(), bands()
    rows = []
    for i in range(idx0, idx0 + n):
        w = W.h0_window(which, np.random.default_rng([seed, 9, i]))
        row = dict(room=w["room"])
        for name in MODEMS:
            f, spec = F.handcrafted(w["x"], bd[name])
            row[name] = f | {"cnn": float(cnn.score(ms[name], spec[None])[0])}
        rows.append(row)
    return rows


def work_h1(name, ebn0, idx0, n, seed):
    import cnn
    import features as F
    import windows as W
    ms, b = _models(), bands()[name]
    m = make(name)
    rows = []
    for i in range(idx0, idx0 + n):
        rng = np.random.default_rng([seed, MODEMS.index(name), int(ebn0), i])
        w = W.h1_window(m, ebn0, "test", rng)
        f, spec = F.handcrafted(w["x"], b)
        rows.append(dict(room=w["room"], ir=w["ir"], snr_willie_db=w["snr_willie_db"],
                         **f, cnn=float(cnn.score(ms[name], spec[None])[0])))
    return rows


def pmap(fn, tasks, cache: str | None = None):
    """Parallel map in task order. With `cache`, each task's (JSON-serialisable) result is saved
    to data/c3/cache/<cache>/<i>.json as soon as it finishes, and saved tasks are skipped on a
    re-run, so an interrupted stage resumes. Every task has its own fixed seed, so results do not
    depend on which run computed them."""
    from concurrent.futures import as_completed
    out = [None] * len(tasks)
    todo = list(range(len(tasks)))
    cdir = None
    if cache:
        cdir = OUT / "cache" / cache
        cdir.mkdir(parents=True, exist_ok=True)
        for i in list(todo):
            p = cdir / f"{i}.json"
            if p.exists():
                out[i] = json.loads(p.read_text())
                todo.remove(i)
        print(f"[{cache}] {len(tasks) - len(todo)} of {len(tasks)} tasks already done", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fn, *tasks[i]): i for i in todo}
        for f in as_completed(futs):
            i = futs[f]
            out[i] = f.result()
            if cdir is not None:
                (cdir / f"{i}.json").write_text(json.dumps(out[i]))
    return out


def provenance():
    from sifi_eval import meta
    return dict(git=meta.git_state(), versions=meta.versions())


# --------------------------------------------------------------- stages
def stage_train():
    import torch
    import cnn
    import windows as W
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(n_train_h1=N_TRAIN_H1, n_train_h0=N_TRAIN_H0,
                silence_files=dict(tuning=len(W.silence_files("tuning")), test=len(W.silence_files("test"))),
                rooms=W.split_rooms(), models={})
    for name in MODEMS:
        tasks = [(name, k, i, min(CHUNK, N - i), SEEDS["train"]) for k, N in (("h1", N_TRAIN_H1), ("h0", N_TRAIN_H0))
                 for i in range(0, N, CHUNK)]
        res = pmap(work_train, tasks)
        X, y = [], []
        for (nm, k, *_), (_, spec) in zip(tasks, res):
            X.append(spec)
            y += [1 if k == "h1" else 0] * len(spec)
        X = np.concatenate(X)
        y = np.array(y)
        model, info = cnn.train(X, y)
        torch.save(model.state_dict(), OUT / f"cnn_{name}.pt")
        meta["models"][name] = info | dict(input_shape=list(X.shape[1:]),
                                            size_bytes=(OUT / f"cnn_{name}.pt").stat().st_size)
        print(name, info["params"], "params, final loss", round(info["loss"][-1], 4), flush=True)
    meta["provenance"] = provenance()
    (OUT / "train.json").write_text(json.dumps(meta, indent=1))


def stage_calibrate():
    rows = [r for part in pmap(work_h0, [("tuning", i, min(CHUNK, N_CAL - i), SEEDS["cal"])
                                         for i in range(0, N_CAL, CHUNK)], cache="cal") for r in part]
    import features as F
    thr = {n: {d: float(np.quantile([r[n][d] for r in rows], 0.99)) for d in F.HANDCRAFTED + ["cnn"]}
           for n in MODEMS}
    (OUT / "thresholds.json").write_text(json.dumps(dict(n_windows=len(rows), pfa=0.01, thresholds=thr,
                                                         provenance=provenance()), indent=1))
    print(json.dumps(thr, indent=1))


def stage_test():
    out = OUT / "test.json"
    if out.exists():
        raise SystemExit(f"{out} exists: test rooms already used once.")
    h0 = [r for part in pmap(work_h0, [("test", i, min(CHUNK, N_TEST_H0 - i), SEEDS["test"])
                                       for i in range(0, N_TEST_H0, CHUNK)], cache="test_h0") for r in part]
    tasks = [(n, e, i, min(CHUNK, N_TEST_H1 - i), SEEDS["test"]) for n in MODEMS for e in GRID
             for i in range(0, N_TEST_H1, CHUNK)]
    res = pmap(work_h1, tasks, cache="test_h1")
    h1 = {}
    for (n, e, *_), part in zip(tasks, res):
        h1.setdefault(n, {}).setdefault(str(e), []).extend(part)
    out.write_text(json.dumps(dict(n_h0=len(h0), n_h1_per_point=N_TEST_H1, grid=GRID, h0=h0, h1=h1,
                                   provenance=provenance()), indent=1))
    print("test windows done", len(h0), sum(len(v) for d in h1.values() for v in d.values()))


if __name__ == "__main__":
    {"train": stage_train, "calibrate": stage_calibrate, "test": stage_test}[sys.argv[1]]()
