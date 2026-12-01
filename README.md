<div align="center">

# Acoustic Data Link

### Can a noise-like acoustic link be reliable, hard to detect *and* hard to jam — at the same time?

**A pre-registered, fully reproducible evaluation of spread-spectrum acoustic links in measured rooms,<br>
against seven detectors, eight jammers, and a JANUS-like underwater baseline.**

[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Results & docs: CC BY 4.0](https://img.shields.io/badge/results%20%26%20docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)
[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB.svg)](pyproject.toml)
[![Status](https://img.shields.io/badge/status-complete%20except%20real--hardware%20run-orange.svg)](#status)
[![Pre-registered](https://img.shields.io/badge/protocol-pre--registered-success.svg)](docs/charter/sifi_charter.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713469.svg)](https://doi.org/10.5281/zenodo.24713469)

[**Paper (PDF)**](docs/paper/sifi_paper.pdf) ·
[**Results synthesis**](docs/results/results_synthesis.pdf) ·
[**Charter**](docs/charter/sifi_charter.pdf) ·
[**Threat model**](docs/charter/threat_model.pdf) ·
[**Internal review**](docs/paper/review_f3.pdf)

</div>

---

## TL;DR — the answer is *no*, and here is the evidence

| Question | Answer | Key number (95 % interval) |
|---|---|---|
| **Detectable?** | **Yes.** A small CNN finds every spread-spectrum waveform wherever the receiver can decode it. | CNN detection **97 % [94, 98]** (W1), **100 %** (W2, W3) at a 1 % false-alarm rate |
| **More reliable than MFSK in rooms?** | **No**, not at the pre-declared operating point (28 dB). | Frame errors: W1 **26.8 %** vs MFSK **19.8 %**; difference **+7.0 points [+2.1, +11.9]** |
| **Harder to jam?** | **Partly.** Better against band noise, sweeps and pulsed noise; *worse* against tones for the keyed waveform. | Band noise at JSR 10 dB: W3 − MFSK frame errors **−45.0 points [−55.5, −32.5]** |
| **Better underwater than JANUS-style FH-BFSK?** | **No.** The baseline wins in simulation *and* in measured sea channels. | Baseline goodput **3.4–4.8×** higher; in measured channel NCS1 at 17 dB: W2 **97.2 %** packet errors vs baseline **19.2 %** |

> **Negative results, reported as prominently as positive ones.** The contribution of this repository is not a covert
> modem — [one already exists](docs/related_work/related_work.pdf) — but an honest, reproducible *evaluation* that
> anyone can re-run, extend, or prove wrong.

---

## Figures

<table>
<tr>
<td width="50%"><img src="docs/paper/figures/fig_reliability.png" alt="Frame error rate vs Eb/N0 on measured test rooms"><br>
<sub><b>Reliability.</b> Frame error rate on measured test rooms (1–5 m), 570 frames per point, Wilson intervals.
Spread spectrum leads at low and middle energy, but not at the pre-declared point.</sub></td>
<td width="50%"><img src="docs/paper/figures/fig_jamming.png" alt="Jammer-to-signal ratio at 50% frame loss"><br>
<sub><b>Jamming.</b> JSR at which half the frames are lost (higher = more robust), measured rooms. No waveform wins
everywhere.</sub></td>
</tr>
</table>

<img src="docs/paper/figures/fig_detectability.png" alt="Detection probability vs receiver success">
<sub><b>Detectability — the central result.</b> Willie's detection probability at P<sub>FA</sub> = 0.01 (CNN,
cyclostationary chip-rate, wide-band energy) against Bob's share of decoded frames. Wherever Bob decodes, the CNN
detects. The energy detector stays at chance because real room noise varies in level.</sub>

<img src="docs/paper/figures/fig_underwater.png" alt="Underwater goodput and Watermark packet error ratio">
<sub><b>Underwater.</b> Left: goodput over 24 Bellhop shallow-water channels at equal energy per bit. Right: packet error
ratio in FFI's measured Watermark channels — the waveform ranking <i>reverses</i> between static simulation and
time-varying measured channels.</sub>

All figures are drawn directly from the result JSON files by [`docs/paper/make_figures.py`](docs/paper/make_figures.py)
and are readable in greyscale.

---

## What makes this repository different

- **Pre-registered.** Research questions, hypotheses, metrics, stopping rules and a train/test split *by room* were
  fixed in a [charter](docs/charter/sifi_charter.pdf) before any result existed. Every deviation is
  [listed with its reason](docs/results/results_synthesis.pdf), including decisions taken after results were known.
- **Test sets used once.** Final configurations were run on held-out rooms exactly once; the scripts refuse a second run.
- **Every number is traceable.** [`make_synthesis.py`](docs/results/make_synthesis.py) records, for each number in the
  synthesis and the paper, its source JSON file and key; [`check_numbers.py`](docs/results/check_numbers.py) verifies
  that **149 / 149** numbers match and re-reads 10 seeded spot-checks from source.
- **Strong eavesdropper.** Willie knows everything except the key (Kerckhoffs), trains on unlimited transmissions under
  other keys, and is evaluated with seven detector classes — not one hand-picked threshold.
- **Theory checks before experiments.** AWGN BER matched theory within 0.5 dB before any room was used; jamming margins
  matched theory within 0.5 dB without multipath.
- **Standards-grade security layer.** AES-GCM framing passes **31 500 / 31 500** official NIST CAVP vectors; nonce
  uniqueness is proved and stress-tested; 0 of 12 800 single-bit tampers accepted.
- **Measured underwater channels, not only simulation.** FFI's Watermark V1.0 run in MATLAB with its own replay code.

---

## The study at a glance

```mermaid
flowchart LR
    A[A1–A4<br/>Charter, related work,<br/>baseline, threat model] --> B[B1–B4<br/>Channel bank,<br/>sync fix, FEC, harness]
    B --> C2[C2<br/>Reliability<br/>H2]
    B --> C3[C3<br/>Detectability<br/>H3]
    B --> C4[C4<br/>Jamming<br/>RQ4]
    C1[C1<br/>Waveform design] --> C2
    C2 --> C3
    C2 --> C4
    D1[D1–D3<br/>Bellhop toolchain,<br/>48 channels,<br/>JANUS-like baseline] --> D4[D4<br/>Underwater<br/>simulation]
    D4 --> D5[D5<br/>Watermark<br/>measured channels]
    C2 --> E1[E1<br/>AES-GCM<br/>frame security]
    C3 & C4 & D5 & E1 --> F[F1–F3<br/>Synthesis, paper,<br/>internal review]
    C5[C5<br/>Real hardware<br/>⏳ 7 Dec 2026] -.-> F
```

| Waveform | What it is | Receiver |
|---|---|---|
| **MFSK-B3** | 96-tone MFSK, 0.9–6.9 kHz, chirp preamble + CFAR sync, 6-bank tone cycling (tuned baseline) | Energy per tone |
| **W1** | m-sequence DSSS-DBPSK, N = 63, 2400 chip/s, 1.6–6.4 kHz | Correlator |
| **W2** | Chirp binary orthogonal keying, 25 ms up/down chirps | RAKE, 2 fingers |
| **W3** | Keyed noise-like DSSS (fresh chips per bit) | Coherent RAKE, 8 fingers |
| **JANUS-like** | FH-BFSK, 13 tone pairs, K = 9 rate-½ code, built from the published standard | Non-coherent, blind sync |

All in-air modems carry the same 66-bit payload with CRC-16 and a rate-½ K = 7 code at ≈13 bit/s, compared at equal
goodput and equal energy per payload bit.

### Hypotheses and verdicts

| | Hypothesis (pre-registered) | Verdict | Effect size |
|---|---|---|---|
| **H1** | Sync + guard + interleaved FEC restores > 90 % exact frames in measured rooms | **Inconclusive** (not supported under the original wording) | 88.8 % [85.9, 91.1]; 57 of the 64 failures come from one stairway |
| **H2** | Spread spectrum with RAKE beats MFSK in reverberation | **Not supported** | +7.0 points [+2.1, +11.9] frame errors |
| **H3** | Detectors near chance where Bob decodes | **Not supported** | CNN detection ≥ 94 % (lower bound) |

---

## Repository map

```
acoustic-data-link/
├── docs/
│   ├── charter/          Charter v1.0 (questions, hypotheses, decisions) and threat model v1.0
│   ├── related_work/     Related-work matrix and gap statement (22 sources opened and quoted)
│   ├── results/          F1 synthesis + number-traceability scripts
│   ├── paper/            IEEEtran paper draft, figures, internal three-reviewer critique (F3)
│   └── experiments/      Experiment 1 report (Morse baseline)
├── sifi_eval/            Evaluation harness: channels, SNR definition, modems, browser port
├── experiment-2b/        Channel bank (B1), sync diagnosis (B2), FEC ablation + H1 test (B3)
├── experiment-3/         Waveform design (C1), modems + rooms (C2), detectors (C3), jammers (C4),
│                         real-hardware kit and manual (C5)
├── experiment-4/         Bellhop toolchain (D1), shallow-water channels (D2), JANUS-like modem (D3),
│                         underwater comparison (D4), Watermark benchmark (D5)  — separate Python 3.12 env
├── security/             AES-GCM frame security, NIST CAVP vectors, replay window (E1)
└── tools/                Progress monitor, parallel downloader, X-ray replay viewer
```

Every experiment folder has a LaTeX report (`*.tex` + compiled `*.pdf`) and its result files under `data/`.

---

## Reproduce

### 1. Environment

```bash
# Python 3.14, pinned dependencies
pip install uv
uv sync
uv run pytest -q            # unit tests (add -m chrome for the slow browser tests)
```

Experiment 4 (Bellhop) runs in its own pinned Python 3.12 environment:

```bash
cd experiment-4
uv sync
uv run python get_runtime.py   # fetches the GNU Fortran runtime DLLs, SHA-256 + GPG verified (Windows)
uv run python d1_gate.py       # Bellhop toolchain gate
```

### 2. Third-party data (not redistributed — download it yourself)

| Data | Source | Licence | Used for |
|---|---|---|---|
| BUT ReverbDB | Brno University of Technology | CC BY 4.0 | Measured rooms (B1–C4) |
| MIT IR Survey | McDermott Lab, MIT | no licence stated | Measured rooms (B1–C4) |
| NOISEX-92 | SPIB mirror (TNO, 1990) | no licence text — local use only | Jamming noise (C4) |
| Watermark V1.0 | FFI, Norway | free download | Measured underwater channels (D5) |
| NIST CAVP GCM vectors, SP 800-38A/38D, RFC 4303 | NIST / RFC Editor | public | Security tests (E1) |

```bash
uv run python experiment-2b/scripts/build_bank.py   # builds the channel bank (the room split is already in data/split.json)
uv run python security/fetch_refs.py                 # standards + CAVP vectors, SHA-256 checked
```

### 3. Run the experiments

| Step | Command | Output |
|---|---|---|
| B2 sync | `uv run python experiment-2b/sync/evaluate.py` | `experiment-2b/data/sync/` |
| B3 FEC (test set, once) | `uv run python experiment-2b/fec/ablate.py` then `fec/final_test.py` | `experiment-2b/data/fec/` |
| C2 reliability | `uv run python experiment-3/rooms.py rake`, then `tuning`, then `test` (once) | `experiment-3/data/rooms_*.json` |
| C3 detectability | `uv run python experiment-3/detect/run_c3.py` | `experiment-3/data/c3/` |
| C4 jamming | `uv run python experiment-3/jam/run_c4.py` | `experiment-3/data/c4/` |
| D2 channels, D4 eavesdropper | `cd experiment-4 && uv run python d2_scenarios.py && uv run python d4_willie.py` | `experiment-4/data/` |
| D4 underwater comparison | `uv run python experiment-4/d4_compare.py` (root env) | `experiment-4/data/d4_results.json` |
| D5 Watermark | MATLAB: `d5_watermark('janus_like')`, `d5_watermark('w2_bok')`; then `uv run python experiment-4/d5_decode.py` | `experiment-4/data/d5_*.json` |
| E1 security | `uv run pytest security/tests -q && uv run python security/e1_run.py` | `security/data/e1_results.json` |
| F1 synthesis | `uv run python docs/results/make_synthesis.py && uv run python docs/results/check_numbers.py` | `docs/results/` |
| F2 figures | `uv run python docs/paper/make_figures.py` | `docs/paper/figures/` |

Seeds are fixed and logged; every result JSON carries the git commit of the code that produced it. Reports compile
with `pdflatex` (MiKTeX or TeX Live).

---

## Status

**Complete, except the real-hardware run (C5), scheduled for 7 December 2026.** The C5 kit is ready
([`experiment-3/c5_manual.pdf`](experiment-3/c5_manual.pdf)): one laptop and one phone owned by the author, one room,
six placements at 1–5 m, with a sound-level limit and session-length limit set from WHO–ITU and NIOSH guidance.
Until then, **no result in this repository comes from a real transmission**, and the paper's title says
"measured rooms", not "commodity devices".

Open follow-ups (ranked by value per hour, with cost estimates) are in the
[internal review](docs/paper/review_f3.pdf): room-level bootstrap intervals, a paired test for H2, detection versus SNR
at the eavesdropper, and more.

---

## Limitations (read before citing)

- No real-hardware result yet; device responses, clock offset, AGC and loudspeaker non-linearity are not modelled.
- Detection rests on two measured test rooms with silence recordings; the eavesdropper's path loss is not modelled.
- Wilson intervals treat frames as independent; frames from one room are correlated, so intervals are optimistic.
- Simulation points used fixed frame budgets, not the planned 100-error stopping rule.
- The H2 operating point was taken from the baseline's tuning curve, which favours the baseline.
- Underwater receivers do not track Doppler; frame length and receiver design are confounded in D5.
- Decision rules for the hypotheses were finalised after the results; both readings are reported where they differ.

---

## Ethics and dual use

Covert acoustic channels are a known attack technique. This project is **defensive**: it builds and publishes
detectors, and its main finding is that the tested links *can* be detected. All transmissions are simulated, or planned
only between the author's own devices in the author's own room, with synthetic messages and a sound-level limit.
Jammers are never played through a loudspeaker. No device of another person is used and no system is accessed.
See the [threat model](docs/charter/threat_model.pdf).

---

## Citation

```bibtex
@misc{mittal2026acousticdatalink,
  author = {Mittal, Rhydham},
  title  = {Noise-Like Acoustic Links in Measured Rooms: Reliability, Detectability and Jamming},
  year   = {2026},
  note   = {Paper draft, code and data},
  url    = {https://github.com/rhydham-mittal27/acoustic-data-link}
}
```

## Licence

- **Code:** [MIT](LICENSE)
- **Results, figures and documents:** [CC BY 4.0](LICENSE-DATA)
- **Third-party data:** not included; each source keeps its own terms (table above).

## Author

**Rhydham Mittal** — Chandigarh University, India · rhydham937@gmail.com

<sub>Research engineering assisted by Claude (Anthropic). Every number in this repository is traceable to a result file;
every external fact cites a source that was opened.</sub>
