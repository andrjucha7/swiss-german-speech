---
title: VoxCPM2 Swiss German Validation Gates - Plan
type: feat
date: 2026-08-14
deepened: 2026-08-15
updated: 2026-08-16
artifact_contract: ce-unified-plan/v1
artifact_readiness: implementation-ready
product_contract_source: ce-plan-bootstrap
execution: code
---

# VoxCPM2 Swiss German Validation Gates - Plan

## Goal Capsule

**Objective.** Decide whether fine-tuning VoxCPM2 on Swiss German justifies recording a 20-hour corpus, using only the ~34 minutes of audio that already exists.

**Two gates.** Gate 0 measures what the base model produces with no training. Gate 1 measures whether a LoRA fine-tune moves it. The comparison between them is the decision.

**The expensive error is a false negative.** A wrong go-ahead costs a few weeks of pilot recording; a wrong no-go kills a months-long project. So the plan spends its effort making a null result *interpretable* — separating "30 minutes lacks signal" from "the adaptation never reached the acoustic path" from "the pipeline was broken."

**Execution profile.** Throwaway experiment, not a product. Scripts are scratch-grade except the evaluation instrument (U2), which the next gate reuses. No CI, no packaging, no hardening.

**Authority.** The listening verdict is ground truth; this plan builds instruments to make it reliable, not to replace it. Where this plan and VoxCPM's shipped config disagree, the shipped config wins and the discrepancy is recorded.

**Stop conditions.** Stop and report rather than working around:
- **Both** text conventions fail to render at Gate 0. A single-convention failure is a finding, not a stop (R20).
- The adapter does not reach the acoustic path (U6 step 2) — stop and report; do not patch the upstream trainer.
- LoRA training OOMs at every configuration on 48 GB.
- The manifest schema in the repo differs from what U5 assumes.

**Tail ownership.** The run ends at U8's written decision. Gate 2 is out of scope.

---

## Product Contract

### Summary

Run two experiments against the existing 34-minute recording — a zero-shot baseline and a LoRA fine-tune sweeping training duration and data fraction — and produce a written go/no-go on recording a 20-hour corpus. Both gates run on RunPod secure cloud and are judged by blind pairwise listening against a threshold fixed in advance.

### Problem Frame

Swiss German TTS does not exist off the shelf. The commercial API (Plapperi) has been ruled out, so there is no incumbent and no external quality baseline.

VoxCPM2 is the chosen engine: real German coverage, Apache-2.0 weights, official LoRA tooling, and — unusually — no phonemizer dependency, so Swiss German dialect spelling goes in as raw text. What it does not have is Swiss German. Its own docs say a new language needs 500+ hours; the only independent low-resource result moved Khmer meaningfully at 26 hours and moved Korean not at all, with the authors concluding that adaptation helps mainly where the base model is genuinely weak.

That analogy is a prior, not a prediction. Khmer and Korean are separate languages; Swiss German is a *variety* of one the model already knows. Neither data point covers that regime, and the plan must not pre-load the Korean reading into how a null is interpreted.

The proposed next investment is a 20-hour purpose-built recording across three dialects — months of work. These gates exist to test the premise first, for about a week and under $50 of GPU time. A negative result is as valuable as a positive one, but only if it is trustworthy; most of this plan's machinery exists to make the null falsifiable rather than merely observed.

### Requirements

**Gate 0 — zero-shot baseline**

- R1. Gate 0 records what VoxCPM2 produces for held-out Swiss German text with no fine-tuning, using the existing recording only as a voice reference.
- R2. Gate 0 synthesizes each test sentence in both dialect spelling and Standard German.
- R3. Gate 0 tests both conditioning modes — isolated reference and in-context reference-plus-transcript — plus an unconditioned render.
- R4. Gate 0 classifies the base model into one of three outcomes: credible Swiss German, German-accented Swiss text, or failure to render the input.
- R20. A render failure in one convention only is recorded as a finding, not treated as a stop condition.

**Gate 1 — LoRA fine-tune**

- R5. Gate 1 trains only on the existing ~34-minute recording. No licensed corpora, no new recording.
- R6. Gate 1 sweeps two axes: training duration, sampled from intermediate checkpoints, and data fraction. LoRA rank is a secondary confirmation.
- R7. Training checkpoints survive pod interruption with at most a few minutes of lost work.
- R8. Test sentences never appear in training data.
- R17. Audio used as an inference reference or listening anchor is excluded from training and validation data.
- R21. The adaptation is verified to reach the acoustic path before the sweep runs.
- R22. Validation loss is logged at every checkpoint and selects the checkpoint each condition is evaluated at.

**Evaluation**

- R9. Every listening comparison is blind.
- R10. Every listening set includes format-matched natural-speech anchors of the same test sentences.
- R11. Gate 0 and Gate 1 use identical test sentences and identical generation seeds.
- R12. Gate 1 passes only if it beats the Gate 0 baseline against a threshold recorded before the session.
- R18. The pass threshold, including the number of comparisons it is computed over, is written down before any Gate 1 audio is heard.
- R19. Every generated sample carries provenance including generation wall-clock; each condition is verified distinct before listening.
- R23. Listening sessions are capped at a size one person completes in a single sitting, with composition fixed before generation.

**Environment**

- R13. The environment, model weights, and data persist across pod termination.
- R14. Pods run on secure cloud, single-tenant.
- R15. VoxCPM is installed from git `main`, not the PyPI release, and the full dependency set is recorded.

**Exit**

- R16. The run produces a written go/no-go decision, including the evidence behind it.

### Key Decisions

- **VoxCPM2 over a fine-tuned German Piper/VITS** (session-settled: user-directed — chosen over Piper/VITS: accepts a GPU in the serving path for a higher quality ceiling, Apache-2.0 weights, and no phonemizer dependency, since espeak-ng has no Swiss German voice). Governs R1, R5.
- **Train on dialect spelling by default** (session-settled: user-directed — chosen over letting Gate 0's rendering verdict select the convention: Gate 0 measures *rendering at inference*, Gate 1 needs a *training target*, and Standard German orthography is already correctly mapped by the base model, so a LoRA trained on it fights an incumbent mapping). Gate 0's verdict now only *excludes* a convention that fails to render at all. Governs R2, R20.
- **Self-evaluation by a native Swiss German speaker** (session-settled: user-directed — chosen over a 5-7 rater panel: the project owner is a native speaker, removing the recruitment dependency). Governs R9, R10, R12. Conflict call-out: a single invested rater makes the *threshold* the bias surface rather than the individual judgments, which is why R18 exists.
- **No incumbent baseline** (session-settled: user-directed — chosen over measuring Plapperi first: it has been ruled out as unusable). Governs R12 — the pass condition is Gate 1 versus Gate 0 plus the owner's shippability judgment.

### Scope Boundaries

In scope: provisioning, the evaluation instrument, both gates, the conditional full-SFT arm, and the exit decision.

Out of scope: Gate 2 and the 20-hour corpus; LiveKit integration and latency engineering (measurement only, per R19); dataset licensing; script authoring for the corpus.

#### Deferred to Follow-Up Work

- Automatic metrics (ASR round-trip WER, speaker similarity, artifact detection). Added only if listening cannot separate conditions — see KTD6. The Swiss German ASR model is not installed up front for this reason.
- Multi-speaker cloning-preservation testing. Belongs to Gate 2.
- Mixing Standard German data in to limit catastrophic forgetting. At 34 minutes the forgetting risk is small and the dilution cost is not.

#### Deliberately Not Done

These were raised in review, considered, and **rejected on purpose** (session-settled: user-directed — "stick to minimal since gate 0-1 is just for iteration and testing to see before investing time into recording 20+ h of audio"). They are recorded so they are not re-proposed as improvements.

The test that each failed: *does this change whether the experiment gives a trustworthy answer?* Rigor that protects the verdict was kept — the pre-declared threshold with its denominator, the positive control, the blind sessions. Rigor that only makes the write-up more formal was cut.

| Rejected | Why |
|---|---|
| Pre-registering a numeric definition of "would I ship this voice" | The owner is the only rater and the only customer. Formalizing a private judgment adds ceremony without adding independence. U7's threshold already pre-commits the part that is bias-prone. |
| Numeric bands for the flat and regression branches | KTD18 deliberately keeps the full-SFT trigger loose because the run is cheaper than the deliberation. Numeric bands on a ~20-comparison sample would be false precision. |
| Pre-scoping what each of the five exit branches leads to | Gate 2 is out of scope. Planning five futures before the measurement exists is the exact investment these gates are meant to defer. |
| A written recovery procedure for datacenter stock exhaustion | The mitigation is the up-front three-tier check (KTD4). Beyond that, the recovery is "re-transcribe nothing, re-upload the clips elsewhere" — recoverable in an hour and not worth a procedure. |
| A requirements-to-unit traceability matrix | Each unit already names its R-IDs inline. A separate matrix is a second copy to keep in sync. |
| A written rationale for the dataset-licensing decision | The licensed corpora are out of scope for both gates (R5 trains on the existing recording only). The analysis belongs to the Gate 2 corpus decision, not here. |

If Gate 1 comes back positive and Gate 2 gets funded, several of these become worth doing — at that point the stakes justify the formality. They do not at this one.

---

### High-Level Technical Design

```mermaid
flowchart TB
  A["sg-audio-30min.m4a<br/>33.9 min, single speaker"] --> B["U2: reserve reference<br/>+ anchor ranges"]
  B --> C["U4: VAD segmentation<br/>excludes reserved ranges"]
  B --> D["U3: Gate 0 generation<br/>4 conditions x 2 conventions"]
  E["U2: test sentences + anchors<br/>+ threshold with fixed N"] --> D
  D --> F["U3: blind pairwise listening"]
  F --> G{"Gate 0 verdict"}
  G -->|"both conventions fail"| Z["STOP: engine choice invalid"]
  G -->|"credible Swiss German"| I["HOLD: reframe Gate 1"]
  G -->|"otherwise"| H["record baseline"]
  I --> J
  C --> J["U5 tranche A: transcribe ~40%<br/>dialect spelling, numbers as words"]
  H --> J
  J --> T["U6: verify acoustic reach,<br/>train the 40% arm"]
  T --> U{"early signal<br/>worth finishing?"}
  U -->|"no"| V["truncate: decide on the<br/>partial curve, and say so"]
  V --> N
  U -->|"yes"| W["U5 tranche B:<br/>transcribe the rest"]
  W --> K["U6: sweep duration<br/>x data fraction"]
  K --> L["U7: generate + blind compare"]
  E --> L
  L --> M{"clearly positive?"}
  M -->|"yes"| N["U8: decision"]
  M -->|"no"| O["U9: full-SFT arm"]
  O --> N
```


```mermaid
flowchart TB
  S["Gate 1 vs Gate 0, blind,<br/>against the fixed threshold"] --> P{"Timbre moved,<br/>unconditioned pair?"}
  P -->|"no"| Q["SETUP ERROR<br/>do not write a no-go"]
  P -->|"yes"| A{"Phonology vs threshold"}
  A -->|"worse than baseline"| R["REDIRECT: fine-tuning regresses;<br/>price a reference bank instead"]
  A -->|"flat, and full-SFT also flat"| B["INCONCLUSIVE AT THIS SCALE<br/>no movement detectable at 0.5h;<br/>next step is a few-hour pilot"]
  A -->|"clear movement"| C{"Would I ship this voice?"}
  C -->|"yes"| E["GO: corpus justified"]
  C -->|"not yet, trending"| F["GO: scale is the missing input"]
  C -->|"no, artifacts persist"| G["HOLD: quality problem<br/>is not a data problem"]
```

---

## Output Structure

```text
.
├── sg-audio-30min.m4a           # source (git-ignored)
├── conf/
│   ├── lora_r32.yaml            # primary; data-fraction variants derive from it
│   ├── lora_r16.yaml
│   ├── lora_r64.yaml
│   └── full_sft.yaml            # conditional, U9 only
├── data/
│   ├── holdout.json             # reserved reference + anchor ranges
│   ├── clips/                   # 16 kHz mono WAV
│   ├── reference/               # reference clip + recorded anchors
│   ├── train.jsonl              # + train_25/_40/_50.jsonl (_40 = tranche A)
│   └── val.jsonl
├── eval/
│   ├── test_sentences_gsw.txt
│   ├── test_sentences_de.txt
│   ├── threshold.md             # win rate AND comparison count, plus listening-set composition
│   ├── blind_listen.py
│   └── results/
├── infra/
│   ├── bootstrap.sh
│   ├── requirements.lock
│   └── runpod-setup.md          # SHA, datacenter, target-module read, running cost log
├── scripts/
│   ├── segment_audio.py
│   ├── build_manifest.py
│   ├── generate.py
│   ├── verify_conditions.py
│   └── run_sweep.sh
├── out/{gate0,gate1}/
└── docs/
    ├── gate-decision.md
    └── transcription-rules.md
```
