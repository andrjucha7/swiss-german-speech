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

## Planning Contract

### Key Technical Decisions

- KTD1. **Install VoxCPM from git `main`, and record the full dependency set.** The published 2.0.3 sdist has no `seed` parameter despite the README documenting it (upstream issue #351); R11 needs reproducible seeds. Pin the commit SHA *and* capture a dependency freeze — a SHA alone leaves transformers and tokenizers to resolve at install time, which is the version-skew failure reported upstream.
- KTD2. **Gate 0 tests four conditions.** VoxCPM2 offers isolated reference (`reference_wav_path`, no transcript) and in-context reference (`prompt_wav_path` plus `prompt_text`). The maintainer's note that the model's Chinese dialects work purely through reference conditioning points at the *in-context* mode; isolated reference is its ablated version. A fourth **unconditioned** render is generated so U7's no-reference arm has a base control. Transcribing one 20-second clip in both conventions costs under an hour.
- KTD3. **Numbers, dates, times, and currency are transcribed as dialect words, not digits.** The source is customer-support content and is dense with them, and Hochdeutsch number forms are among the most audible dialect failures. This is a transcription rule fixed before U5 starts, not a Gate 0 output.
- KTD4. **Two GPU tiers on one network volume.** Gate 0 needs ~8 GB (secure RTX 4090, $0.74/hr). Gate 1 needs ~20 GB for LoRA (secure A40 48 GB, $0.44/hr). Volumes are datacenter-locked and cannot migrate, so before creating the volume, confirm the datacenter carries secure stock at 24 GB, 48 GB, and 80 GB.
- KTD5. **Ship a minimal evaluation instrument, not a metrics harness** (session-settled: user-directed — chosen over ASR-WER, speaker-similarity, and MOS-predictor scoring: the listener is a native speaker and the gate question is coarse). Automatic scoring is deferred and added only if listening cannot separate conditions.
- KTD6. **Blind pairwise forced choice against a threshold with a fixed denominator** (session-settled: user-approved — chosen over open absolute rating: order effects and investment bias). The expected effect is small, and absolute ratings on independently shuffled samples are the least sensitive instrument for small effects. The threshold fixes both the win rate *and* the number of comparisons — a 65% bar over 12 pairs is cleared by chance roughly one session in five. Satisfies R12, R18.
- KTD7. **The listening set's composition is fixed before generation.** Gate 0 produces far more samples than one sitting can judge, so without a pre-declared subset the listener chooses what the gate can conclude after hearing it. Satisfies R23.
- KTD8. **Anchors are the speaker reading actual test sentences, format-matched.** A raw studio clip is identifiable within two seconds by content and bandwidth, which would make the session-validity check vacuous. Anchors read the same sentences, are loudness- and format-normalized to match, and include one AudioVAE round-trip of natural audio as a discrimination probe. Satisfies R10.
- KTD9. **Reserve reference and anchor audio before segmentation.** Left unreserved, Gate 1's adapter trains ~100 epochs on the exact audio used as its inference reference, and the "natural speech" topline is material the model learned to reproduce. Both are unrecoverable after the fact. Satisfies R17.
- KTD10. **Sweep training duration and data fraction; rank is secondary.** At effective batch 16 over ~150-250 clips, 1000 iterations is roughly 65-100 epochs — adapter *capacity* is not binding at that ratio. The `save_interval: 100` checkpoints give a ten-point duration sweep at zero extra cost. Data fraction (25/50/100%) is the only axis that speaks to the actual question — whether more audio would help — and costs two extra runs. Satisfies R6.
- KTD11. **Set `save_interval` to 100 for LoRA arms.** Originally crash safety; under KTD10 it is also the cheapest experimental axis. Adapter checkpoints are tens of megabytes. Satisfies R7.
- KTD12. **Verify the adapter reaches the acoustic path before the sweep, and read the config at provisioning.** Swiss German phonology lives in the acoustic path. If the shipped LoRA config wraps only text-LM projections, no configuration will move phonology and a tooling limitation reads as a genuine null. The static half — reading the target-module list — is available minutes after cloning the repo and runs at provisioning, before the irreversible datacenter choice and before hours of hand transcription. Satisfies R21.
- KTD13. **Log validation loss and select checkpoints by it.** At ~100 epochs training loss falls regardless of whether anything generalizes; falling train loss against flat validation loss is memorization, which sounds identical to a genuine null but means something else. Satisfies R22.
- KTD14. **Per-call reseeding with per-sample provenance, including wall-clock.** Seeding once per process makes every output depend on its predecessors' RNG state, so any change to the sentence list silently shifts everything downstream. The provenance record also captures generation wall-clock and real-time factor — free instrumentation on runs already happening, and the only check that the eventual voice can serve realtime at all. Satisfies R11, R19.
- KTD15. **Copy the Gate 0 archive into the Gate 1 blind set; do not regenerate it.** Gate 0 runs on a 4090 and Gate 1 on an A40; different architectures select different kernels, so bitwise identity across them is not expected. Regenerate the base condition once on the A40 as well, and treat any audible difference between the two base renders as nuisance variance a "condition matters" claim must exceed.
- KTD16. **Global loudness gain, not per-clip normalization.** Per-clip normalization flattens genuine dynamic variation and lifts the noise floor on quiet clips, teaching level-invariant prosody that surfaces as flat delivery — and it passes the shipped validator, which checks only sample rate and duration.
- KTD17. **Segment to 16 kHz mono WAV.** Training config sets `sample_rate: 16000` and the shipped validator errors on mismatch.
- KTD18. **A full-SFT arm gates any no-go.** LoRA alone cannot separate "34 minutes lacks signal" from "LoRA lacked the reach." One run is single-digit dollars. Upstream issue #335 reports full-SFT OOM at 24 GB against a documented 40 GB figure, so budget the 80 GB tier. Trigger is deliberately loose: if the LoRA result is not clearly positive, run it — defining numeric bands costs more thought than the run costs money.
- KTD19. **Disable the ZipEnhancer denoiser** (`load_denoiser=False`) — pulls a ModelScope download and a dependency chain for no benefit.
- KTD20. **`ref_audio` at ~40% fill is conformance, not load-bearing.** It preserves zero-shot cloning across speakers, which is out of scope here. Follow the guidance cheaply; do not debug manifest edge cases for it.
- KTD21. **Avoid the shipped `lora_ft_webui.py`.** Its defaults contradict the shipped config in two places — sample rate 44100 and LoRA alpha 16 against the config's 32.
- KTD22. **Transcribe in two tranches, not one pass.** Hand transcription is the single largest block of owner time in the whole plan — 2-4 hours, all of it before any result exists. Transcribing ~40% of the clips first produces a manifest that is already a legitimate arm of the data-fraction sweep (KTD10), so a training run on it returns a real early signal rather than a throwaway smoke test. The remaining clips are transcribed only if that signal justifies finishing. This changes nothing about the final experiment when both tranches get done — the 100% arm is identical either way — and it caps the loss at roughly one hour if the setup turns out to be broken or the answer arrives early. Cost is one extra training run, a few dollars.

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

The exit is five-way. The positive control is what makes a null readable: VoxCPM's docs say a few dozen clips suffice for timbre and there will be ~200, so the adapter must move timbre whatever it does to phonology — but only where reference cloning is not already supplying it, which is why it is scored on the unconditioned pair.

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

The flat branch is deliberately **not** named NO-GO. A flat result with a passing positive control and a flat full-SFT arm licenses "no movement detectable at 34 minutes" — not "20 hours will not work." Those are different claims and the second is not measured.

### Assumptions and known source conditions

- **Source:** `sg-audio-30min.m4a` — 33.9 minutes, 48 kHz stereo, 251 kbps AAC, recorded on macOS Voice Memos. This is the first-generation file; an earlier MP3 copy was a second lossy generation and is not used. No lossless master exists (Voice Memos was on its Compressed setting), but 251 kbps AAC for speech is near-transparent and codec quality is no longer a meaningful lever. Stereo→mono and 48 kHz→16 kHz are expected conversions.
- **Recorded on a built-in laptop microphone**, not studio equipment — expect room reflections and possible automatic gain control. This is the plan's real quality ceiling, well above the codec. It creates a useful asymmetry: a positive Gate 1 result is conservative, since a properly recorded corpus would only do better, while a negative result cannot fully separate insufficient data from a rough source. The data-fraction curve is the partial answer. For Gate 2: do not record 20 hours on a laptop mic.
- **One speaker**, whose idiolect mixes Zurich and St. Gallen features. The single-speaker assumption holds; the single-dialect one does not. The mix is feature-level rather than segment-level, so filtering is impractical — train on everything.
- **Evaluation target is the speaker's own delivery, not canonical Zurich.** If the model reproduces the speaker's St. Gallen features, that is success, not error. Test sentences are written in Zurich forms; scoring compares against the recorded anchors. Record the mix as a limiting condition in U8, and flag for Gate 2: if this speaker is to be the *Zurich* voice in a three-dialect corpus, either suppress the mix deliberately while recording or use a different speaker.
- **Content is customer-support answers** — drives U2's domain-vocabulary category and makes number, price, and time forms disproportionately important.
- ~34 minutes should yield 150-250 clips at 3-30 seconds. Below ~100 clips the sweep weakens; U5 reports the surviving count.

### Sequencing

U1 and U2 are independent **except** U2's AudioVAE probe and anchor format-matching, which need U1's environment; everything else in U2 runs on the laptop. U4 depends only on U2's reserved-range manifest and runs on CPU locally while Gate 0 occupies the pod. U5 is the join point, and it interleaves with U6 rather than completing first: tranche A transcribed → trained → assessed → tranche B transcribed only if warranted (KTD22). U9 runs only if U7's comparison is not clearly positive.

Three filesystem roots: the laptop (U2, U4, all listening), the Gate 0 pod, the Gate 1 pod. The volume is canonical for data and checkpoints; the laptop consumes generated audio for listening. U4 syncs clips to the volume before U5 builds paths against them.

### Cost and Timeline

GPU rates from the RunPod catalog queried 2026-08-14 (secure cloud); the 100 GB volume bills continuously at roughly $7/month whether or not a pod is attached.

| Item | Rate | Est. hours | Est. cost |
|---|---|---|---|
| U1 + U3, RTX 4090 24 GB | $0.74/hr | ~4 | ~$3 |
| U6 + U7, A40 48 GB | $0.44/hr | ~12 | ~$5 |
| Network volume, 100 GB | ~$0.01/GB/hr-equivalent | ~2 weeks | ~$3 |
| Contingency — reruns, idle pods | — | — | ~$5 |
| **Happy path subtotal** | | | **~$16** |
| U9 full-SFT, A100 80 GB (conditional) | $1.59/hr | ~5 | ~$8 |
| **With the full-SFT arm** | | | **~$26** |

Under $50 either way. The dominant cost is **not** money — it is owner time and the irreversibility of the datacenter choice.

**Owner time:** ~2 hours for U2 (test sentences, anchors, threshold), ~1 hour for tranche-A transcription, ~1.5 hours for tranche B if it runs, ~1.5 hours across the two listening sessions, ~1 hour writing U8. Roughly **5-7 hours total**, of which about 2.5 are before the first result under KTD22.

**Wall-clock:** ~12 hours of machine time, mostly unattended training. Realistically **4-5 working days** if the run goes cleanly, **1-2 weeks** with the full-SFT arm and normal interruptions. Training wall-clock per arm is estimated at ~2 hours and is not documented upstream — treat it as possibly off by 2× in either direction, and record the real figure in `infra/runpod-setup.md` on the first arm so the rest of the sweep can be planned against a measured number.

**Stop the pod between work sessions.** A forgotten idle A40 costs more over a weekend than the entire planned GPU budget.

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

---

## Implementation Units

### U1. Provision the persistent RunPod environment

**Goal:** A secure-cloud pod with VoxCPM installed and verified, on a volume that survives termination.

**Requirements:** R13, R14, R15, R21

**Dependencies:** none

**Files:** `infra/bootstrap.sh`, `infra/requirements.lock`, `infra/runpod-setup.md`

**Approach:**
1. Confirm the target datacenter carries secure stock at 24 GB, 48 GB, and 80 GB before creating anything. Volumes cannot migrate, so this choice is irreversible.
2. Create a 100 GB network volume there; launch a secure RTX 4090 pod from a stock PyTorch CUDA 12.x template with the volume attached.
3. Install system `ffmpeg` — `torchcodec` and `soundfile` need it and stock templates usually lack it.
4. `git clone` VoxCPM onto the volume and install from that checkout. The clone is required regardless: `conf/`, `scripts/`, and `examples/` are absent from the wheel. Record the commit SHA and a dependency freeze (KTD1).
5. **Read the LoRA config's target-module list and record whether it spans the acoustic path** (KTD12). Minutes of work, and it gates everything downstream — if it covers only text-LM projections, stop and report before the datacenter choice compounds.
6. Pre-download the `openbmb/VoxCPM2` weights (~4.96 GB) to a volume-resident cache.
7. Start a running cost and wall-clock log in `infra/runpod-setup.md`.

**Patterns to follow:** Everything that must persist — environment, repo clone, weight cache, data, checkpoints — lives under the volume mount, never the container disk.

**Execution note:** Verify end-to-end before writing other code. A failure here is silent until much later.

**Test scenarios:**
- `voxcpm --help` lists `design`, `clone`, `batch`, and `validate`.
- Loading with `load_denoiser=False` completes without a ModelScope download.
- A trivial generation accepting a `seed` keyword returns audio without `TypeError` — the check that the git install took effect.
- Output array is float32 and its sample rate reads 48000.
- The recorded target-module list is present in `infra/runpod-setup.md` and spans the acoustic path.
- Terminating the pod and relaunching against the volume finds environment, repo, and weight cache intact.
- The chosen datacenter lists secure availability at all three VRAM tiers.

**Verification:** A second pod launched from scratch against the same volume synthesizes without re-downloading or re-installing anything.

---

### U2. Build the evaluation instrument and reserve holdout audio

**Goal:** A fixed test set, recorded anchors, a blind pairwise tool, a written threshold, a declared listening-set composition, and reserved audio ranges — all before any audio is generated or segmented.

**Requirements:** R8, R9, R10, R17, R18, R23

**Dependencies:** none for steps 1-3 and 5-7; **step 4 needs U1's environment** (the AudioVAE probe and anchor format-matching require the model loaded)

**Files:** `eval/test_sentences_gsw.txt`, `eval/test_sentences_de.txt`, `eval/threshold.md`, `eval/blind_listen.py`, `data/holdout.json`, `data/reference/`

**Approach:**
1. Write 25-40 sentence pairs — each in dialect spelling and Standard German, same meaning — in labeled categories: dialect-defining phonology (the /k/→[kx] shift, retained monophthongs such as *Huus* and *Is*, lenis/fortis, vowel length); numbers, dates, times, currency; customer-support domain vocabulary; and two or three hard cases such as *Chuchichäschtli*. Write the Zurich forms.
2. Reserve fixed time ranges at the head and tail of the source for the reference clip and anchors; write them to `data/holdout.json` (KTD9). U4 consumes this as an exclusion list, which keeps U4 independent while making leakage structurally impossible.
3. Extract the 15-30 second voice reference from a reserved range and transcribe it in both conventions — Gate 0's in-context arm needs this.
4. Record the speaker reading 3-5 actual test sentences as anchors (KTD8); these must never enter U4 or U5. Produce one AudioVAE round-trip of natural audio as the discrimination probe — listening to it early also calibrates every later judgment, since it is the realistic quality ceiling.
5. Build `blind_listen.py` for **same-sentence pairwise forced choice**: present two renderings of one sentence, randomize side, collect a preference and free-text note, resolve the mapping only after the session closes.
6. **Declare the listening-set composition in writing before anything is generated** (KTD7): which sentences, which condition pairs, at which seeds, for each gate — sized to roughly 40-50 items, 30-45 minutes of concentrated listening. Anything beyond that is exploratory and cannot feed a verdict.
7. Write `eval/threshold.md` with the pass condition **and its denominator** (KTD6) — e.g. the adapter wins at least 65% of at least 20 phonology forced-choice pairs. Pre-commit that if drops reduce the set below that count, the comparison is reported as underpowered rather than scored.

**Patterns to follow:** This is the one artifact built to last — Gate 2 reuses it so the scaling curve is measured the same way. Everything else here is scratch-grade.

**Test scenarios:**
- Every dialect sentence has exactly one Standard German counterpart; counts match per category.
- The phonology category alone contains at least the threshold's declared comparison count.
- `blind_listen.py` randomizes presentation side independently per pair.
- The condition mapping is unreadable during a session and resolves correctly after it.
- An interrupted session writes the preferences collected so far.
- Anchors are indistinguishable from synthesized samples by filename, sample rate, and integrated loudness.
- Reserved ranges do not overlap each other and lie within the source duration.
- `eval/threshold.md` exists with both a rate and a count, and the listening-set composition is recorded, before U3 generates anything.

**Verification:** A dry run over hand-labeled dummy audio recovers the correct mapping, and the AudioVAE round-trip probe has been listened to and its quality recorded.

---

### U3. Gate 0 — zero-shot baseline

**Goal:** Establish what VoxCPM2 produces with no training, across both conventions and all four conditions.

**Requirements:** R1, R2, R3, R4, R11, R19, R20, R23

**Dependencies:** U1, U2

**Files:** `scripts/generate.py`, `scripts/verify_conditions.py`, `out/gate0/`, `eval/results/gate0.csv`

**Approach:**
1. Build `generate.py` with per-call reseeding and per-sample provenance including wall-clock and derived real-time factor (KTD14), `load_denoiser=False`, defaults `cfg_value=2.0` and `inference_timesteps=10`.
2. Generate every test sentence across four conditions (KTD2): isolated reference, in-context with dialect transcript, in-context with Standard German transcript, and **unconditioned** — each in both text conventions. The unconditioned render is the base control U7's no-reference arm compares against.
3. Use one seed for the main pass and a second seed on the declared subset (R23; U2's composition).
4. Run `verify_conditions.py` before listening: assert every condition produced output and that conditions are pairwise distinct per sentence.
5. Run the blind pairwise session on the pre-declared set only.
6. Record the verdict against R4's three outcomes. A single-convention render failure is a finding, not a stop (R20). The convention is **not** selected here — training uses dialect spelling by default.
7. **If the verdict is credible Swiss German, hold before provisioning the A40.** At a ceiling, R12's pass condition is unsatisfiable — a null cannot distinguish "adaptation does not help" from "nothing was left to gain." Reframe Gate 1 to ask whether fine-tuning *degrades* the baseline and whether it fixes the specific mispronunciations the free-text notes catalogued. This verdict also partly disconfirms the corpus premise in the positive direction: if in-context conditioning already produces credible Swiss German, a curated reference bank may be the cheaper purchase than the 20-hour corpus.

**Execution note:** Listen to a handful of samples manually before generating the full set. Silence, English, or garbage is a configuration problem worth catching early.

**Test scenarios:**
- Identical seed, text, and condition reproduce identical audio across two runs on the same GPU.
- Different seeds on the same text produce audibly different output.
- `reference_wav_path` alone succeeds; `prompt_wav_path` without `prompt_text` raises the documented error.
- The unconditioned condition produces output — the path U7 depends on.
- Every sentence yields non-empty output in every condition.
- `verify_conditions.py` reports zero collisions between conditions for any sentence.
- Every output has a provenance record naming sentence, convention, condition, seed, parameters, commit SHA, wall-clock, and real-time factor.
- Output duration is plausible for input length; a far-above ratio indicates the bad-case retry fired, which matters because retries consume RNG.
- The blind session separates the AudioVAE round-trip probe from clean natural audio — if it does not, the session is not discriminating and the verdict is discarded.

**Verification:** A recorded verdict naming one of R4's three outcomes, an archived baseline with provenance intact, and a recorded real-time factor.

---

### U4. Segment the source recording

**Goal:** The 34-minute file cut into validator-clean training clips, excluding reserved audio.

**Requirements:** R5, R17

**Dependencies:** U2 (holdout manifest only)

**Files:** `scripts/segment_audio.py`, `data/clips/`

**Approach:**
1. Read `data/holdout.json` and exclude the reserved ranges before anything else (KTD9).
2. Downmix stereo to mono. Apply a single global gain computed from the whole file's integrated loudness (KTD16); check true peak so the 16-bit write does not clip.
3. Find pause boundaries with `ffmpeg`'s `silencedetect` filter — ffmpeg is already a dependency (U1 step 3), so this adds nothing to install. A neural VAD such as Silero would pull torch onto the laptop for a scratch-grade step that a threshold detector handles adequately on clean single-speaker audio. The choice is not load-bearing: if silence detection cuts badly on this recording, swapping in Silero is a contained change. Step 4's merge and split rules are what actually determine clip quality.
4. Cut to 3-30 second clips. Merge fragments below 3 seconds into neighbours **only across gaps under ~0.6 seconds** — merging across a long pause produces a clip with multi-second internal silence that the validator accepts and the model learns to reproduce. Drop isolated sub-3-second fragments. Split above 30 seconds at the longest internal pause.
5. Trim to a fixed 150 ms of silence at each end; inconsistent leading silence teaches random initial pauses.
6. Write 16 kHz mono 16-bit WAV (KTD17), naming resampler and dither settings.
7. Emit a review manifest — path, duration, peak, integrated loudness — for spot-checking, then sync clips to the volume.

**Execution note:** Runs on CPU locally while Gate 0 occupies the pod.

**Test scenarios:**
- No clip overlaps any range in `data/holdout.json`.
- Every clip falls within 3-30 seconds and is 16 kHz mono 16-bit.
- No clip contains internal silence longer than ~0.6 seconds.
- Leading and trailing silence is 150 ms within a small tolerance.
- Total clip duration is within a few percent of source duration minus reserved ranges and removed silence.
- No clip begins or ends mid-word on a manual spot-check of a random ten.
- Per-clip loudness varies naturally — a narrow band indicates per-clip normalization, which KTD16 forbids.
- True peak stays below clipping after the global gain.

**Verification:** Clip count and total duration recorded, manual review finds no truncated words, clips present on the volume.

---

### U5. Transcribe and build the training manifest

**Goal:** A JSONL manifest matching VoxCPM's schema, in dialect spelling.

**Requirements:** R5, R6, R8, R17

**Dependencies:** U4

**Files:** `scripts/build_manifest.py`, `data/train.jsonl`, `data/train_25.jsonl`, `data/train_40.jsonl`, `data/train_50.jsonl`, `data/val.jsonl`, `docs/transcription-rules.md`

**Owner time:** ~1 hour for tranche A, ~1.5 hours for tranche B. Tranche B is conditional (KTD22).

**Approach:**
1. Write `docs/transcription-rules.md` **before** transcribing. Spelling rules are the obvious half; the harder consistency problem is disfluencies. Recommended: transcribe all lexical content verbatim, omit non-lexical breaths and lip smacks, and *drop* clips containing false starts or self-corrections. Fix the number rule per KTD3 — dates, times, prices, and reference numbers written as dialect words, not digits.
2. **Draw tranche A: a random ~40% of clips, stratified nothing-in-particular** (the source is one speaker on one topic, so a plain random draw is representative). Transcribe those by hand in dialect spelling, tagging each clip's dominant dialect (Zurich / St. Gallen / mixed) so the idiolect mix is measurable rather than invisible. Roughly one hour. Hold the rest.
3. **Run tranche A through U6 before transcribing tranche B** (KTD22). This is not a smoke test — it is the 40% point of the data-fraction curve, and it either shows the pipeline working end to end or exposes a break while only an hour of transcription is sunk. Transcribe tranche B only if the early signal justifies finishing; if it does not, U8 writes the decision on the 25/40% curve and says so.
4. Transcribe tranche B the same way, against the same rules document. Do not revise the rules between tranches — an inconsistency introduced midway is indistinguishable from a data-volume effect on the very curve this sweep measures. Genuine rule gaps found in tranche A get fixed by re-transcribing the affected tranche-A clips, not by diverging.
5. Build the manifest with the verified schema: `audio` and `text` required, plus `duration` on every row — it lets the loader skip audio loading during filtering. There is no `speaker_id` field; `dataset_id` stays at default. Build it after each tranche, so tranche A produces a complete, validator-clean manifest of its own.
6. Populate `ref_audio` on roughly 40% of rows, each pointing at a different clip of the same speaker (KTD20 — conformance, not load-bearing).
7. Hold out ~20 clips as `val.jsonl`, **drawn from tranche A** so the validation set is identical across both tranches and the data-fraction arms stay comparable. KTD13 makes this consequential.
8. Emit `train_25.jsonl` and `train_50.jsonl` as random 25% and 50% subsets of `train.jsonl` for the data-fraction sweep (KTD10), stratified by dialect tag. Tranche A's own manifest is retained as `train_40.jsonl` — a fourth point on the curve at no extra transcription cost, since it was going to be trained on anyway.
9. Run the containment check as **n-gram overlap**, not exact match — exact match will never fire, while the realistic contamination is a shared support phrase or number format. Emit a list to eyeball. When it fires after Gate 0 generated, *drop* the offending sentence from both gates rather than replacing it, and record the reduced count against the threshold's declared denominator.
10. Report the surviving clip count against the ~100 floor, and which of U2's phonological categories actually occur in the manifest text — a null on /k/→[kx] is uninformative if the tape never contained that context, and the report also feeds Gate 2's script design. Run this after tranche A too: if tranche A already covers the categories thinly, that is worth knowing before spending the second hour.
11. Validate with `voxcpm validate` before training, after each tranche.

**Test scenarios:**
- `voxcpm validate --manifest data/train.jsonl --sample-rate 16000` passes with no errors or duration warnings.
- Every `audio` path resolves from the trainer's working directory on the volume.
- No manifest row references any reserved range from `data/holdout.json` (R17).
- Every `ref_audio` path resolves and no row references itself.
- The `ref_audio` fill rate lands between 30% and 50%.
- Each row's `duration` matches actual file duration within tolerance.
- `train_25.jsonl`, `train_40.jsonl`, and `train_50.jsonl` are proper subsets of `train.jsonl` and preserve the dialect-tag distribution.
- `val.jsonl` is drawn entirely from tranche A and is byte-identical between the tranche-A and full manifests.
- `docs/transcription-rules.md` is unmodified between the two tranches, or a re-transcription of the affected tranche-A clips is recorded.
- The n-gram containment check runs and its output has been reviewed, not just executed.
- `train.jsonl` and `val.jsonl` share no audio paths.
- The surviving clip count and phonological coverage report are recorded.

**Verification:** The validator passes, reported hours match U4's inventory, and both the coverage report and clip count are recorded for U8.

---

### U6. Train and sweep duration and data fraction

**Goal:** Trained adapters whose adaptation demonstrably reaches the acoustic path, evaluated across training duration and data volume.

**Requirements:** R5, R6, R7, R21, R22

**Dependencies:** U5

**Files:** `conf/lora_r32.yaml`, `conf/lora_r16.yaml`, `conf/lora_r64.yaml`, `scripts/run_sweep.sh`

**Approach:**
1. Re-provision onto a secure A40 48 GB against the same volume. Confirm the environment survived before starting.
2. **Confirm acoustic reach** (KTD12): U1 recorded the config's target-module list; now train ~100 steps and inspect the resulting adapter's parameter names to confirm they span the acoustic path in practice. If they do not, stop and report — do not patch the upstream trainer.
3. **Verify resume semantics early**, around step 150: kill the run, resume, confirm the logged step, learning rate, and loss continue rather than restarting. If resume restores only adapter weights, warmup restarts and any interrupted arm is trained differently — a silent confound.
4. Copy the shipped config, set `save_interval: 100` (KTD11), and enable validation-loss logging at each save (KTD13). Hold `num_iters`, `learning_rate: 0.0001`, `warmup_steps: 100`, `batch_size: 2`, `grad_accum_steps: 8`, and `max_batch_tokens: 8192` at shipped values, unchanged across every arm.
5. **Run r=32 on `train_40.jsonl` first and alone** — this is tranche A, and under KTD22 nothing else runs until it has been assessed. Sample its checkpoints for the duration sweep and listen. If it shows no movement and no reason to expect the remaining 60% to change that, stop here and let U8 write the decision on the partial curve.
6. If it justifies finishing: tranche B is transcribed, then run r=32 on the full `train.jsonl` as the primary arm, plus `train_25.jsonl` and `train_50.jsonl` to complete the data-fraction curve (KTD10). Hold `num_iters` constant across fractions — varying both data volume and training duration at once makes the curve unreadable.
7. Select evaluation checkpoints by validation loss across the ten saved points. Record both the minimum-val step and the final-step val loss for each arm.
8. Run r=16 and r=64 confirmation arms only if the duration or data-fraction sweep shows movement.
9. **On OOM at any configuration, apply the reduced-batch setting to every arm and re-run the affected ones** — halving `batch_size` and doubling `grad_accum_steps` on one arm only would confound the comparison. At $0.44/hr this costs a few dollars against an otherwise uninterpretable sweep.

**Execution note:** Run the acoustic-reach confirmation before anything else — the cheapest way to exclude the failure mode most likely to produce a false null.

**Test scenarios:**
- The trained adapter's parameter names span the acoustic path, not only text-LM projections (R21).
- Each run produces `lora_weights.safetensors` and `lora_config.json` under `step_<N>/` plus `latest/`.
- `lora_config.json` records the rank its config specified — the guard against a config not being picked up.
- Loading a checkpoint and generating produces audio measurably different from base on the same seed and text.
- `load_lora` followed by `unload_lora` returns output identical to base.
- Validation loss is logged at every `save_interval` and is non-constant across checkpoints.
- Training loss falling while validation loss stays flat is flagged as memorization, not read as successful training.
- The data-fraction arms differ only in manifest, verifiable from their configs — same `num_iters`, same everything else.
- A killed run resumes with step count, learning rate, and loss continuous.
- Peak VRAM per configuration is recorded for Gate 2 sizing.

**Verification:** Adapters load and generate output distinct from base; a per-checkpoint validation curve exists per arm with a selected evaluation checkpoint; the three-point data-fraction curve is recorded.

---

### U7. Gate 1 — fine-tuned generation and blind comparison

**Goal:** The decisive measurement — does adaptation sound more Swiss German than the baseline?

**Requirements:** R9, R10, R11, R12, R19, R23

**Dependencies:** U2, U6, and U3's archived baseline

**Files:** `out/gate1/`, `eval/results/gate1.csv`

**Approach:**
1. Regenerate the declared listening set through each selected checkpoint using identical sentences, seeds, and parameters. **Generate each adapter in a fresh process** — sequentially loading adapters into a warm model can silently no-op or stack, producing conditions that are secretly identical.
2. Copy the Gate 0 archive into the blind set rather than regenerating it (KTD15). Regenerate the base condition once on the A40 to estimate hardware nuisance variance.
3. Add the **no-reference arm**: best checkpoint rendered unconditioned, paired against U3's unconditioned base render. This answers whether adaptation helps *independently* of reference conditioning — a corpus is bought to make the model know Swiss German, not to copy a reference it could copy anyway.
4. Run `verify_conditions.py`: hash every sample and assert conditions are pairwise byte-distinct per sentence-and-seed. A collision invalidates the run — without this, secretly-identical conditions would pass every other check and read as the plan's headline null.
5. Assemble the blind set to U2's declared composition — not chosen now, chosen before generation.
6. **Score the positive control first, on the unconditioned pair.** Did timbre and prosody move toward the speaker? Every reference-conditioned arm already carries the target timbre via cloning, so the control has no headroom there; unconditioned is the only place it can register. A failure here means the pipeline is broken and no no-go may be written on it.
7. Run the pairwise forced-choice session on phonology, plus absolute rating on naturalness to catch regression. Collect free-text notes on specific mispronunciations — U8 needs them for Gate 2's script design.
8. Unblind, tabulate, and compare against `eval/threshold.md`, checking both the win rate and that the comparison count met the declared denominator.

**Execution note:** Complete the session in one sitting. The declared composition exists to make that achievable.

**Test scenarios:**
- `verify_conditions.py` reports zero byte-collisions between conditions for any sentence-and-seed pair.
- Each adapter was generated in its own process, verifiable from the provenance records.
- The baseline condition is a file copy of the Gate 0 archive, not a regeneration.
- The two base-model renders (4090 archive, A40 regeneration) are compared and their audible difference recorded as nuisance variance.
- The no-reference arm has both an adapted and a base render on the same sentences and seeds.
- Session size matches U2's declared composition.
- Anchors rate at or above every synthesized condition, and the round-trip probe is separable from clean natural audio.
- The comparison count meets the threshold's declared denominator; if not, the result is reported as underpowered.
- The threshold file is unmodified since before the session.

**Verification:** A tabulated per-condition comparison on identical inputs, a positive-control result from the unconditioned pair, and a pass/fail against the fixed threshold.

---

### U9. Full-SFT arm

**Goal:** Separate "34 minutes lacks signal" from "LoRA lacked the reach" before any negative decision.

**Requirements:** R5, R6

**Dependencies:** U7 (runs unless the LoRA result is clearly positive)

**Files:** `conf/full_sft.yaml`, `out/gate1/sft/`

**Approach:**
1. Run unless U7 is clearly positive (KTD18). No numeric band gates this — the run costs less than the deliberation would.
2. Provision the 80 GB tier. Upstream issue #335 reports full-SFT OOM at 24 GB against a documented 40 GB figure, so 48 GB is not safely enough.
3. Copy the shipped full-SFT config — identical to the LoRA config except `learning_rate: 0.00001` and no `lora:` block. **Keep the shipped `save_interval: 500`, not the LoRA arms' 100**, and retain only the current and best-validation checkpoint: full-SFT checkpoints are the whole 2B model plus optimizer state, and ten of them would exhaust the volume mid-run. Log validation loss at every save independently of retention.
4. Generate through the selected checkpoint and fold it into a follow-up blind comparison against the same baseline copy.
5. Record the result either way. Catastrophic forgetting at 34 minutes is a readable outcome, not a failed run.

**Execution note:** This arm exists to make a negative decision defensible. If skipped because the LoRA result was positive, record that it was skipped and why.

**Test scenarios:**
- The run completes without OOM on the 80 GB tier, or the OOM is recorded with its configuration.
- Disk usage stays within the volume across the whole run.
- The resulting checkpoint loads and generates output distinct from both base and the LoRA adapters.
- Validation loss is logged across checkpoints as in U6.
- Base-model capability outside Swiss German is spot-checked for catastrophic forgetting and the result recorded.
- The follow-up comparison uses the same threshold and the same baseline copy as U7.

**Verification:** Either a full-SFT result folded into the comparison, or a recorded decision that the arm was unnecessary.

---

### U8. Write the gate exit decision

**Goal:** A written go/no-go, with the evidence behind it.

**Requirements:** R16

**Dependencies:** U7, and U9 when it ran

**Files:** `docs/gate-decision.md`

**Approach:**
1. State the decision first, as one of the five exit states.
2. Record the positive-control result before anything else. A negative decision is not writable if timbre did not move on the unconditioned pair.
3. Record Gate 0's outcome across all four conditions and whether the in-context arm changed the picture.
4. Record the Gate 1 comparison per checkpoint, per data fraction, and per rank against the threshold, plus the no-reference arm's result. Cite the data-fraction curve when naming the trending or inconclusive branches — it is the only measured evidence about data volume.
5. Answer the second axis: is this a voice worth shipping, or trending toward one?
6. Record the measured real-time factor and whether it is compatible with realtime serving.
7. Record what changes Gate 2's design: which sounds the model gets wrong, whether systematic or random, which phonological categories the tape actually covered, the surviving clip count, and the dialect-mix limitation.
8. Record actual costs and wall-clock from `infra/runpod-setup.md`, against the plan's ~$16 / ~$26 estimate — Gate 2's budget will be extrapolated from these numbers, so the per-arm training wall-clock matters more than the dollar total.
9. **If tranche B was never transcribed, say so in the first paragraph** and state which data fractions the curve actually covers. A decision made on a truncated curve is legitimate but must not be reported as if the full sweep ran.
10. On an inconclusive result, state plainly that it licenses "no movement detectable at 34 minutes" and not "20 hours will not work," and name the cheapest disambiguating next step.
11. **Export before deleting.** Sync `data/`, `docs/transcription-rules.md`, `conf/`, `out/`, and the selected checkpoints off the volume and verify the copy — the hand transcripts are hours of irreplaceable work and exist nowhere else. Only then delete the volume, and note it: 100 GB bills indefinitely.

**Test scenarios:** Test expectation: none — this unit produces a written decision record with no executable behavior.

**Verification:** The document answers whether to record 20 hours without ambiguity, and a reader who was not present can follow the evidence to that conclusion.

---

## Verification Contract

| Check | Where |
|---|---|
| Fresh pod on the volume synthesizes with no re-install | U1 |
| `seed` keyword accepted without `TypeError` | U1 |
| Target-module list recorded and spans the acoustic path | U1, U6 |
| No clip or manifest row overlaps a reserved holdout range | U4, U5 |
| `voxcpm validate --manifest` passes clean | U5 |
| Surviving clip count recorded against the ~100 floor | U5 |
| Validation loss logged and non-constant across checkpoints | U6 |
| Interrupted run resumes with continuous step, LR, and loss | U6 |
| Zero byte-collisions between conditions | U3, U7 |
| Positive control on the unconditioned pair — timbre moved | U7 |
| Round-trip probe separable from clean natural audio | U3, U7 |
| Comparison count met the threshold's declared denominator | U7 |
| Export verified before volume deletion | U8 |

Two checks can invalidate a session's conclusions rather than merely flagging a problem. If **conditions are not pairwise distinct**, the run is void — a null is indistinguishable from a loading bug. If the **round-trip probe is not separable** from clean natural audio, the session was not discriminating; re-run with a fresh sentence subset rather than replaying identical stimuli, since the listener has now heard them.

---

## Gate Exit Checklist

**Blocking answers obtained before starting**
- [ ] RunPod spend approved
- [ ] Anchors recorded, or the skip decision recorded and the dependent checks removed
- [ ] Sensitivity of the recording's content established; scrub rule written if needed

**Environment**
- [ ] Commit SHA and dependency freeze recorded
- [ ] Datacenter carries secure stock at 24, 48, and 80 GB
- [ ] Target-module list read and recorded at provisioning
- [ ] Volume survives pod termination intact
- [ ] Identical seed, text, and condition reproduce identical audio on the same GPU

**Instrument ready before any audio exists**
- [ ] Test sentences written in labeled categories, all outside the source content
- [ ] Anchors recorded reading actual test sentences, format-matched
- [ ] AudioVAE round-trip probe produced and listened to
- [ ] `eval/threshold.md` states both a win rate and a comparison count
- [ ] Listening-set composition declared for both gates
- [ ] Reserved holdout ranges recorded

**Gate 0**
- [ ] All four conditions generated across both conventions
- [ ] Condition distinctness verified before listening
- [ ] Blind session run on the declared set; probe separable
- [ ] Verdict recorded against the three outcomes
- [ ] Baseline archived with provenance; real-time factor recorded
- [ ] If credible Swiss German, Gate 1 reframed before the A40 was provisioned

**Data**
- [ ] No clip overlaps a reserved range
- [ ] All clips 3-30s, 16 kHz mono 16-bit, 150 ms silence each end
- [ ] Global gain applied; per-clip loudness varies naturally
- [ ] `docs/transcription-rules.md` written before transcription began, and unchanged between tranches
- [ ] Numbers, dates, and prices transcribed as dialect words
- [ ] Tranche A trained and assessed before tranche B was transcribed
- [ ] `val.jsonl` drawn from tranche A and identical across both manifests
- [ ] `voxcpm validate` passes clean
- [ ] Data-fraction subsets emitted and verified
- [ ] Surviving clip count and phonological coverage recorded

**Gate 1**
- [ ] Acoustic reach confirmed before the sweep ran
- [ ] Resume semantics verified early
- [ ] Validation loss logged; checkpoints selected by it
- [ ] Memorization check performed
- [ ] Each adapter generated in a fresh process
- [ ] Baseline copied, not regenerated
- [ ] No-reference arm generated with its base control
- [ ] Byte-distinctness verified
- [ ] Positive control passed on the unconditioned pair
- [ ] Comparison count met the declared denominator

**Decision**
- [ ] If not clearly positive, the full-SFT arm ran before any negative decision
- [ ] Exit state named from the five
- [ ] Data-fraction curve cited where the branch depends on data volume
- [ ] Real-time factor recorded
- [ ] Failure modes and dialect-mix limitation catalogued for Gate 2
- [ ] Costs and wall-clock recorded against the estimate
- [ ] If tranche B was skipped, the truncated curve is stated up front
- [ ] Export verified, then volume deleted
- [ ] `docs/gate-decision.md` written with evidence

---

## Definition of Done

- Both gates ran to completion, or a stop condition fired and is documented.
- Every checklist item is checked or explicitly waived with a reason.
- No negative decision was written without the positive control passing and the full-SFT arm having run.
- Data and transcripts were exported and verified before the volume was deleted.
- The evaluation instrument (U2) is reusable unchanged by Gate 2.
- Dead-end configs and scratch outputs are removed rather than left in the tree.

---

## Open Questions

Three of these need an answer from the project owner before the units they gate can run. They are listed first, with the blocking relationship stated, so a session picking this plan up cold knows what to ask for rather than assuming.

- **BLOCKING U1 — RunPod spend approval has not been given.** Nothing may be provisioned without it. The figure to approve is the Cost and Timeline table: ~$16 happy path, ~$26 with the full-SFT arm, plus a 100 GB volume billing at ~$7/month until U8 deletes it. The datacenter choice made at U1 step 1 is irreversible, so this is not a decision to make casually mid-run.
- **BLOCKING U2 step 4 — record the anchors, or skip them?** About 15 minutes of the owner's time to read 3-5 test sentences aloud. **Recommendation: record them.** Without anchors there is no natural-speech topline in the blind set and no session-validity check, which means a listening session that has quietly stopped discriminating cannot be detected — and the Verification Contract treats exactly that condition as invalidating. Skipping is defensible only if the owner accepts that every listening verdict becomes uncheckable. If skipped, remove the round-trip probe checks from U3, U7, and the Verification Contract rather than leaving them as unrunnable steps.
- **BLOCKING U5 step 1 — does the recording contain anything sensitive?** The content is customer-support answers. If any of it is drawn from real cases — customer names, case or reference numbers, addresses, account details — a scrub rule must be added to `docs/transcription-rules.md` before transcription starts, and the same material must be cut from the clips, not merely omitted from the transcripts. Redacting after the manifest exists means re-cutting audio and re-transcribing. If the content is invented or generic, no action is needed; record the answer either way so it is not re-litigated at Gate 2, where a 20-hour corpus makes the same question much larger.
- **What kind of speech is on the tape** — scripted, spontaneous, or interview? Changes segment lengths, disfluency load, and transcription hours. Answerable by listening during U2; blocking for U5's rules document, not for U1-U3.
- **Does VoxCPM's bad-case retry consume RNG?** If so, a retry desynchronizes later samples under a per-process seed — part of why KTD14 reseeds per call. Non-blocking.

---

## Risks

| Risk | Mitigation | Status |
|---|---|---|
| Adaptation never reaches the acoustic path, producing a false null | Target-module read at provisioning; adapter inspection before the sweep (KTD12) | Mitigated |
| Null is unfalsifiable — data vs capacity vs setup | Positive control on the unconditioned pair; data-fraction curve; full-SFT arm (KTD10, KTD18) | Mitigated |
| Memorization at ~100 epochs read as "no gain" | Validation-loss logging and checkpoint selection (KTD13) | Mitigated |
| Reference and anchor audio leak into training | Reserved ranges consumed as an exclusion list (KTD9) | Mitigated |
| Adapter silently not applied during batch generation | Byte-distinctness check; fresh process per adapter (U7) | Mitigated |
| Threshold passed by chance on a small sample | Denominator fixed with the rate (KTD6) | Mitigated |
| Listening set chosen after hearing the samples | Composition declared before generation (KTD7) | Mitigated |
| Transcription rules drift between tranches, confounding the data-fraction curve | Rules frozen before tranche A; fixes applied by re-transcribing tranche A, not by diverging (U5) | Mitigated |
| Hand transcripts lost with the volume | Export verified before deletion (U8) | Mitigated |
| Full-SFT checkpoints exhaust the volume | Shipped save interval plus best-only retention (U9) | Mitigated |
| Built-in-mic source caps achievable quality | First-generation AAC used instead of the transcoded MP3; mic quality recorded as a limiting condition | Partially mitigated |
| Idiolect mixes Zurich and St. Gallen | Clips dialect-tagged; evaluation scored against the speaker's own delivery | Partially mitigated |
| Secure stock unavailable when Gate 1 or U9 starts | Three tiers confirmed at provisioning; volume is datacenter-locked | Partially mitigated |
| Upstream instability and tokenizer skew | SHA plus dependency freeze on a volume-resident environment (KTD1) | Partially mitigated |
| Thirty-four minutes is far below any documented threshold | None — the positive control and data-fraction curve make the null readable instead | Accepted |
| Swiss German too close to German to adapt | None — this is the question the gate exists to answer | Accepted |
| Single-speaker training collapses the speaker space | None — out of scope; carried into Gate 2 | Accepted |

---

## Review Coverage

This plan was reviewed in-process by the adversarial, coherence, feasibility, scope-guardian, and product-lens personas, and 15 findings were applied across four themes. A **cross-model peer review was launched and did not complete** — the job artifacts were cleaned from the temp directory before the session resumed, and the pass was dropped rather than re-run.

The specific coverage that lost is the **whole-document broad read**, which has no in-process equivalent: the persona reviews each examine the plan through one lens, and none of them reads it end to end as a general reader would. Findings of the shape "these two sections contradict each other in a way no single lens owns" or "a competent implementer would still not know how to start" are the ones most likely to be missing.

This is noted rather than repaired because the plan is a throwaway experiment whose worst outcome is a wasted week and $26, and the gates' own instrumentation — the positive control, the byte-distinctness check, the pre-declared threshold — catches the failure modes that actually matter. Worth re-running before Gate 2, where the stakes are months of recording.

---

## Sources

- `OpenBMB/VoxCPM` repo — `examples/train_data_example.jsonl` is the authoritative manifest schema; `conf/voxcpm_v2/voxcpm_finetune_lora.yaml` supplies every training default; `src/voxcpm/core.py` supplies the `_generate` signature, both conditioning modes, and LoRA load/unload; `src/voxcpm/training/validate.py` supplies the duration and sample-rate checks.
- VoxCPM fine-tuning docs — `ref_audio` 30-50% guidance, 20 GB LoRA / 40 GB full-SFT figures, the few-dozen-clips (timbre) versus 500+ hours (new language) thresholds, checkpoint layout.
- Upstream issues #351 (missing `seed` in the release, basis for KTD1), #82 (maintainer: Chinese dialects have no dialect-specific design and work purely through reference conditioning, plus a user's Min Nan failure with both orthographies — the closest analogue to this case and the source of R4's third outcome), #335 (full-SFT OOM at 24 GB, basis for U9's 80 GB tier).
- arXiv 2606.26618 — independent LoRA fine-tune of VoxCPM2 for Khmer and Korean at ~26 hours; Khmer MOS 3.85→4.23, Korean no gain with degradation at high rank. Both are separate languages, which is why the Problem Frame treats the analogy as a prior.
- ZHAW/FHNW Swiss German TTS comparison (arXiv 2305.19750) — SwissDial's 26 studio hours scoring 3.72 MOS against SDS-200's 200 crowdsourced hours at 3.07. The evidence that transcription consistency and source quality dominate raw quantity, behind KTD16 and the MP3 caveat.
- RunPod GPU catalog, queried 2026-08-14 — secure pricing of $0.74/hr (RTX 4090 24 GB), $0.44/hr (A40 48 GB), $1.59/hr (A100 80 GB).
