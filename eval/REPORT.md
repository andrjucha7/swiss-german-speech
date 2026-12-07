# Evaluation report

Two experiments, both on Zurich German. Numbers only: no audio, transcripts or speaker data are in this repository.
One listener (the author) did every listening test, so treat the listening numbers as one person's judgement, not a panel.

## TTS: VoxCPM2 + LoRA on a self-recorded Zurich German corpus

**Result: the fine-tune works.** In a blind A/B test, the LoRA checkpoint at step 2000 was preferred over the base model in 43 of 55 pairs.

| Item | Value |
|---|---|
| Base model | VoxCPM2 (OpenBMB) |
| Data | One speaker (the author), read prompts in Zurich German: 2,439 train clips (131.8 min), 53 val (2.7 min), 69 test (3.6 min) |
| Labels | Standard German text for each Zurich German clip |
| Training | LoRA r32 on the LM and the acoustic path (DiT attention projections), 3,000 iterations, effective batch 16, lr 1e-4, checkpoints every 250 steps (`tts/conf/corpus_lora_r32.yaml`) |
| Hardware | RunPod, EU-RO-1. RTX 4090 ($0.74–0.89/h), RTX PRO 4500 ($0.72/h), RTX PRO 6000 ($2.49/h, ~1.0 s/step vs ~1.9 s/step on the 4090) |
| Cost of the logged runs | Run 2 ~$1.16 (1 h 37 min), run 3 ~$2.00 (~48 min), preview renders ~$0.16 |

Method: blind pairwise forced choice (`tts/eval/blind_listen.py`). The presentation side is randomized per pair with a session salt, and the labels are revealed only after the session.

| Session | Comparison | Result |
|---|---|---|
| Final | LoRA step 2000 vs base | 43 LoRA, 1 base, 5 ties |
| Final (anchor check) | Real recording vs LoRA step 2000 | 6 of 6 real recording. The listener can still tell real from synthetic |
| Times | Time-normalized labels vs plain labels | 9 of 9 time-normalized |
| Number normalization | Normalized labels vs normalizing only at inference | 12 vs 13, 11 ties. No difference |
| Names and weekdays | Targeted extra recordings vs none | 14 targeted, 9 none, 15 ties. Leans to the targeted set; names alone showed no change |

What helped: writing numbers and times as words in the labels (`tts/scripts/normalize_text.py`, 83 self-test cases), and a short targeted recording set for weekdays.
Not measured yet: WER/CER of the generated speech through a Swiss German ASR model. `TODO(Andrej)`

The plan (`tts/docs/plans/`) defines the gates: Gate 0 measures the base model with no training; Gate 1 measures whether a LoRA moves it, with a positive control and a fixed threshold.

## STS: Haru-4B full-duplex speech-to-speech on Zurich German

**Result: the base model runs in real time and understands Zurich German. Four fine-tuning attempts (S4–S4d) did not make it speak Zurich German better, and all four were closed as negative results.**

Data: about 43 minutes (2,572.5 s kept) of one private conversation between two consenting speakers. Training used a 600 s stretch and evaluation a separate 300 s held-out stretch. Frames are 133 ms (19,293 frames).

### S1: the base model as it is (RTX 4090, $0.89/h)

| Check | Result |
|---|---|
| Real time | 5 browser connections, 706 s in total: mean 24.0–24.2 ms per 133.3 ms frame, p95 25.4–25.7 ms, max 35.0 ms |
| Understanding Zurich German | Median 5 of 5 |
| Standard German quality | Median 2.5 of 5 |
| Speaking Zurich German | Median 2.5 of 5 |
| Turn-taking | Median 3 of 5 |
| Voice match to a 10 s reference | Median 1 of 5 |
| Cost | ~$0.79 for setup, checks and sessions |

### S3: training layout, measured with the frozen model

Compared how far text tokens should lead the audio. The winner was **lead 1**: text 1 frame ahead of the audio onset, with the end-of-pause token directly before the first token. Five seeds, RTX PRO 4500. Total cost about $0.74.

### S4–S4d: LoRA fine-tunes

| Spike | What changed | Outcome |
|---|---|---|
| S4 (2 runs) | First LoRA on the 600 s stretch. Run 2 picked the checkpoint by held-out audio loss | Trained as planned, but live output was unintelligible and did not stop for interruptions. The base model on the same server sounded good |
| S4b | A: text placed on time. B: a loss term that copies the live sampler. C: both | B and C went silent. A put text on time, but its audio was no more German. Cause found: the live term pulls the one-step output toward the mean latent, which decodes as silence |
| S4c | A gentler LoRA with better alignment | No variant passed the bar at the live setting or at guidance 1.0 |
| S4d | Haru's own iMF loss for the audio (27 tests check that the loss equals the model's) | No variant passed. 1x RTX PRO 4000 Blackwell, $0.57/h, about 2.3 h |

Every variant trains with teacher forcing on recorded audio and never sees its own output. The free-running test is where all of them lose German. The next attempt should target that gap (training on the model's own output), and it needs far more than 10 minutes of conversation.

Only LoRA weights were trainable (32.5 M of 5.3 B parameters). A checksum of the 1,022 frozen tensors after training showed 0 changed.

## Open items

- `TODO(Andrej)`: WER/CER before and after for the TTS fine-tune.
- `TODO(Andrej)`: audio samples in the author's own voice (base vs LoRA), if he decides to publish them.
