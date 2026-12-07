# Model card

## No weights are released

This repository holds training and evaluation code only. No fine-tuned weights are published:

- **TTS (VoxCPM2 LoRA):** trained on one person's voice. Releasing it would let anyone generate speech in that voice.
- **STS (Haru-4B LoRA):** trained on a private conversation between two people, and no variant passed the quality bar (see `eval/REPORT.md`).

## Base models and licences

| Model | Used for | Licence |
|---|---|---|
| [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) (higurashi-ai) | Full-duplex speech-to-speech base | Apache 2.0 (code and weights). Its README calls it a pretrained base model "released for research" |
| VibeVoice tokenizer (inside Haru) | Audio tokens | MIT |
| [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (OpenBMB) | TTS base | `TODO(Andrej)`: confirm from the VoxCPM repository |
| openai/whisper-large-v3 | Word timing in the STS pipeline | Apache 2.0 |
| jonatasgrosman/wav2vec2-large-xlsr-53-german | Forced alignment | Apache 2.0 |
| pyannote/wespeaker-voxceleb-resnet34-LM | Speaker embeddings for the voice check | See its model card (gated on Hugging Face) |

## Intended use

- Research on adapting TTS and full-duplex speech models to Swiss German dialects with little data.
- A starting point for people who fine-tune on recordings they own, or that every speaker agreed to.

## Limits

- One speaker for TTS and one conversation for STS: the results do not generalize to other voices or dialects.
- All listening tests were done by one listener.
- The STS fine-tunes failed. Only the base model's real-time and understanding results are positive.
- Voice data is personal data. Don't train on anyone's voice without their consent.
