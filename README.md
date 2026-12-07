# swiss-german-speech

Fine-tuning open speech models on Zurich German: a TTS model that reads Standard German text in a Zurich German voice, and a full-duplex speech-to-speech model that listens and talks at the same time.

Status: iteration 1. The TTS fine-tune works (preferred over the base model in 43 of 55 blind pairs). The speech-to-speech fine-tunes did not work yet, and the report explains why.

## What's here

```
tts/                 VoxCPM2 LoRA: data prep, prompt generator, text normalizer, configs, blind listening tool
  scripts/             generate_recording_script.py, normalize_text.py, prepare_corpus.py, transcribe.py, ...
  conf/                LoRA configs
  eval/                blind_listen.py and the test prompt lists
  infra/               training and eval scripts for RunPod, GPU watcher, run log
  docs/plans/          the gated validation plan
sts/                 Haru-4B full-duplex fine-tune
  pipeline/haruseq/    word timing, layouts, sequencing and metrics on the frozen model
  pipeline/harutrain/  LoRA training, losses (incl. iMF), free-running tests, diagnostics
  pipeline/audio_common/  interval, time-map, WAV and speaker-embedding helpers
  infra/runpod/        live server patch (password, adapter loading), start script
  data_source.py       the folder layout your own two-speaker data must have
eval/REPORT.md       all results and lessons
MODEL_CARD.md        why no weights are released; base models and licences
data/README.md       public datasets and how the private data was described
infra/runpod/        how the GPU runs were set up
```

## How to run

Both parts are built to run on a rented GPU. See [infra/runpod/README.md](infra/runpod/README.md) for the environment variables (`RUNPOD_API_KEY`, `RUNPOD_VOLUME_ID`, `HF_TOKEN`, `PREVIEW_PASSWORD`). Keep keys out of the repository.

```bash
# TTS: generate prompts, record them, then train
python tts/scripts/generate_recording_script.py
python tts/scripts/normalize_text.py --test
bash tts/infra/train_corpus.sh    # on the GPU pod
python tts/eval/blind_listen.py --manifest <set.json> --results <out.json>

# STS: tests run on CPU with a tiny model; the real runs need the pod
cd sts && uv sync && uv run pytest -q
python -c "import data_source, sys; print(data_source.check_recording(sys.argv[1]))" <recording-folder>
```

## Stack

Python, PyTorch, PEFT (LoRA), VoxCPM2, Haru-4B, Whisper, wav2vec2, pyannote, RunPod, pytest.

## Licence

Code: Apache 2.0 (see [LICENSE](LICENSE)). The base models keep their own licences (see [MODEL_CARD.md](MODEL_CARD.md)).
