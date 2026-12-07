# Running on RunPod

Both experiments ran on RunPod GPU pods in one EU data center, with a network volume mounted at `/workspace` so models, caches and checkpoints survive pod restarts.

## What you need

- A RunPod account and an API key in `RUNPOD_API_KEY` (see `.env.example`). Never commit it.
- A network volume in the same data center as the GPU you want. Put its id in `RUNPOD_VOLUME_ID`.
- A Hugging Face token in `HF_TOKEN` for the gated models (pyannote).

## GPUs used

| Job | GPU | Price at the time |
|---|---|---|
| TTS LoRA training | RTX 4090 / RTX PRO 4500 / RTX PRO 6000 | $0.74–0.89 / $0.72 / $2.49 per hour |
| Haru-4B live sessions | RTX 4090 | $0.89 per hour |
| Haru-4B LoRA training (S3–S4d) | RTX PRO 4000 Blackwell (24 GB) / RTX PRO 4500 | $0.57 / $0.72 per hour |

## Patterns that worked

- **Throwaway pods.** GPU stock in one data center is often gone. `tts/infra/wait_for_gpu.sh` polls every ~25 s and creates a pod on the volume from a list of GPU types, stopping at the first success, so at most one pod is billed. Terminate the pod after use.
- **Start scripts per experiment.** `sts/infra/runpod/start_haru.sh` installs Haru-4B once into the volume and starts the live server; `sts/pipeline/start_s*.sh` run each spike's stages.
- **Password on anything public.** The live talk page sits behind HTTP Basic auth (`PREVIEW_PASSWORD`). Without a password, the server refuses to load an adapter.
- **Nothing private leaves the volume.** Audio, transcripts, latents and checkpoints stay on the network volume. Only numbers are copied back.

`tts/infra/runpod-setup.md` is the log of the TTS runs, with IDs replaced by placeholders.
