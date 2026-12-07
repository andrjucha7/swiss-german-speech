# RunPod setup log

## Current resources (corpus fine-tune, created 2026-11-07)

The Gate 0 volume and pod below no longer exist. Current resources:

- Network volume: `tts-ch-finetune`, id `<volume-id>`, 50 GB STANDARD, EU-RO-1, about $3.50/month
- Pod: `tts-ch-finetune`, id `<pod-id>`, 1x RTX 4090 secure cloud, EU-RO-1, $0.89/hr, volume mounted at `/workspace`
  - SSH (direct): `ssh -i ~/.ssh/tts_ch_finetune_runpod -p <port> root@<ip>`. On 2026-11-07 this was `<pod-ip>:31044`. The port changes on every restart, so read it from `get-pod`.
  - Use `rsync -rtz --no-owner --no-group --no-perms`: the network volume rejects chown.
  - The proxy (`ssh.runpod.io`) hangs on non-interactive commands. Use direct SSH.
- Setup: `/workspace/setup.sh` clones VoxCPM at the commit below, builds `/workspace/venv` from `infra/requirements.lock`, and downloads `openbmb/VoxCPM2` to `/workspace/models/VoxCPM2`.
- Project tree on the volume: `/workspace/project/{data,eval,conf,scripts,out,logs}`. `train.sh` (copy in `infra/train_corpus.sh`) validates the manifests and runs `conf/corpus_lora_r32.yaml`. It must run from `/workspace/project/data`: the trainer resolves clip paths against the working directory, while `voxcpm validate` resolves them against the manifest, so validation passes either way.
- A40 stock was only in EU-SE-1, which has no network volumes, so the run uses a 4090 in EU-RO-1.
- Stop the pod between work sessions. A stopped pod still bills its volume.
- A stopped pod only restarts if its host GPU is free. On 2026-11-07 the 4090 host was busy and no 4090 was free in EU-RO-1. The fallback was a throwaway pod on the same volume: 1x RTX PRO 4500 Blackwell (32 GB), $0.72/hr, id `<pod-id>`, terminated after use. The existing venv (torch 2.13+cu130) ran there unchanged. All state lives on the volume, so any EU-RO-1 GPU with 24 GB or more works.
- Run 2 (normalized labels, 2026-11-07): the 4090 host was busy again. A throwaway 1x RTX PRO 4500 pod, id `<pod-id>`, $0.72/hr, ran 14:30 to 16:07 UTC and was then terminated. Training took about 1.9 s/step and the GPU was only about 25% busy, so data loading is the bottleneck. `infra/train_corpus_norm.sh` was stopped after `step_0002000`, then `infra/eval_corpus_norm.sh` rendered both models. Do not stop training with `pkill -f train_voxcpm_finetune` from a watcher script: it also killed the watcher, so the renders had to be started by hand. The trainer saves an extra checkpoint (`step_0002038`) when it is interrupted.

## Gate 0 (historical, 2026-08)

### Account resources

- Network volume: `tts-ch-finetune` — id `<volume-id>` — 100GB STANDARD — EU-RO-1
- Gate 0 pod: `tts-ch-finetune` — id `<pod-id>` — 1x RTX 4090 (secure cloud, EU-RO-1) — $0.74/hr
  - SSH: `ssh root@<pod-ip> -p <port>` (direct) or via proxy `ssh <pod-id>-<suffix>@ssh.runpod.io`
  - Key: `~/.ssh/tts_ch_finetune_runpod` (dedicated keypair, registered in RunPod account settings)
  - Template: `runpod-torch-v280` (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`), CUDA 12.8, torch 2.8.0+cu128
  - Container disk 30GB (ephemeral) + network volume 100GB mounted at `/workspace` (persistent, confirmed via `mounts.network[0].volumeId == <volume-id>`)

## Datacenter / stock check (KTD4)

- Global secure-cloud stock at time of check (2026-08-17): RTX 4090 (24GB) Medium, A40 (48GB) High, A100 80GB PCIe Low. Prices match plan: $0.74/hr, $0.44/hr, $1.39/hr.
- Per-datacenter breakdown was not obtainable (RunPod MCP tool `get-gpu-type` errors on a server-side bug requiring an undocumented `product` param). EU-RO-1 chosen because it already hosts 3 of the account's other network volumes and supports STANDARD volume type — treated as known-working rather than independently verified for A40/A100 stock. Re-check at U6/U9 provisioning time.

## VoxCPM install (U1)

- Repo: `https://github.com/OpenBMB/VoxCPM.git`, cloned to `/workspace/VoxCPM`
- Commit SHA: `ee8161e9e1b7b082cb5721a3a9980da4204401e6` (2026-08-12 21:46:20 +0800)
- ffmpeg already present in the template image (6.1.1-3ubuntu5) — no install needed.

## KTD12 — acoustic-reach check (static, at provisioning)

Read `conf/voxcpm_v2/voxcpm_finetune_lora.yaml`:

```yaml
lora:
  enable_lm: true
  enable_dit: true
  enable_proj: false
  r: 32
  alpha: 32
  dropout: 0.0
```

Traced in `src/voxcpm/model/voxcpm2.py`:
- `enable_dit: true` → LoRA applied to `self.feat_decoder.estimator` (VoxCPM's DiT — the acoustic diffusion decoder), target submodules `["q_proj", "v_proj", "k_proj", "o_proj"]`.
- `enable_lm: true` → LoRA applied to `base_lm` + `residual_lm` (text-LM path), same submodule names.
- `enable_proj: false` by default (projection layers between LM and DiT untouched unless enabled).

**Verdict: PASS.** The shipped default config spans the acoustic path (DiT attention projections), not only text-LM projections. No stop condition triggered. Dynamic confirmation (train ~100 steps, inspect resulting adapter's parameter names) still required per KTD12 at U6.

## Cost log

| Date | Item | Amount |
|---|---|---|
| 2026-08-17 | Network volume created (100GB, EU-RO-1) | ~$0.005/hr ongoing |
| 2026-08-17 | Gate 0 pod launched (RTX 4090) | $0.74/hr while running |
| 2026-11-07 | Run 2 training + renders (RTX PRO 4500, 1h37m) | ~$1.16 |
| 2026-11-11 | Run 3 training + renders (RTX PRO 6000, $2.49/h, throwaway pod <pod-id>, 17:27–18:15 UTC, ~48 min; ~1.0 s/step vs ~1.9 on the 4090) | ~$2.00 |

| 2026-11-12 | Preview renders, 3 sentences × 3 seeds (RTX PRO 4500, $0.72/h, throwaway pod <pod-id>, ~13 min) | ~$0.16 |

EU-RO-1 GPU capacity is often exhausted (5090/PRO 4500 frequently unavailable).
`infra/wait_for_gpu.sh` polls every ~25 s and creates a throwaway pod on the volume
(PRO 4500 → 5090 → PRO 6000), exiting at the first success. Terminate throwaway pods after use.
The old stopped 4090 pod (<pod-id>) was deleted by RunPod by 2026-11-12; there is no
persistent pod any more, only the network volume <volume-id>.

Budget: $40/mo cap (owner-approved, exceeds plan's $16-26 estimate).

## Dependency freeze

`pip install -e .` required a venv at `/workspace/venv` (base image's system Python is
externally managed, PEP 668). `pip freeze` captured to `infra/requirements.lock`
(160 packages). Notably `pip` resolved `torch==2.13.0+cu130` (not the template's
stock 2.8.0+cu128) since VoxCPM's `pyproject.toml` only pins `torch>=2.5.0` — record
this as the actual installed version, not the template's.

Model weights: `openbmb/VoxCPM2` downloaded via `hf download` (the `huggingface-cli`
command is deprecated in `huggingface_hub` 1.27.0, which this install resolved) to
`/workspace/models/VoxCPM2`, 4.7GB — matches the plan's ~4.96GB estimate.

## Generation verification (U1 test scenarios)

- `voxcpm --help` lists `design`, `clone`, `batch`, `validate` — confirmed.
- **Correction to the plan**: the denoiser-disable kwarg is `enable_denoiser=False`,
  not `load_denoiser=False` as KTD19 assumed. `VoxCPM(voxcpm_model_path=..., enable_denoiser=False)` loads without a ModelScope download.
- `model.generate(text=..., seed=42)` accepts the `seed` kwarg without `TypeError` —
  confirms KTD1's premise (the PyPI 2.0.3 release is missing this per upstream #351;
  git `main` at `ee8161e9` has it).
- **Reproducibility confirmed**: identical `(text, seed)` produces byte-identical
  output across two calls. Different seed produces a different-length output (53760
  vs 69120 samples) — trivially confirms it differs, satisfying the "different seeds
  produce audibly different output" check.
- Output: `dtype=float32`, 1D array. Sample rate is **not** an attribute on the
  output — it's `out_sample_rate: 48000` in `config.json` (`sample_rate: 16000` is
  the AudioVAE's internal/encoder rate, matching U4/U5's 16kHz training-clip rate).
- Model load takes ~227s, dominated by `torch.compile` warmup (`optimize=True` by
  default) — one-time cost per process start, not per-generation. Actual generation
  after warmup: ~0.4s for a short sentence.
- `_generate`'s real signature (`src/voxcpm/core.py`) confirms all four KTD2
  conditions are directly supported: `reference_wav_path` alone (isolated),
  `prompt_wav_path`+`prompt_text` (in-context), both together, or neither
  (unconditioned) — and it raises if `prompt_wav_path` is given without
  `prompt_text`, matching U3's expected validation error.
- **Pod restart/persistence check (R13): PASSED.** Restarted the pod
  (`restart-pod`); repo (`git rev-parse HEAD` unchanged), venv, and model weights
  (4.7GB) all intact on `/workspace` afterward, `import voxcpm` works with no
  reinstall. Note: RunPod reassigns the public SSH port on restart (was 38894, is
  now 26702) — check `get-pod` for the current port rather than assuming it's fixed.

U1 is complete.
