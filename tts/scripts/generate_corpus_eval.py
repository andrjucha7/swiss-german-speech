#!/usr/bin/env python3
"""Render the held-out corpus test prompts (eval/test_prompts.tsv) with one model.

Input text is the Standard German prompt, exactly as the LLM sends it at
inference. No reference audio: the adapter alone must carry the voice and the
dialect. Run once per checkpoint, each in a fresh process (no LoRA state leaks):

    python scripts/generate_corpus_eval.py --label base
    python scripts/generate_corpus_eval.py --label step2000 \
        --lora-path out/corpus/lora_r32/step_0002000

Writes out/corpus_eval/<label>/<id>.wav (48 kHz) and provenance.csv.
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--lora-path", default=None)
    ap.add_argument("--prompts", type=Path, default=Path("eval/test_prompts.tsv"))
    ap.add_argument("--out-root", type=Path, default=Path("out/corpus_eval"))
    ap.add_argument("--model-path", default="/workspace/models/VoxCPM2")
    ap.add_argument("--repo-dir", default="/workspace/VoxCPM")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cfg-value", type=float, default=2.0)
    ap.add_argument("--inference-timesteps", type=int, default=10)
    args = ap.parse_args()

    with args.prompts.open() as f:
        prompts = list(csv.DictReader(f, delimiter="\t"))
    out_dir = args.out_root / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "-C", args.repo_dir, "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()

    sys.path.insert(0, str(Path(args.repo_dir) / "src"))
    from voxcpm import VoxCPM  # noqa: E402

    kw = dict(voxcpm_model_path=args.model_path, enable_denoiser=False)
    if args.lora_path:
        kw["lora_weights_path"] = args.lora_path
    model = VoxCPM(**kw)

    rows = []
    for i, p in enumerate(prompts, 1):
        t0 = time.time()
        wav = model.generate(text=p["text"], seed=args.seed, cfg_value=args.cfg_value,
                             inference_timesteps=args.inference_timesteps)
        wall = time.time() - t0
        path = out_dir / f"{p['id']}.wav"
        sf.write(path, wav, 48000)
        dur = len(wav) / 48000
        rows.append({"path": str(path), "id": p["id"], "set": p["set"], "category": p["category"],
                     "text": p["text"], "label": args.label, "lora_path": args.lora_path or "",
                     "seed": args.seed, "cfg_value": args.cfg_value,
                     "inference_timesteps": args.inference_timesteps, "commit_sha": sha,
                     "audio_s": round(dur, 3), "wall_s": round(wall, 3),
                     "rtf": round(wall / dur, 3) if dur else ""})
        if i % 10 == 0 or i == len(prompts):
            print(f"[{args.label}] {i}/{len(prompts)}", file=sys.stderr, flush=True)

    with (out_dir / "provenance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
