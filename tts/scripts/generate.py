#!/usr/bin/env python3
"""Gate 0 / Gate 1 generation (U3, U7).

Generates every test sentence across the four KTD2 conditions (isolated
reference, in-context, in-context+Standard-German-transcript, unconditioned)
in both text conventions (dialect, Standard German), with per-call reseeding
and per-sample provenance including wall-clock and real-time factor (KTD14).

Run on the pod, inside the venv:
    /workspace/venv/bin/python3 scripts/generate.py --gate gate0 --seed 1234
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf


def load_sentences(path: Path) -> list:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sid, category, text = line.split("|", 2)
        rows.append({"id": sid, "category": category, "text": text})
    return rows


def get_commit_sha(repo_dir: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


CONDITIONS = {
    "isolated": dict(reference_wav_path="REF", prompt_wav_path=None, prompt_text=None),
    "incontext_dialect": dict(reference_wav_path=None, prompt_wav_path="REF", prompt_text="REF_TRANSCRIPT_DIALECT"),
    "incontext_standard": dict(reference_wav_path=None, prompt_wav_path="REF", prompt_text="REF_TRANSCRIPT_STANDARD"),
    "unconditioned": dict(reference_wav_path=None, prompt_wav_path=None, prompt_text=None),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True, choices=["gate0", "gate1"])
    ap.add_argument("--model-path", default="/workspace/models/VoxCPM2")
    ap.add_argument("--repo-dir", default="/workspace/VoxCPM")
    ap.add_argument("--lora-path", default=None, help="Gate 1 only: path to a trained LoRA adapter's step_N dir")
    ap.add_argument("--reference-wav", default="data/reference/reference.wav")
    ap.add_argument("--reference-transcript", default="data/reference/reference_transcript.txt")
    ap.add_argument("--sentences-gsw", default="eval/test_sentences_gsw.txt")
    ap.add_argument("--sentences-de", default="eval/test_sentences_de.txt")
    ap.add_argument("--out-dir", default=None, help="defaults to out/<gate>/")
    ap.add_argument("--seed", type=int, default=1234, help="base seed for the main pass")
    ap.add_argument("--second-seed", type=int, default=5678, help="second seed, applied only to --subset-ids")
    ap.add_argument("--subset-ids", default=None, help="comma-separated sentence ids to also render with --second-seed (R23's declared subset)")
    ap.add_argument("--sentence-ids", default=None, help="comma-separated sentence ids to restrict this run to (default: all)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS), help="comma-separated condition names to render")
    ap.add_argument("--conventions", default="dialect,standard", help="comma-separated conventions to render (dialect,standard)")
    ap.add_argument("--cfg-value", type=float, default=2.0)
    ap.add_argument("--inference-timesteps", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir or f"out/{args.gate}")
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = out_dir / "provenance.csv"

    # Parse the reference transcript file's dialect/standard lines (data/reference/reference_transcript.txt format).
    ref_transcripts = {}
    for line in Path(args.reference_transcript).read_text().splitlines():
        for key in ("dialect", "standard"):
            if line.strip().startswith(f"{key}:"):
                ref_transcripts[key] = line.split(":", 1)[1].strip()

    sentences_gsw = {r["id"]: r for r in load_sentences(Path(args.sentences_gsw))}
    sentences_de = {r["id"]: r for r in load_sentences(Path(args.sentences_de))}
    assert sentences_gsw.keys() == sentences_de.keys(), "gsw/de sentence id sets differ"

    sentence_ids = args.sentence_ids.split(",") if args.sentence_ids else list(sentences_gsw)
    subset_ids = set(args.subset_ids.split(",")) if args.subset_ids else set()
    conditions = args.conditions.split(",")
    conventions = args.conventions.split(",")
    commit_sha = get_commit_sha(Path(args.repo_dir))

    sys.path.insert(0, str(Path(args.repo_dir) / "src"))
    from voxcpm import VoxCPM  # noqa: E402

    print(f"Loading model (lora={args.lora_path})...", file=sys.stderr)
    t0 = time.time()
    model_kwargs = dict(voxcpm_model_path=args.model_path, enable_denoiser=False)
    if args.lora_path:
        model_kwargs["lora_weights_path"] = args.lora_path
    model = VoxCPM(**model_kwargs)
    print(f"Model loaded in {time.time() - t0:.1f}s", file=sys.stderr)

    rows = []
    n_total = len(sentence_ids) * len(conditions) * len(conventions)
    n_done = 0

    convention_maps = {"dialect": sentences_gsw, "standard": sentences_de}
    for convention in conventions:
        sentence_map = convention_maps[convention]
        for sid in sentence_ids:
            s = sentence_map[sid]
            for cond_name in conditions:
                spec = CONDITIONS[cond_name]
                kwargs = dict(text=s["text"], cfg_value=args.cfg_value, inference_timesteps=args.inference_timesteps)
                if spec["reference_wav_path"] == "REF":
                    kwargs["reference_wav_path"] = args.reference_wav
                if spec["prompt_wav_path"] == "REF":
                    kwargs["prompt_wav_path"] = args.reference_wav
                    kwargs["prompt_text"] = ref_transcripts["dialect"] if spec["prompt_text"] == "REF_TRANSCRIPT_DIALECT" else ref_transcripts["standard"]

                seeds_to_run = [args.seed] + ([args.second_seed] if sid in subset_ids else [])
                for seed in seeds_to_run:
                    fname = f"{sid}_{convention}_{cond_name}_seed{seed}.wav"
                    out_path = out_dir / fname

                    t0 = time.time()
                    wav = model.generate(seed=seed, **kwargs)
                    wall_s = time.time() - t0

                    sf.write(out_path, wav, 48000)
                    audio_s = len(wav) / 48000
                    rtf = wall_s / audio_s if audio_s > 0 else None

                    rows.append({
                        "path": str(out_path),
                        "sentence_id": sid,
                        "category": s["category"],
                        "convention": convention,
                        "condition": cond_name,
                        "seed": seed,
                        "cfg_value": args.cfg_value,
                        "inference_timesteps": args.inference_timesteps,
                        "commit_sha": commit_sha,
                        "lora_path": args.lora_path or "",
                        "wall_clock_s": round(wall_s, 3),
                        "audio_duration_s": round(audio_s, 3),
                        "real_time_factor": round(rtf, 4) if rtf else None,
                        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    })
                    n_done += 1
                    if n_done % 20 == 0 or n_done == n_total:
                        print(f"{n_done} renders done", file=sys.stderr)

    with provenance_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} renders written to {out_dir}, provenance: {provenance_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
