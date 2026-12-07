"""LoRA (PEFT) on the Qwen3.5 backbone of Haru; everything else frozen.

Targets are found from ``named_modules()``: every ``nn.Linear`` inside the
decoder layers, i.e. the full-attention projections (q/k/v/o), the MLP
(gate/up/down) and the Gated-DeltaNet projections (in_proj_qkv/z/b/a,
out_proj). Not targeted: the DeltaNet ``conv1d``, norms, the (tied) token
embedding, the projectors, the MeanFlow head and the codec.

``checksums`` hashes every non-LoRA weight and buffer of the whole model, with
PEFT's ``.base_layer`` renaming undone, so before-attach and after-training
sums compare directly (C2). Adapters are call-derived: they are written with
mode 600 under a mode 700 directory and stay on the volume.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ADAPTER = "default"


def target_modules(lm) -> list[str]:
    from torch import nn

    return [n for n, m in lm.named_modules() if isinstance(m, nn.Linear) and n.startswith("layers.")]


def lora_config(lm, r: int = 16, alpha: int = 32, dropout: float = 0.0):
    from peft import LoraConfig

    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                      target_modules=target_modules(lm))


def attach(model, r: int = 16, alpha: int = 32, dropout: float = 0.0, config=None):
    """Freeze the whole model, then inject a fresh LoRA into ``model.lm`` (B = 0)."""
    from peft import inject_adapter_in_model

    model.requires_grad_(False)
    config = config or lora_config(model.lm, r, alpha, dropout)
    inject_adapter_in_model(config, model.lm, adapter_name=ADAPTER)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()  # fp32 adapter weights: bf16 would swallow small AdamW updates
        p.requires_grad_("lora_" in n)
    model._s4_lora_config = config
    return config


def trainable(model) -> list[tuple[str, int]]:
    return [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]


def lora_state(model) -> dict:
    """CPU copies of every LoRA weight: a checkpoint kept in memory."""
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if "lora_" in n}


def set_lora_state(model, state: dict) -> None:
    """Put ``lora_state`` copies back; every LoRA weight must be in ``state``."""
    import torch

    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.copy_(state[n])


def checksums(model) -> dict[str, str]:
    import torch

    out = {}
    for name, t in model.state_dict().items():
        if "lora_" in name:
            continue
        raw = t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        out[name.replace(".base_layer", "")] = hashlib.sha256(raw.tobytes()).hexdigest()
    return out


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _write_private(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def save_adapter(model, path) -> Path:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save

    path = _private_dir(Path(path))
    sd = get_peft_model_state_dict(model.lm, adapter_name=ADAPTER)
    _write_private(path / "adapter.safetensors", save({k: v.detach().contiguous().cpu() for k, v in sd.items()}))
    cfg = model._s4_lora_config
    meta = {"r": cfg.r, "lora_alpha": cfg.lora_alpha, "lora_dropout": cfg.lora_dropout,
            "target_modules": sorted(cfg.target_modules)}
    _write_private(path / "adapter_config.json", json.dumps(meta, indent=1).encode())
    return path


def load_adapter(model, path, merge: bool = True) -> None:
    """Attach the saved adapter to ``model.lm``; ``merge`` folds it into the base weights."""
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.tuners_utils import BaseTunerLayer
    from safetensors.torch import load_file

    path = Path(path)
    meta = json.loads((path / "adapter_config.json").read_text())
    attach(model, config=LoraConfig(r=meta["r"], lora_alpha=meta["lora_alpha"],
                                    lora_dropout=meta["lora_dropout"], bias="none",
                                    target_modules=meta["target_modules"]))
    sd = load_file(path / "adapter.safetensors", device=str(model.device))
    res = set_peft_model_state_dict(model.lm, sd, adapter_name=ADAPTER)
    missing = [k for k in res.missing_keys if "lora_" in k]
    if missing or res.unexpected_keys:
        raise ValueError(f"adapter does not fit: {len(missing)} missing, {len(res.unexpected_keys)} unexpected")
    model.requires_grad_(False)
    if merge:
        for m in model.lm.modules():
            if isinstance(m, BaseTunerLayer):
                m.merge(adapter_names=[ADAPTER])
