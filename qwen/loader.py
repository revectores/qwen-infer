import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from .config import QwenConfig
from .model import QwenForCausalLM


def _find_shards(model_dir: Path) -> list[Path]:
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    shards = sorted(model_dir.glob("model-*-of-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors weights found in {model_dir}")
    return shards


def load_model(model_dir: str | Path, device: str = "cpu", dtype: torch.dtype = torch.bfloat16) -> QwenForCausalLM:
    model_dir = Path(model_dir)
    config = QwenConfig.from_pretrained(model_dir)

    state_dict: dict[str, torch.Tensor] = {}
    for shard in _find_shards(model_dir):
        state_dict.update(load_file(shard))

    model = QwenForCausalLM(config)

    # HF checkpoints with tied embeddings omit lm_head.weight entirely; our
    # QwenForCausalLM likewise has no lm_head submodule in that case, so the
    # key sets should match exactly.
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [m for m in missing if m != "lm_head.weight"]
    if missing:
        raise RuntimeError(f"Missing keys when loading weights: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading weights: {unexpected}")

    model = model.to(device=device, dtype=dtype)
    model.eval()
    # Fused QKV/gate-up GEMMs are OFF by default: attribution runs showed
    # the fused GEMM's different CUDA reduction order flips occasional
    # greedy tokens over long rollouts (decode_cache_stress valid rate
    # 0.917 -> 0.667 fused, long bucket 0.833 -> 0.333) while buying only
    # ~1ms of first-token latency (24.0ms vs 25.0ms measured on the TTFT
    # suite) -- the other prefill optimizations carry that win. Opt in
    # with QWEN_ENABLE_FUSION=1 where output stability doesn't matter.
    if os.environ.get("QWEN_ENABLE_FUSION", "0") == "1":
        model.fuse_inference()
    return model
