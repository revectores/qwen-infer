"""
Student submission entry point for the strict inference-engine track.

The actual model computation (embedding, RMSNorm, RoPE, GQA attention, SwiGLU
MLP, KV cache, prefill, greedy decode) lives in the ``qwen`` package at the
repository root (../qwen relative to this file) and was written from scratch
in PyTorch -- it never calls AutoModelForCausalLM, model.forward, or
model.generate. This file only adapts that engine to the StudentEngine
interface the benchmark expects.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qwen.generate import SamplingParams
from qwen.generate import generate as run_qwen_generate
from qwen.loader import load_model as load_qwen_model
from qwen.radix_cache import RadixCache
from qwen.tokenizer import QwenTokenizer

_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "auto": torch.bfloat16,
}


def _resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return requested


class StudentEngine:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "float16",
        attn_implementation: str = "sdpa",
        local_files_only: bool = False,
        seed: int = 0,
    ):
        self.device = _resolve_device(device)
        self.torch_dtype = _DTYPE_MAP.get(dtype, torch.float16)
        self.seed = seed

        self.tokenizer = QwenTokenizer(model_path)
        self.model = load_qwen_model(model_path, device=self.device, dtype=self.torch_dtype)

        # Persistent across every generate() call in this engine's lifetime
        # (not recreated per call) -- RadixAttention-style automatic prefix
        # reuse only pays off if the cache actually survives between calls,
        # so different requests sharing a system prompt / template can hit
        # blocks a previous request already computed.
        pool = self.model.new_block_pool(num_blocks=8192, block_size=16, device=self.device)
        self.radix_cache = RadixCache(pool)

    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int,
        batch_size: int = 1,
        suite_name: str | None = None,
    ) -> list[str]:
        step = max(int(batch_size), 1)
        params = SamplingParams(max_new_tokens=max_new_tokens, greedy=True, ignore_eos=True)

        outputs: list[str] = []
        for start in range(0, len(prompts), step):
            chunk = prompts[start : start + step]
            chat_prompts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], add_generation_prompt=True
                )
                for text in chunk
            ]
            outputs.extend(
                run_qwen_generate(
                    self.model,
                    self.tokenizer,
                    chat_prompts,
                    params,
                    device=self.device,
                    radix_cache=self.radix_cache,
                )
            )
        return outputs
