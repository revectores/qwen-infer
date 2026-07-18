from dataclasses import dataclass

import torch

from .block_manager import BlockTable
from .model import QwenForCausalLM


@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    greedy: bool = False
    ignore_eos: bool = False


def _sample_next_token(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """logits: (batch, vocab) -> (batch,) token ids."""
    if params.greedy or params.temperature == 0.0:
        return logits.argmax(dim=-1)

    logits = logits / params.temperature

    if params.top_k > 0:
        top_k = min(params.top_k, logits.size(-1))
        kth_val = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = torch.where(logits < kth_val, torch.full_like(logits, float("-inf")), logits)

    if params.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        cutoff = cumulative > params.top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _estimate_num_blocks(prompt_lens: list[int], max_new_tokens: int, block_size: int) -> int:
    total_tokens = sum(plen + max_new_tokens for plen in prompt_lens)
    safety_margin_blocks = len(prompt_lens) + 8  # partial last block per sequence, plus slack
    return (total_tokens + block_size - 1) // block_size + safety_margin_blocks


@torch.inference_mode()
def generate(
    model: QwenForCausalLM,
    tokenizer,
    prompts: list[str],
    params: SamplingParams | None = None,
    device: str = "cpu",
    block_size: int = 16,
) -> list[str]:
    """Per-sequence paged-KV-cache generation: prefill runs one sequence at a
    time (no padding needed -- each sequence keeps its own true length), then
    all still-active sequences step together in a batched paged decode loop.
    """
    params = params or SamplingParams()
    dtype = next(model.parameters()).dtype

    prompt_ids = [tokenizer.encode(p) for p in prompts]
    pool = model.new_block_pool(
        num_blocks=_estimate_num_blocks([len(ids) for ids in prompt_ids], params.max_new_tokens, block_size),
        block_size=block_size,
        dtype=dtype,
        device=device,
    )

    tables: list[BlockTable] = [BlockTable(block_size) for _ in prompt_ids]
    generated_tokens: list[list[int]] = [[] for _ in prompt_ids]
    next_tokens: list[torch.Tensor] = [None] * len(prompt_ids)  # type: ignore[list-item]

    # Prefill: one sequence at a time, no padding, true length RoPE positions.
    for i, ids in enumerate(prompt_ids):
        table = tables[i]
        table.reserve(pool, len(ids))
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        positions = torch.arange(len(ids), device=device).unsqueeze(0)
        logits = model(input_ids, positions, "prefill", pool, [table], last_only=True)
        table.length = len(ids)
        next_token = _sample_next_token(logits[:, -1, :], params)
        next_tokens[i] = next_token
        generated_tokens[i].append(int(next_token.item()))

    # Decode: batch every still-active sequence together each step.
    eos_ids = set(tokenizer.eos_token_ids)
    active = list(range(len(prompt_ids)))

    for _ in range(params.max_new_tokens - 1):
        if not params.ignore_eos:
            active = [i for i in active if generated_tokens[i][-1] not in eos_ids]
        if not active:
            break

        step_tables = [tables[i] for i in active]
        for table in step_tables:
            table.reserve(pool, 1)

        input_ids = torch.cat([next_tokens[i] for i in active]).unsqueeze(1)
        positions = torch.tensor([tables[i].length for i in active], device=device).unsqueeze(1)
        logits = model(input_ids, positions, "decode", pool, step_tables, last_only=True)
        for table in step_tables:
            table.length += 1

        sampled = _sample_next_token(logits[:, -1, :], params)
        for j, i in enumerate(active):
            next_tokens[i] = sampled[j : j + 1]
            generated_tokens[i].append(int(sampled[j].item()))

    outputs = []
    for i, toks in enumerate(generated_tokens):
        if params.ignore_eos:
            outputs.append(tokenizer.decode(toks))
            continue
        trimmed = []
        for t in toks:
            if t in eos_ids:
                break
            trimmed.append(t)
        outputs.append(tokenizer.decode(trimmed))

    for table in tables:
        pool.free(table.block_ids)
    return outputs
