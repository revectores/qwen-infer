from dataclasses import dataclass

import torch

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


def _build_prefill_mask(pad_mask: torch.Tensor, device, dtype) -> torch.Tensor:
    """pad_mask: (batch, seq) with 1 for real tokens, 0 for left-padding.
    Returns an additive attention bias of shape (batch, 1, seq, seq): causal + padding.
    """
    bsz, seq_len = pad_mask.shape
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    causal = causal.unsqueeze(0).expand(bsz, -1, -1)
    key_visible = pad_mask.bool().unsqueeze(1).expand(-1, seq_len, -1)
    allowed = causal & key_visible
    bias = torch.zeros(bsz, 1, seq_len, seq_len, dtype=dtype, device=device)
    bias.masked_fill_(~allowed.unsqueeze(1), float("-inf"))
    return bias


@torch.inference_mode()
def generate(
    model: QwenForCausalLM,
    tokenizer,
    prompts: list[str],
    params: SamplingParams | None = None,
    device: str = "cpu",
) -> list[str]:
    """Batched autoregressive generation with KV caching and left-padding."""
    params = params or SamplingParams()
    dtype = next(model.parameters()).dtype

    encoded = [tokenizer.encode(p) for p in prompts]
    max_len = max(len(ids) for ids in encoded)
    pad_id = tokenizer.pad_token_id

    input_ids = torch.full((len(prompts), max_len), pad_id, dtype=torch.long)
    pad_mask = torch.zeros((len(prompts), max_len), dtype=torch.long)
    for i, ids in enumerate(encoded):
        input_ids[i, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long)
        pad_mask[i, max_len - len(ids):] = 1
    input_ids = input_ids.to(device)
    pad_mask = pad_mask.to(device)

    # position_ids account for left-padding so RoPE aligns with real tokens
    positions = (pad_mask.cumsum(dim=-1) - 1).clamp(min=0)

    caches = model.new_caches()
    attn_bias = _build_prefill_mask(pad_mask, device, dtype)
    logits = model(input_ids, positions, attn_bias, caches, last_only=True)
    next_token = _sample_next_token(logits[:, -1, :], params)

    finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    generated = [next_token]
    eos_ids = torch.tensor(sorted(tokenizer.eos_token_ids), device=device)

    cur_positions = positions[:, -1] + 1
    for _ in range(params.max_new_tokens - 1):
        if not params.ignore_eos:
            finished = finished | torch.isin(next_token, eos_ids)
            if bool(finished.all()):
                break

        cur_positions = cur_positions + 1
        # KV cache already holds all previous keys (real + padding); padding
        # keys are masked out permanently via pad_mask below.
        total_len = caches[0].length + 1
        step_mask = torch.cat([pad_mask, torch.ones(len(prompts), 1, dtype=torch.long, device=device)], dim=1)
        pad_mask = step_mask
        bias = torch.zeros(len(prompts), 1, 1, total_len, dtype=dtype, device=device)
        bias.masked_fill_(~pad_mask.bool().unsqueeze(1).unsqueeze(1), float("-inf"))

        logits = model(next_token.unsqueeze(1), cur_positions.unsqueeze(1), bias, caches)
        next_token = _sample_next_token(logits[:, -1, :], params)
        if not params.ignore_eos:
            next_token = torch.where(finished, torch.full_like(next_token, pad_id), next_token)
        generated.append(next_token)

    gen_tokens = torch.stack(generated, dim=1).tolist()
    outputs = []
    for i, toks in enumerate(gen_tokens):
        if params.ignore_eos:
            outputs.append(tokenizer.decode(toks))
            continue
        trimmed = []
        for t in toks:
            if t in tokenizer.eos_token_ids:
                break
            trimmed.append(t)
        outputs.append(tokenizer.decode(trimmed))
    return outputs
