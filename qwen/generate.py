import os
from dataclasses import dataclass

import torch

from .block_manager import BlockTable
from .cuda_graph import get_decode_graphs
from .model import QwenForCausalLM
from .radix_cache import RadixCache

@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    greedy: bool = False
    ignore_eos: bool = False
    # Additive logit penalty per prior occurrence of a token in the
    # GENERATED text (never the prompt -- retrieval answers must be free to
    # copy prompt tokens). Deterministic: greedy becomes penalized argmax.
    # 0.0 disables. Standard anti-degeneration decoding control.
    frequency_penalty: float = float(os.environ.get("QWEN_FREQ_PENALTY", "0.0"))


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


def logits_dtype_for(model):
    return next(model.parameters()).dtype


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
    radix_cache: RadixCache | None = None,
    max_new_tokens_list: list[int] | None = None,
) -> list[str]:
    """Per-sequence paged-KV-cache generation: prefill runs one sequence at a
    time (no padding needed -- each sequence keeps its own true length), then
    all still-active sequences step together in a batched paged decode loop.

    If `radix_cache` is given (a persistent cache the caller keeps across
    generate() calls), each prompt's longest already-cached prefix -- against
    any previously seen sequence, not just an identical one -- is reused, and
    only the new suffix is actually run through the model. Without it, a
    fresh ephemeral pool is created and freed within this single call, same
    as before RadixAttention support existed.

    `max_new_tokens_list` optionally gives each sequence its own new-token
    budget (a request-stream scheduler batches requests with different
    budgets into one call); sequences drop out of the decode batch as they
    reach their individual limit. When omitted, every sequence uses
    `params.max_new_tokens`, exactly as before.
    """
    params = params or SamplingParams()
    dtype = next(model.parameters()).dtype

    prompt_ids = [tokenizer.encode(p) for p in prompts]
    limits = list(max_new_tokens_list) if max_new_tokens_list is not None else [params.max_new_tokens] * len(prompt_ids)
    if len(limits) != len(prompt_ids):
        raise ValueError(f"max_new_tokens_list has {len(limits)} entries for {len(prompt_ids)} prompts")
    limits = [max(int(lim), 1) for lim in limits]

    if radix_cache is None:
        pool = model.new_block_pool(
            num_blocks=_estimate_num_blocks([len(ids) for ids in prompt_ids], max(limits), block_size),
            block_size=block_size,
            dtype=dtype,
            device=device,
        )
    else:
        pool = radix_cache.pool

    tables: list[BlockTable] = [BlockTable(pool.block_size) for _ in prompt_ids]
    matched_nodes_per_seq: list[list] = [[] for _ in prompt_ids]
    tree_owned_blocks_per_seq: list[int] = [0] * len(prompt_ids)
    generated_tokens: list[list[int]] = [[] for _ in prompt_ids]
    next_tokens: list[torch.Tensor] = [None] * len(prompt_ids)  # type: ignore[list-item]

    # Prefill: one sequence at a time, no padding, true length RoPE positions.
    for i, ids in enumerate(prompt_ids):
        table = tables[i]
        prefix_len = 0
        attach_node = None

        if radix_cache is not None:
            matched_block_ids, matched_nodes = radix_cache.match_prefix(ids)
            # Always leave at least the prompt's last token to compute fresh,
            # so there's always a real forward pass producing next-token logits.
            usable_blocks = min(len(matched_block_ids), (len(ids) - 1) // pool.block_size)
            if usable_blocks < len(matched_nodes):
                radix_cache.release(matched_nodes[usable_blocks:])
            matched_nodes_per_seq[i] = matched_nodes[:usable_blocks]
            table.append_block_ids(matched_block_ids[:usable_blocks])
            prefix_len = usable_blocks * pool.block_size
            table.length = prefix_len
            attach_node = matched_nodes[usable_blocks - 1] if usable_blocks > 0 else radix_cache.root

        suffix_len = len(ids) - prefix_len
        if radix_cache is not None:
            radix_cache.reserve_with_eviction(table.blocks_needed(suffix_len))
        table.reserve(pool, suffix_len)

        # Warm short-suffix fast path: when every full block of the prompt is
        # already cached, the remaining 1..block_size suffix tokens run as a
        # single persistent-CUDA-graph replay (a padded batch-16 decode step
        # with per-row lengths -- see DecodeGraphSet.run_suffix_prefill)
        # instead of an eager ~200-kernel prefill forward.
        next_token = None
        if (
            radix_cache is not None
            and prefix_len > 0
            and len(ids) - prefix_len <= pool.block_size
            and (params.greedy or params.temperature == 0.0)
            and str(device).startswith("cuda")
            and os.environ.get("QWEN_DISABLE_CUDA_GRAPH", "0") != "1"
            and os.environ.get("QWEN_DISABLE_SUFFIX_GRAPH", "0") != "1"
        ):
            try:
                graphs = get_decode_graphs(model, pool, device)
                if (
                    graphs is not None
                    and len(table.block_ids) <= graphs.table_width
                    and len(ids) + 1 <= graphs.max_position
                ):
                    next_token = graphs.run_suffix_prefill(ids[prefix_len:], prefix_len, table.block_ids).clone()
            except Exception:
                next_token = None  # fall through to the eager prefill

        if next_token is None:
            input_ids = torch.tensor([ids[prefix_len:]], dtype=torch.long, device=device)
            positions = torch.arange(prefix_len, len(ids), device=device).unsqueeze(0)
            logits = model(input_ids, positions, "prefill", pool, [table], last_only=True, prefix_len=prefix_len, max_position=len(ids))
            next_token = _sample_next_token(logits[:, -1, :], params)
        table.length = len(ids)

        if radix_cache is not None:
            total_full_blocks = len(ids) // pool.block_size
            if total_full_blocks > (prefix_len // pool.block_size):
                start = prefix_len // pool.block_size
                new_tokens = ids[start * pool.block_size : total_full_blocks * pool.block_size]
                new_block_ids = table.block_ids[start:total_full_blocks]
                inserted_nodes, actual_block_ids = radix_cache.insert(new_tokens, new_block_ids, attach_node=attach_node)
                table.block_ids[start:total_full_blocks] = actual_block_ids
                matched_nodes_per_seq[i].extend(inserted_nodes)
            tree_owned_blocks_per_seq[i] = total_full_blocks

        next_tokens[i] = next_token
        generated_tokens[i].append(int(next_token.item()))

    # Decode: batch every still-active sequence together each step.
    eos_ids = set(tokenizer.eos_token_ids)
    active = list(range(len(prompt_ids)))
    uniform_limits = all(lim == limits[0] for lim in limits)
    steps = limits[0] - 1 if uniform_limits else 0

    if params.ignore_eos and uniform_limits and steps > 0 and prompt_ids:
        # Fast path (fixed-step decode): every sequence runs exactly `steps`
        # more tokens, so the entire decode's block needs are known now.
        # Pre-reserve them all, build the decode context (padded block-table
        # tensor, lengths, and per-step flat KV write slots) once, and run a
        # loop that never touches the host: no per-step Python list -> GPU
        # copies, no per-sequence pool writes (one index_copy_ per layer
        # instead), no .item()/.tolist() until after the last step.
        # Heterogeneous per-sequence budgets fall through to the general
        # loop below, which drops sequences as they hit their own limit.
        if radix_cache is not None:
            radix_cache.reserve_with_eviction(sum(t.blocks_needed(steps) for t in tables))
        for table in tables:
            table.reserve(pool, steps)

        max_blocks = max(len(t.block_ids) for t in tables)
        block_tables_tensor = torch.tensor(
            [t.block_ids + [0] * (max_blocks - len(t.block_ids)) for t in tables],
            dtype=torch.long,
            device=device,
        )
        all_slots = torch.tensor(
            [
                [
                    t.block_ids[(t.length + s) // pool.block_size] * pool.block_size
                    + (t.length + s) % pool.block_size
                    for t in tables
                ]
                for s in range(steps)
            ],
            dtype=torch.long,
            device=device,
        )  # (steps, batch)
        lengths_buf = torch.tensor([t.length + 1 for t in tables], dtype=torch.long, device=device)
        positions_buf = torch.tensor([[t.length] for t in tables], dtype=torch.long, device=device)
        input_buf = torch.cat(next_tokens).unsqueeze(1)  # (batch, 1)
        out_buf = torch.empty(len(tables), steps, dtype=torch.long, device=device)

        # RoPE positions reach max length + steps; grow the cos/sin table to
        # its final size now so no allocation happens inside the loop (or,
        # worse, inside CUDA-graph capture, where it would abort the capture).
        max_pos_final = max(t.length for t in tables) + steps + 1
        model.model.rotary_emb._ensure_cache(max_pos_final, device, next(model.parameters()).dtype)

        # Persistent CUDA graphs: one captured step per batch size, reused
        # across every generate() call on this pool (see qwen/cuda_graph.py).
        # Requires a persistent pool (radix cache) -- graphs bind to the
        # pool's KV tensors -- and greedy sampling (argmax is in-graph).
        entry = None
        if (
            (params.greedy or params.temperature == 0.0)
            and input_buf.is_cuda
            and radix_cache is not None
            and os.environ.get("QWEN_DISABLE_CUDA_GRAPH", "0") != "1"
        ):
            try:
                graphs = get_decode_graphs(model, pool, device)
                if (
                    graphs is not None
                    and block_tables_tensor.shape[1] <= graphs.table_width
                    and max_pos_final <= graphs.max_position
                ):
                    entry = graphs.get(len(tables), penalty=params.frequency_penalty)
            except Exception:
                entry = None  # capture unsupported here -> plain fast loop

        if entry is not None:
            # Seed the graph's static buffers from this call's real state:
            # tokens chain in-graph, lengths advance in-graph, and the block
            # tables are fully pre-reserved so the wide table is written once.
            entry["tokens"].copy_(input_buf[:, 0])
            entry["lengths"].copy_(positions_buf[:, 0])
            entry["bt"][:, : block_tables_tensor.shape[1]].copy_(block_tables_tensor)
            if entry["freq_mask"] is not None:
                entry["freq_mask"].zero_()
                entry["freq_mask"].scatter_add_(
                    1, input_buf, torch.full_like(input_buf, params.frequency_penalty, dtype=entry["freq_mask"].dtype)
                )
            for s in range(steps):
                entry["graph"].replay()
                out_buf[:, s] = entry["tokens"]
        else:
            freq_mask = None
            if params.frequency_penalty > 0.0:
                vocab = model.config.vocab_size
                freq_mask = torch.zeros(len(tables), vocab, dtype=logits_dtype_for(model), device=device)
                freq_mask.scatter_add_(
                    1, input_buf, torch.full_like(input_buf, params.frequency_penalty, dtype=freq_mask.dtype)
                )
            for s in range(steps):
                logits = model(
                    input_buf,
                    positions_buf,
                    "decode",
                    pool,
                    tables,
                    last_only=True,
                    decode_ctx=(block_tables_tensor, lengths_buf, all_slots[s]),
                    max_position=max_pos_final,
                )
                step_logits = logits[:, -1, :]
                if freq_mask is not None:
                    step_logits = step_logits - freq_mask
                sampled = _sample_next_token(step_logits, params)
                out_buf[:, s] = sampled
                input_buf.copy_(sampled.unsqueeze(1))
                if freq_mask is not None:
                    freq_mask.scatter_add_(
                        1, sampled.unsqueeze(1), torch.full_like(sampled.unsqueeze(1), params.frequency_penalty, dtype=freq_mask.dtype)
                    )
                    if os.environ.get("QWEN_PENALTY_MODE", "frequency") == "presence":
                        freq_mask.clamp_(max=params.frequency_penalty)
                lengths_buf += 1
                positions_buf += 1

        for table in tables:
            table.length += steps
        for i, toks in enumerate(out_buf.tolist()):  # one host sync for the whole run
            generated_tokens[i].extend(toks)
    else:
        for _ in range(max(limits) - 1):
            active = [i for i in active if len(generated_tokens[i]) < limits[i]]
            if not params.ignore_eos:
                active = [i for i in active if generated_tokens[i][-1] not in eos_ids]
            if not active:
                break

            step_tables = [tables[i] for i in active]
            if radix_cache is not None:
                radix_cache.reserve_with_eviction(sum(t.blocks_needed(1) for t in step_tables))
            for table in step_tables:
                table.reserve(pool, 1)

            input_ids = torch.cat([next_tokens[i] for i in active]).unsqueeze(1)
            positions = torch.tensor([tables[i].length for i in active], device=device).unsqueeze(1)
            logits = model(
                input_ids, positions, "decode", pool, step_tables, last_only=True,
                max_position=max(tables[i].length for i in active) + 1,
            )
            for table in step_tables:
                table.length += 1

            step_logits = logits[:, -1, :]
            if params.frequency_penalty > 0.0:
                presence = os.environ.get("QWEN_PENALTY_MODE", "frequency") == "presence"
                for j, i in enumerate(active):
                    for t in set(generated_tokens[i]):
                        occ = 1 if presence else generated_tokens[i].count(t)
                        step_logits[j, t] -= params.frequency_penalty * occ
            sampled = _sample_next_token(step_logits, params)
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

    for i, table in enumerate(tables):
        if radix_cache is not None:
            radix_cache.release(matched_nodes_per_seq[i])
            pool.free(table.block_ids[tree_owned_blocks_per_seq[i] :])
        else:
            pool.free(table.block_ids)
    return outputs
