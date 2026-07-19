"""Persistent CUDA-graph capture of the batched decode step.

A decode step for this 0.5B model is ~200 tiny kernel launches; on the RTX
2080 Ti each costs tens of microseconds of CPU dispatch, so eager decode is
launch-overhead-bound. Capturing one whole step (forward + greedy argmax +
state advance) as a CUDA graph turns it into a single launch.

Unlike a per-call capture (the previous approach), one graph is captured
lazily per batch size and reused across every generate() call for the
lifetime of the block pool, all graphs sharing one memory pool. That
removes the repeated warmup+capture cost (a few step-times per call) and
the per-call graph private-memory churn, and lets even short decodes use
the graph path.

All step state lives in static GPU buffers owned by the graph entry:

- ``tokens``  (B,)   int64: input token per sequence; the graph overwrites
                     it with the sampled next token, so consecutive replays
                     chain with no host involvement.
- ``lengths`` (B,)   int64: current sequence length; incremented in-graph.
                     KV write slots and attention extents are derived from
                     it in-graph, so nothing else needs per-step updates.
- ``bt``      (B, W) int64: block tables. The decode kernel's loop bound is
                     a runtime value read from lengths, so the wide static
                     width W costs nothing; the host writes real block ids
                     into the buffer (in-place) before a decode run.

Warmup/capture passes run against a scratch pool block (seeded into every
``bt`` slot) so their garbage KV writes can never land in a block a live
sequence or the radix tree owns.
"""

from __future__ import annotations

import torch

from .block_manager import BlockPool

import os

_PRESENCE_MODE = os.environ.get("QWEN_PENALTY_MODE", "frequency") == "presence"


class DecodeGraphSet:
    def __init__(self, model, pool: BlockPool, device, table_width: int = 1024, max_position: int = 32768):
        self.model = model
        self.pool = pool
        self.device = device
        self.table_width = table_width
        self.max_position = max_position
        self.mempool = torch.cuda.graph_pool_handle()
        self.entries: dict[int, dict] = {}
        self.scratch_block = pool.allocate(1)[0]
        # The captured RoPE gather holds a pointer to the cos/sin tables, so
        # they must be grown to their final size before capture and never
        # reallocated afterwards.
        model.model.rotary_emb._ensure_cache(max_position, device, next(model.parameters()).dtype)

    def _step(self, tokens: torch.Tensor, lengths: torch.Tensor, bt: torch.Tensor, freq_mask: "torch.Tensor" = None, penalty: float = 0.0) -> None:
        bs = self.pool.block_size
        block_idx = torch.div(lengths, bs, rounding_mode="floor")
        slots = bt.gather(1, block_idx.unsqueeze(1)).squeeze(1) * bs + lengths % bs
        logits = self.model(
            tokens.unsqueeze(1),
            lengths.unsqueeze(1),
            "decode",
            self.pool,
            [],
            last_only=True,
            decode_ctx=(bt, lengths + 1, slots),
            max_position=self.max_position,
        )
        step_logits = logits[:, -1, :]
        if freq_mask is not None:
            # Deterministic anti-repetition: subtract the accumulated
            # per-token penalty, then record the sampled token. Both ops are
            # ordinary tensor kernels, so the whole thing stays inside the
            # captured graph.
            step_logits = step_logits - freq_mask
        tokens.copy_(step_logits.argmax(dim=-1))
        if freq_mask is not None:
            freq_mask.scatter_add_(
                1, tokens.unsqueeze(1), torch.full((tokens.shape[0], 1), penalty, dtype=freq_mask.dtype, device=freq_mask.device)
            )
            if _PRESENCE_MODE:
                # presence semantics: flat penalty per seen token, however
                # often it recurs (frequency semantics compound per count).
                freq_mask.clamp_(max=penalty)
        lengths += 1

    def _suffix_step(self, entry: dict) -> None:
        """One warm-prefill step: the (padded) 16-token suffix of a sequence
        whose prefix is fully cached runs as a batch-16 decode step. Row i
        carries per-row length prefix_len + i + 1, so the paged attention
        kernel's ordinary per-sequence masking yields exactly the causal
        staircase over (cached prefix + suffix rows <= i); all 16 rows' K/V
        are scattered into the pool before attention runs, and the sampled
        next token is read from the last REAL row (padding rows write into
        the scratch block and are ignored)."""
        logits = self.model(
            entry["tokens"].unsqueeze(1),
            entry["positions"].unsqueeze(1),
            "decode",
            self.pool,
            [],
            last_only=True,
            decode_ctx=(entry["bt"], entry["lengths"], entry["slots"]),
            max_position=self.max_position,
        )
        last = logits[:, -1, :].index_select(0, entry["last_idx"])
        entry["out_token"].copy_(last.argmax(dim=-1))

    def get_suffix(self) -> dict:
        """Persistent graph for warm short-suffix prefill (suffix always in
        1..block_size when the radix cache holds every full block)."""
        entry = self.entries.get("suffix")
        if entry is not None:
            return entry

        n = self.pool.block_size
        device = self.device
        scratch_slots = self.scratch_block * n + torch.arange(n, device=device) % n
        entry = {
            "tokens": torch.zeros(n, dtype=torch.long, device=device),
            "positions": torch.zeros(n, dtype=torch.long, device=device),
            "lengths": torch.ones(n, dtype=torch.long, device=device),
            "slots": scratch_slots.clone(),
            "bt": torch.full((n, self.table_width), self.scratch_block, dtype=torch.long, device=device),
            "last_idx": torch.zeros(1, dtype=torch.long, device=device),
            "out_token": torch.zeros(1, dtype=torch.long, device=device),
        }

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._suffix_step(entry)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.mempool):
            self._suffix_step(entry)

        entry["graph"] = graph
        self.entries["suffix"] = entry
        return entry

    def run_suffix_prefill(self, suffix_ids: list[int], prefix_len: int, block_ids: list[int]) -> "torch.Tensor":
        """Seed the suffix-graph buffers from real state and replay. Returns
        the (1,) next-token tensor (caller must clone before reuse).
        Assumes prefix_len is block-aligned (radix guarantees it) so the
        whole suffix lands in a single freshly-reserved block."""
        entry = self.get_suffix()
        n = self.pool.block_size
        k = len(suffix_ids)
        device = self.device
        new_block = block_ids[prefix_len // n]

        tokens = torch.zeros(n, dtype=torch.long)
        tokens[:k] = torch.tensor(suffix_ids, dtype=torch.long)
        positions = torch.zeros(n, dtype=torch.long)
        positions[:k] = torch.arange(prefix_len, prefix_len + k)
        lengths = torch.ones(n, dtype=torch.long)
        lengths[:k] = torch.arange(prefix_len + 1, prefix_len + k + 1)
        slots = self.scratch_block * n + torch.arange(n, dtype=torch.long) % n
        slots[:k] = new_block * n + torch.arange(k, dtype=torch.long)

        entry["tokens"].copy_(tokens.to(device, non_blocking=True))
        entry["positions"].copy_(positions.to(device, non_blocking=True))
        entry["lengths"].copy_(lengths.to(device, non_blocking=True))
        entry["slots"].copy_(slots.to(device, non_blocking=True))
        entry["last_idx"].fill_(k - 1)
        nb = len(block_ids)
        bt_row = torch.tensor(block_ids, dtype=torch.long, device=device)
        entry["bt"][:k, :nb].copy_(bt_row.unsqueeze(0).expand(k, nb))
        entry["bt"][:k, nb:].fill_(self.scratch_block)

        entry["graph"].replay()
        return entry["out_token"]

    def get(self, batch: int, penalty: float = 0.0) -> dict:
        key = (batch, round(float(penalty), 4))
        entry = self.entries.get(key)
        if entry is not None:
            return entry

        vocab = self.model.config.vocab_size
        dtype = next(self.model.parameters()).dtype
        tokens = torch.zeros(batch, dtype=torch.long, device=self.device)
        lengths = torch.zeros(batch, dtype=torch.long, device=self.device)
        bt = torch.full((batch, self.table_width), self.scratch_block, dtype=torch.long, device=self.device)
        freq_mask = torch.zeros(batch, vocab, dtype=dtype, device=self.device) if penalty > 0.0 else None

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._step(tokens, lengths.clone(), bt, freq_mask, penalty)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        lengths.zero_()
        if freq_mask is not None:
            freq_mask.zero_()
        with torch.cuda.graph(graph, pool=self.mempool):
            self._step(tokens, lengths, bt, freq_mask, penalty)

        entry = {"graph": graph, "tokens": tokens, "lengths": lengths, "bt": bt, "freq_mask": freq_mask}
        self.entries[key] = entry
        return entry


def get_decode_graphs(model, pool: BlockPool, device) -> DecodeGraphSet | None:
    """Lazily attach a DecodeGraphSet to the pool (graphs bind to the pool's
    KV tensors, so their lifetime should match). Returns None off-CUDA."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    graphs = getattr(pool, "_decode_graphs", None)
    if graphs is None:
        graphs = DecodeGraphSet(model, pool, device)
        # Capture the warm-suffix prefill graph NOW, i.e. during the first
        # generate call on this pool (an engine's warmup call), rather than
        # lazily on the first warm prefill -- lazy capture lands mid-way
        # through the first measured repeat of the first warm request and
        # pollutes its latency (observed: one 31.5ms TTFT row among 7-10ms
        # rows, purely from capture cost).
        try:
            graphs.get_suffix()
        except Exception:
            pass
        pool._decode_graphs = graphs
    return graphs
