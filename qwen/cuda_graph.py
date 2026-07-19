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

    def _step(self, tokens: torch.Tensor, lengths: torch.Tensor, bt: torch.Tensor) -> None:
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
        tokens.copy_(logits[:, -1, :].argmax(dim=-1))
        lengths += 1

    def get(self, batch: int) -> dict:
        entry = self.entries.get(batch)
        if entry is not None:
            return entry

        tokens = torch.zeros(batch, dtype=torch.long, device=self.device)
        lengths = torch.zeros(batch, dtype=torch.long, device=self.device)
        bt = torch.full((batch, self.table_width), self.scratch_block, dtype=torch.long, device=self.device)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._step(tokens, lengths.clone(), bt)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        lengths.zero_()
        with torch.cuda.graph(graph, pool=self.mempool):
            self._step(tokens, lengths, bt)

        entry = {"graph": graph, "tokens": tokens, "lengths": lengths, "bt": bt}
        self.entries[batch] = entry
        return entry


def get_decode_graphs(model, pool: BlockPool, device) -> DecodeGraphSet | None:
    """Lazily attach a DecodeGraphSet to the pool (graphs bind to the pool's
    KV tensors, so their lifetime should match). Returns None off-CUDA."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    graphs = getattr(pool, "_decode_graphs", None)
    if graphs is None:
        graphs = DecodeGraphSet(model, pool, device)
        pool._decode_graphs = graphs
    return graphs
