import torch


class BlockPool:
    """Physical KV cache storage shared across every sequence and every layer.

    Memory is divided into fixed-size blocks. A block's physical index is
    independent of which sequence or logical position it holds -- sequences
    reference blocks via a BlockTable of physical ids, so a sequence's blocks
    need not be contiguous in the pool. This is what lets storage be grown
    one block at a time with zero copying of prior blocks (unlike a
    per-sequence contiguous buffer, which must be reallocated+copied whenever
    it runs out of room) and what lets multiple sequences reference the same
    physical block (reference-counted) for future prefix sharing.

    One pool is allocated per layer since each layer's K/V are independent
    data, but all layers share the same block-id space: block id `b` in
    layer L's pool and block id `b` in layer L+1's pool always belong to the
    same sequence's logical position, because allocation happens once per
    sequence (not once per layer) and the resulting ids are reused across
    every layer's pool.
    """

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        block_size: int,
        num_blocks: int,
        dtype: torch.dtype,
        device: str,
    ):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.device = device

        # (num_blocks, block_size, n_kv_heads, head_dim) per layer.
        self.k_pool = [
            torch.zeros(num_blocks, block_size, n_kv_heads, head_dim, dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.v_pool = [
            torch.zeros(num_blocks, block_size, n_kv_heads, head_dim, dtype=dtype, device=device)
            for _ in range(num_layers)
        ]

        self._free_blocks: list[int] = list(range(num_blocks))
        self._ref_counts: list[int] = [0] * num_blocks

        # H2O importance score per physical block: a running total of the
        # softmax probability mass (summed over every layer, head, and
        # decode step so far) that has ever been assigned to this block.
        # Only ever written to during decode (see paged_attention.py);
        # prefill doesn't touch it, matching H2O's scope as a decode-time
        # eviction technique. Zeroed whenever a block is (re)allocated, so a
        # freed-and-reused physical block never inherits a stale score from
        # whatever previously lived there.
        self.h2o_scores = torch.zeros(num_blocks, dtype=torch.float32, device=device)

    def allocate(self, n: int) -> list[int]:
        if len(self._free_blocks) < n:
            raise RuntimeError(
                f"Out of KV cache blocks: need {n}, have {len(self._free_blocks)} free "
                f"(pool size {self.num_blocks} blocks of {self.block_size} tokens each). "
                "Increase num_blocks or reduce batch size / context length."
            )
        allocated = [self._free_blocks.pop() for _ in range(n)]
        for block_id in allocated:
            self._ref_counts[block_id] = 1
        self.h2o_scores[torch.tensor(allocated, dtype=torch.long, device=self.h2o_scores.device)] = 0.0
        return allocated

    def free(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            self._ref_counts[block_id] -= 1
            if self._ref_counts[block_id] <= 0:
                self._free_blocks.append(block_id)

    def write(self, layer_idx: int, block_id: int, offset: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """k, v: (n_tokens, n_kv_heads, head_dim), written starting at `offset` within the block."""
        n = k.shape[0]
        self.k_pool[layer_idx][block_id, offset : offset + n] = k
        self.v_pool[layer_idx][block_id, offset : offset + n] = v

    def write_blocks(self, layer_idx: int, block_ids: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Vectorized write of whole blocks in one scatter op (used for prefill,
        where a sequence's freshly-allocated blocks can be filled all at once
        instead of one Python-level call per block).

        block_ids: (num_blocks,) int64 tensor of physical block ids, in the
        same order as the logical blocks in k/v.
        k, v: (num_blocks, block_size, n_kv_heads, head_dim)
        """
        self.k_pool[layer_idx][block_ids] = k
        self.v_pool[layer_idx][block_ids] = v

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)


class BlockTable:
    """Per-sequence bookkeeping: which physical blocks hold this sequence's KV cache.

    Layer-agnostic -- the same block ids are used to index every layer's
    pool, so one BlockTable per sequence covers all layers.
    """

    def __init__(self, block_size: int):
        self.block_size = block_size
        self.block_ids: list[int] = []
        self.length = 0

    def blocks_needed(self, n_new_tokens: int) -> int:
        current_capacity = len(self.block_ids) * self.block_size
        needed_capacity = self.length + n_new_tokens
        if needed_capacity <= current_capacity:
            return 0
        extra = needed_capacity - current_capacity
        return (extra + self.block_size - 1) // self.block_size

    def append_block_ids(self, new_block_ids: list[int]) -> None:
        self.block_ids.extend(new_block_ids)

    def reserve(self, pool: "BlockPool", n_new_tokens: int) -> list[int]:
        """Allocate whatever new blocks are needed to fit n_new_tokens more
        tokens (does not advance `length` -- caller does that after writing).
        Returns the newly allocated block ids, in append order."""
        needed = self.blocks_needed(n_new_tokens)
        if needed == 0:
            return []
        new_ids = pool.allocate(needed)
        self.append_block_ids(new_ids)
        return new_ids

    def write_slices(self, n_new_tokens: int) -> list[tuple[int, int, int]]:
        """Returns (block_id, offset_in_block, n_tokens) slices covering the
        next n_new_tokens tokens to be appended, in order."""
        slices = []
        remaining = n_new_tokens
        pos = self.length
        while remaining > 0:
            logical_block = pos // self.block_size
            offset = pos % self.block_size
            block_id = self.block_ids[logical_block]
            take = min(remaining, self.block_size - offset)
            slices.append((block_id, offset, take))
            pos += take
            remaining -= take
        return slices
