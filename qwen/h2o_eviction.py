"""H2O (Heavy-Hitter Oracle) style KV cache eviction: instead of a fixed
geometric pattern (sliding window, sink tokens, stride), evict whichever
block has received the least cumulative attention mass so far -- a
content-adaptive decision instead of a positional one.

Scope, deliberately: H2O here only ever evicts a sequence's own
decode-generated tail -- blocks appended by the per-token decode loop,
never the tree-attached prefix a RadixCache may have matched or inserted
(those are ref-counted and potentially shared with other sequences; this
module never touches an index below `tree_owned_blocks`, sidestepping any
interaction with radix_cache's own ref-counting/eviction entirely). H2O is
fundamentally a decode-time technique (its scores only accumulate during
decode -- see paged_attention.py), so there is nothing to evict from a
prefix that was only ever computed by a single dense prefill pass anyway.

Eviction never removes an entry from `table.block_ids` (that would break
BlockTable's length-indexed write/reserve bookkeeping, which assumes list
index i always holds tokens [i*block_size, (i+1)*block_size)). Instead an
evicted slot is overwritten with the sentinel -1: BlockTable's own
append-only growth logic never needs to reference an old slot by identity
(new writes always go at the current end, based on `length`), so a hole
in the middle is harmless there -- the paged decode kernel is simply
handed a block-id list with that entry filtered out before each step (see
QwenModel.forward), so the model never attends to an evicted block again.
No position renumbering is done for survivors (a known, accepted H2O
approximation -- the original paper's own implementation does the same).
"""

import torch

from .block_manager import BlockPool, BlockTable

EVICTED = -1


def maybe_evict(
    pool: BlockPool,
    table: BlockTable,
    tree_owned_blocks: int,
    budget_tokens: int,
    sink_blocks: int = 1,
) -> int:
    """Evicts the lowest H2O-scored block(s) from `table`'s private
    (non-tree-owned) tail once it holds more than `budget_tokens` worth of
    still-resident blocks. Always protects: every index < tree_owned_blocks
    (radix-tree-shared), the private tail's own first `sink_blocks` block(s)
    (matching H2O's own practice of always retaining some initial
    "heavy hitters" regardless of score), and the current live/last block
    (still being written this step). Returns the number of blocks evicted
    (0 or 1 in practice, since decode grows the tail by at most one block
    per step, but implemented as a loop for safety / repeated calls)."""
    block_size = pool.block_size
    budget_blocks = max(1, (budget_tokens + block_size - 1) // block_size)
    resident_private = sum(1 for bid in table.block_ids[tree_owned_blocks:] if bid != EVICTED)

    evicted = 0
    while resident_private > budget_blocks:
        candidate_start = tree_owned_blocks + sink_blocks
        candidate_end = len(table.block_ids) - 1  # exclude the current live block
        candidates = [i for i in range(candidate_start, candidate_end) if table.block_ids[i] != EVICTED]
        if not candidates:
            break

        device = pool.h2o_scores.device
        idx_t = torch.tensor([table.block_ids[i] for i in candidates], dtype=torch.long, device=device)
        scores = pool.h2o_scores[idx_t]
        worst = candidates[int(torch.argmin(scores).item())]

        pool.free([table.block_ids[worst]])
        table.block_ids[worst] = EVICTED
        resident_private -= 1
        evicted += 1

    return evicted
