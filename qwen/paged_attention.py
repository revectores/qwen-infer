"""Decode-time attention that reads K/V directly from scattered, non-contiguous
blocks in a BlockPool via each sequence's block table -- no contiguous
per-sequence KV tensor is ever materialized. This is the part of
PagedAttention that a plain torch.nn.functional.scaled_dot_product_attention
call cannot do, since SDPA requires one contiguous (batch, heads, seq,
head_dim) tensor.

Two implementations are provided:
- `_decode_reference`: plain PyTorch, gathers blocks into a temporary
  contiguous tensor per sequence then does the attention math directly. This
  IS still "reading from scattered blocks" (the BlockPool/BlockTable data
  structures are real), it just materializes a contiguous copy to do the
  actual math, so it's the correctness oracle for the Triton kernel and the
  fallback on devices Triton doesn't support (Apple MPS).
- `_decode_triton`: a Triton kernel (CUDA only) that never materializes a
  contiguous KV tensor -- it streams over each sequence's blocks directly
  with online-softmax accumulation (the same trick FlashAttention uses),
  reading each block straight out of the pool by block id.
"""

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - triton not installed
    _TRITON_AVAILABLE = False


def _decode_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    n_rep: int,
    sm_scale: float,
    block_scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """q: (batch, n_heads, head_dim). Returns (batch, n_heads, head_dim).

    If `block_scores` (shape (num_physical_blocks,)) is given, accumulates
    each block's H2O importance score into it: the softmax probability mass
    assigned to that block this step, summed over every query head (a
    single shared score per physical block, since eviction removes a block
    for every head/kv-head at once -- there's no way to evict "for just one
    head" given our block-shared storage layout). This is a plain one-shot
    softmax (no online-softmax rescaling needed here, unlike the Triton
    kernel), and serves as the correctness oracle for that kernel's
    equivalent (rescaled, streaming) score accumulation.
    """
    batch, n_heads, head_dim = q.shape
    n_kv_heads = k_pool.shape[2]
    outputs = torch.empty_like(q)

    for i in range(batch):
        seq_len = int(seq_lens[i].item())
        num_blocks = (seq_len + block_size - 1) // block_size
        ids = block_tables[i, :num_blocks].to(torch.long)

        k = k_pool[ids].reshape(num_blocks * block_size, n_kv_heads, head_dim)[:seq_len]
        v = v_pool[ids].reshape(num_blocks * block_size, n_kv_heads, head_dim)[:seq_len]
        k = k.permute(1, 0, 2).repeat_interleave(n_rep, dim=0).float()  # (n_heads, seq_len, head_dim)
        v = v.permute(1, 0, 2).repeat_interleave(n_rep, dim=0).float()

        qi = q[i].float()  # (n_heads, head_dim)
        scores = torch.einsum("hd,hsd->hs", qi, k) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("hs,hsd->hd", probs, v)
        outputs[i] = out.to(q.dtype)

        if block_scores is not None:
            prob_sum = probs.sum(dim=0)  # sum over heads -> (seq_len,)
            padded = torch.zeros(num_blocks * block_size, device=probs.device, dtype=probs.dtype)
            padded[:seq_len] = prob_sum
            block_sums = padded.view(num_blocks, block_size).sum(dim=1)  # (num_blocks,)
            block_scores.index_add_(0, ids, block_sums.to(block_scores.dtype))

    return outputs


if _TRITON_AVAILABLE:

    @triton.jit
    def _paged_decode_kernel(
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        out_ptr,
        block_scores_ptr,
        stride_qb,
        stride_qh,
        stride_kb_block,
        stride_kb_token,
        stride_kb_head,
        stride_vb_block,
        stride_vb_token,
        stride_vb_head,
        stride_btb,
        stride_ob,
        stride_oh,
        n_rep,
        sm_scale,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        SCORE_BLOCKS: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        kv_head_idx = head_idx // n_rep

        seq_len = tl.load(seq_lens_ptr + batch_idx)
        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

        d_offsets = tl.arange(0, HEAD_DIM)
        q = tl.load(q_ptr + batch_idx * stride_qb + head_idx * stride_qh + d_offsets).to(tl.float32)

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        t_offsets = tl.arange(0, BLOCK_SIZE)

        # H2O importance-score bookkeeping: block_raw_scores[b] holds this
        # (batch, head)'s unnormalized probability mass assigned to logical
        # block b so far, kept in the SAME online-softmax rescaling as l_i/
        # acc (multiplied by the same `alpha` every iteration -- an earlier
        # block's raw mass has to be rescaled every time a new, larger max
        # is seen, exactly like l_i/acc already are). Normalizing by the
        # final l_i at the end (once the true softmax denominator is known)
        # gives each block's exact fraction of this query's total attention
        # mass, matching what a one-shot (non-online) softmax would give.
        # SCORE_BLOCKS is MAX_BLOCKS rounded up to a power of 2 (tl.arange
        # requires that); the loop itself still only ever runs MAX_BLOCKS
        # (real) iterations, so the extra padding lanes are simply never
        # written or read.
        block_range = tl.arange(0, SCORE_BLOCKS)
        block_raw_scores = tl.zeros([SCORE_BLOCKS], dtype=tl.float32)

        for b in range(0, MAX_BLOCKS):
            valid_block = b < num_blocks
            block_id = tl.load(block_tables_ptr + batch_idx * stride_btb + b, mask=valid_block, other=0)

            tok_mask = (t_offsets + b * BLOCK_SIZE) < seq_len

            k_ptrs = (
                k_pool_ptr
                + block_id * stride_kb_block
                + t_offsets[:, None] * stride_kb_token
                + kv_head_idx * stride_kb_head
                + d_offsets[None, :]
            )
            k = tl.load(k_ptrs, mask=(tok_mask & valid_block)[:, None], other=0.0).to(tl.float32)

            scores = tl.sum(q[None, :] * k, axis=1) * sm_scale
            scores = tl.where(tok_mask & valid_block, scores, float("-inf"))

            block_max = tl.max(scores, axis=0)
            new_max = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - new_max)
            p = tl.exp(scores - new_max)

            v_ptrs = (
                v_pool_ptr
                + block_id * stride_vb_block
                + t_offsets[:, None] * stride_vb_token
                + kv_head_idx * stride_vb_head
                + d_offsets[None, :]
            )
            v = tl.load(v_ptrs, mask=(tok_mask & valid_block)[:, None], other=0.0).to(tl.float32)

            p_sum = tl.sum(p, axis=0)
            block_raw_scores = block_raw_scores * alpha + tl.where(block_range == b, p_sum, 0.0)

            l_i = l_i * alpha + p_sum
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = new_max

        acc = acc / l_i
        tl.store(out_ptr + batch_idx * stride_ob + head_idx * stride_oh + d_offsets, acc.to(out_ptr.dtype.element_ty))

        # Scatter this query head's contribution into the persistent,
        # cross-layer, cross-head, cross-step running total for each
        # physical block -- every grid program (batch, head) that reads a
        # given physical block id adds to the same address, hence atomic.
        block_final_scores = block_raw_scores / l_i
        for b in range(0, MAX_BLOCKS):
            valid_block = b < num_blocks
            block_id = tl.load(block_tables_ptr + batch_idx * stride_btb + b, mask=valid_block, other=0)
            score_b = tl.sum(tl.where(block_range == b, block_final_scores, 0.0))
            tl.atomic_add(block_scores_ptr + block_id, score_b, mask=valid_block)

    def _decode_triton(
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        block_size: int,
        n_rep: int,
        sm_scale: float,
        block_scores: torch.Tensor,
    ) -> torch.Tensor:
        batch, n_heads, head_dim = q.shape
        max_blocks = block_tables.shape[1]
        out = torch.empty_like(q)

        grid = (batch, n_heads)
        _paged_decode_kernel[grid](
            q,
            k_pool,
            v_pool,
            block_tables,
            seq_lens,
            out,
            block_scores,
            q.stride(0),
            q.stride(1),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            v_pool.stride(0),
            v_pool.stride(1),
            v_pool.stride(2),
            block_tables.stride(0),
            out.stride(0),
            out.stride(1),
            n_rep,
            sm_scale,
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            MAX_BLOCKS=max_blocks,
            SCORE_BLOCKS=triton.next_power_of_2(max_blocks),
        )
        return out


def paged_attention_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    n_rep: int,
    sm_scale: float,
    block_scores: torch.Tensor,
    force_reference: bool = False,
) -> torch.Tensor:
    if q.is_cuda and _TRITON_AVAILABLE and not force_reference:
        return _decode_triton(q, k_pool, v_pool, block_tables, seq_lens, block_size, n_rep, sm_scale, block_scores)
    return _decode_reference(q, k_pool, v_pool, block_tables, seq_lens, block_size, n_rep, sm_scale, block_scores)
