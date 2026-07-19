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
) -> torch.Tensor:
    """q: (batch, n_heads, head_dim). Returns (batch, n_heads, head_dim)."""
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

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = new_max

        acc = acc / l_i
        tl.store(out_ptr + batch_idx * stride_ob + head_idx * stride_oh + d_offsets, acc.to(out_ptr.dtype.element_ty))

    def _decode_triton(
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        block_size: int,
        n_rep: int,
        sm_scale: float,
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
            # Tuned for RTX 2080 Ti (sm_75): each program's tile is a single
            # (16, 64) block, far too small to feed 4 warps -- one warp with
            # no pipelining stages measured 1.9x faster (geomean over
            # batch/seq shapes from 1x512 to 16x640; 484us -> 264us at
            # 1x5120) with unchanged numerics. Swept warps {1,2,4,8} x
            # stages {1,2,3} against the reference oracle before adoption.
            num_warps=1,
            num_stages=1,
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
    force_reference: bool = False,
) -> torch.Tensor:
    if q.is_cuda and _TRITON_AVAILABLE and not force_reference:
        return _decode_triton(q, k_pool, v_pool, block_tables, seq_lens, block_size, n_rep, sm_scale)
    return _decode_reference(q, k_pool, v_pool, block_tables, seq_lens, block_size, n_rep, sm_scale)
