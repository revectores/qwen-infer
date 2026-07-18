"""FlashAttention-style prefill: tiled, online-softmax attention that never
materializes the full (query_len, key_len) score matrix, and never expands
GQA's K/V heads via repeat_interleave before the matmul.

Replaces two things the SDPA-based prefill path used to need:
- an explicit (suffix_len, prefix_len+suffix_len) additive staircase mask
  tensor for the cached-prefix case (built once per prefill call, but still
  O(query_len * total_len) memory -- exactly what FlashAttention's tiling
  avoids), and
- repeat_interleave-ing K/V from n_kv_heads up to n_heads before the matmul,
  which duplicates memory n_rep times.

Both the plain-causal (no cached prefix) and cached-prefix ("staircase")
cases are the same kernel: plain causal is just prefix_len=0.

As with the paged decode kernel, a Triton implementation is used on CUDA;
a plain PyTorch reference (which does materialize the full score matrix) is
the correctness oracle and the non-CUDA/no-Triton fallback.
"""

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - triton not installed
    _TRITON_AVAILABLE = False


def _prefill_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    prefix_len: int,
    sm_scale: float,
    n_rep: int,
) -> torch.Tensor:
    """q: (n_heads, seq_len, head_dim); k, v: (n_kv_heads, total_len, head_dim)."""
    seq_len = q.shape[1]
    total_len = k.shape[1]
    k_rep = k.repeat_interleave(n_rep, dim=0).float()
    v_rep = v.repeat_interleave(n_rep, dim=0).float()

    scores = torch.einsum("hqd,hkd->hqk", q.float(), k_rep) * sm_scale
    row = torch.arange(seq_len, device=q.device).unsqueeze(1)
    col = torch.arange(total_len, device=q.device).unsqueeze(0)
    allowed = col <= (prefix_len + row)
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hqk,hkd->hqd", probs, v_rep)
    return out.to(q.dtype)


if _TRITON_AVAILABLE:

    @triton.jit
    def _flash_prefill_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        stride_qh,
        stride_qm,
        stride_kh,
        stride_kn,
        stride_vh,
        stride_vn,
        stride_oh,
        stride_om,
        seq_len,
        total_len,
        prefix_len,
        n_rep,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        head_idx = tl.program_id(1)
        kv_head_idx = head_idx // n_rep

        m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        d_offsets = tl.arange(0, HEAD_DIM)
        q_mask = m_offsets < seq_len

        q_ptrs = q_ptr + head_idx * stride_qh + m_offsets[:, None] * stride_qm + d_offsets[None, :]
        q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        hi = prefix_len + pid_m * BLOCK_M + BLOCK_M
        hi = tl.minimum(hi, total_len)

        for start_n in range(0, hi, BLOCK_N):
            n_offsets = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offsets < total_len

            k_ptrs = k_ptr + kv_head_idx * stride_kh + n_offsets[:, None] * stride_kn + d_offsets[None, :]
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)

            scores = tl.dot(q, tl.trans(k)) * sm_scale
            causal_allowed = n_offsets[None, :] <= (prefix_len + m_offsets[:, None])
            valid = causal_allowed & n_mask[None, :] & q_mask[:, None]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - new_max)
            p = tl.exp(scores - new_max[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_ptrs = v_ptr + kv_head_idx * stride_vh + n_offsets[:, None] * stride_vn + d_offsets[None, :]
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = new_max

        acc = acc / l_i[:, None]
        out_ptrs = out_ptr + head_idx * stride_oh + m_offsets[:, None] * stride_om + d_offsets[None, :]
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=q_mask[:, None])

    def _prefill_triton(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        prefix_len: int,
        sm_scale: float,
        n_rep: int,
    ) -> torch.Tensor:
        n_heads, seq_len, head_dim = q.shape
        total_len = k.shape[1]
        BLOCK_M = 64
        BLOCK_N = 64
        out = torch.empty_like(q)
        grid = (triton.cdiv(seq_len, BLOCK_M), n_heads)
        _flash_prefill_kernel[grid](
            q,
            k,
            v,
            out,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            out.stride(0),
            out.stride(1),
            seq_len,
            total_len,
            prefix_len,
            n_rep,
            sm_scale,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            HEAD_DIM=head_dim,
        )
        return out


def flash_attention_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    prefix_len: int,
    sm_scale: float,
    n_rep: int,
    force_reference: bool = False,
) -> torch.Tensor:
    if q.is_cuda and _TRITON_AVAILABLE and not force_reference:
        return _prefill_triton(q, k, v, prefix_len, sm_scale, n_rep)
    return _prefill_reference(q, k, v, prefix_len, sm_scale, n_rep)
