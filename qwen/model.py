import torch
import torch.nn as nn
import torch.nn.functional as F

from .block_manager import BlockPool, BlockTable
from .config import QwenConfig
from .paged_attention import paged_attention_decode


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (x.to(dtype)) * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin tables for RoPE and caches them per (seq_len, device, dtype)."""

    def __init__(self, head_dim: int, base: float, max_position_embeddings: int):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, positions: torch.Tensor, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: (batch, seq_len) int64
        inv_freq = self.inv_freq.to(device)
        freqs = torch.einsum("bs,d->bsd", positions.float(), inv_freq)  # (b, s, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (b, s, head_dim)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    # q, k: (batch, n_heads, seq, head_dim); cos/sin: (batch, seq, head_dim)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Attention(nn.Module):
    """Attention with a real paged KV cache, plus block-granular sliding-window
    sparsity: every query only attends to keys within the last
    `window_tokens` tokens (rounded up to whole blocks -- our KV storage is
    already block-based, so sparsity is expressed as "which blocks get
    read", never a partial block).

    Prefill (mode="prefill"): a single fresh sequence (batch=1) is processed
    with causal SDPA over its own just-computed K/V, using an explicit
    banded-causal mask so cached-prefix reuse (RadixAttention) and windowing
    compose correctly. Only the windowed tail of any cached prefix is
    actually gathered (real memory/compute reduction on long cached
    prefixes); a fresh, uncached long prompt's own suffix is still one dense
    masked SDPA call -- the mask makes the output correct/sparse-equivalent
    but does not reduce prefill FLOPs in that case (see commit message for
    why: pure-PyTorch chunking to skip masked regions was already found to
    be slower than one big masked SDPA call for our sequence lengths, in
    the flash-attention-pytorch experiment).

    Decode (mode="decode"): one new token per active sequence in the batch.
    The new K/V are written into each sequence's current block, then
    attention is computed by `paged_attention_decode`, which reads every
    sequence's blocks directly from the shared pool via its block table --
    blocks are not gathered into one contiguous per-sequence tensor first
    (on CUDA; the non-CUDA fallback does gather, since SDPA requires it).
    The block table handed to the kernel is pre-sliced to only the last
    `window_blocks` blocks (see QwenModel.forward), so the kernel's
    per-step cost is bounded regardless of how long the sequence has grown
    -- no kernel changes needed, since it already treats "whatever blocks
    it's given" as the whole sequence.
    """

    def __init__(self, config: QwenConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.sm_scale = self.head_dim**-0.5
        self.window_tokens = config.sliding_window_tokens

        self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)

    def _write_prefill(
        self, pool: BlockPool, table: BlockTable, k: torch.Tensor, v: torch.Tensor, start_block: int = 0
    ) -> None:
        # k, v: (seq_len, n_kv_heads, head_dim) for the NEW (uncached) suffix
        # only. start_block is how many of table.block_ids are already
        # occupied by a reused cached prefix (skip writing those).
        seq_len = k.shape[0]
        block_size = pool.block_size
        n_full = seq_len // block_size
        rem = seq_len % block_size
        if n_full > 0:
            ids = torch.tensor(table.block_ids[start_block : start_block + n_full], dtype=torch.long, device=k.device)
            k_blocks = k[: n_full * block_size].reshape(n_full, block_size, -1, self.head_dim)
            v_blocks = v[: n_full * block_size].reshape(n_full, block_size, -1, self.head_dim)
            pool.write_blocks(self.layer_idx, ids, k_blocks, v_blocks)
        if rem > 0:
            pool.write(
                self.layer_idx,
                table.block_ids[start_block + n_full],
                0,
                k[n_full * block_size :],
                v[n_full * block_size :],
            )

    def _window_blocks(self, pool: BlockPool) -> int:
        return max(1, (self.window_tokens + pool.block_size - 1) // pool.block_size)

    def _gather_prefix_kv(
        self, pool: BlockPool, table: BlockTable, prefix_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Gathers only the windowed tail of the cached prefix (block-aligned
        -- prefix_len is always a whole number of blocks, set by generate.py).
        Returns (k, v, col_abs_start, windowed_prefix_len): col_abs_start is
        the absolute token position the gathered slice begins at, needed by
        the caller to build a window-aware mask in absolute coordinates."""
        total_blocks = prefix_len // pool.block_size
        window_blocks = self._window_blocks(pool)
        n_kept = min(total_blocks, window_blocks)
        start_block = total_blocks - n_kept
        windowed_prefix_len = n_kept * pool.block_size
        ids = torch.tensor(
            table.block_ids[start_block:total_blocks], dtype=torch.long, device=pool.k_pool[self.layer_idx].device
        )
        k = pool.k_pool[self.layer_idx][ids].reshape(windowed_prefix_len, -1, self.head_dim)
        v = pool.v_pool[self.layer_idx][ids].reshape(windowed_prefix_len, -1, self.head_dim)
        return k, v, start_block * pool.block_size, windowed_prefix_len

    def _windowed_staircase_mask(
        self,
        col_abs_start: int,
        total_cols: int,
        suffix_len: int,
        prefix_len_abs: int,
        dtype,
        device,
    ) -> torch.Tensor:
        """Additive bias so suffix query i (absolute position prefix_len_abs+i)
        attends to keys at absolute position p iff p <= prefix_len_abs+i
        (ordinary causal, offset by an already-cached prefix -- PyTorch's
        is_causal=True does NOT do this for rectangular (L != S) inputs, it
        top-left-aligns instead, verified empirically) AND p >
        prefix_len_abs+i - window_tokens (the sliding-window band, in exact
        token units). col_abs_start lets the caller's key columns start at
        any absolute offset (e.g. a windowed/truncated prefix gather), so
        this reduces exactly to plain windowed-causal masking when
        col_abs_start=0, and to the original unwindowed staircase mask when
        window_tokens is larger than the whole sequence."""
        row = torch.arange(suffix_len, device=device).unsqueeze(1)
        col = torch.arange(total_cols, device=device).unsqueeze(0)
        row_abs = prefix_len_abs + row
        col_abs = col_abs_start + col
        allowed = (col_abs <= row_abs) & (col_abs > row_abs - self.window_tokens)
        mask = torch.zeros(suffix_len, total_cols, dtype=dtype, device=device)
        mask.masked_fill_(~allowed, float("-inf"))
        return mask

    def _write_decode(self, pool: BlockPool, tables: list[BlockTable], k: torch.Tensor, v: torch.Tensor) -> None:
        # k, v: (batch, n_kv_heads, 1, head_dim), one new token per sequence.
        for i, table in enumerate(tables):
            block_id, offset, _ = table.write_slices(1)[0]
            pool.write(self.layer_idx, block_id, offset, k[i].transpose(0, 1), v[i].transpose(0, 1))

    def forward(self, x, cos, sin, mode, pool: BlockPool, block_tables: list[BlockTable], decode_ctx=None, prefix_len: int = 0):
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if mode == "prefill":
            table = block_tables[0]
            k_suffix = k[0].transpose(0, 1)  # (seq_len, n_kv_heads, head_dim)
            v_suffix = v[0].transpose(0, 1)
            if prefix_len > 0:
                start_block = prefix_len // pool.block_size
                self._write_prefill(pool, table, k_suffix, v_suffix, start_block=start_block)
                k_prefix, v_prefix, col_abs_start, windowed_prefix_len = self._gather_prefix_kv(pool, table, prefix_len)
                k_total = torch.cat([k_prefix, k_suffix], dim=0).transpose(0, 1).unsqueeze(0)
                v_total = torch.cat([v_prefix, v_suffix], dim=0).transpose(0, 1).unsqueeze(0)
                k_attn = k_total.repeat_interleave(self.n_rep, dim=1)
                v_attn = v_total.repeat_interleave(self.n_rep, dim=1)
                mask = self._windowed_staircase_mask(
                    col_abs_start, windowed_prefix_len + seq_len, seq_len, prefix_len, q.dtype, q.device
                )
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
            else:
                self._write_prefill(pool, table, k_suffix, v_suffix)
                k_attn = k.repeat_interleave(self.n_rep, dim=1)
                v_attn = v.repeat_interleave(self.n_rep, dim=1)
                mask = self._windowed_staircase_mask(0, seq_len, seq_len, 0, q.dtype, q.device)
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        else:
            self._write_decode(pool, block_tables, k, v)
            block_tables_tensor, lengths_tensor = decode_ctx
            out = paged_attention_decode(
                q[:, :, 0, :],
                pool.k_pool[self.layer_idx],
                pool.v_pool[self.layer_idx],
                block_tables_tensor,
                lengths_tensor,
                pool.block_size,
                self.n_rep,
                self.sm_scale,
            )
            out = out.view(bsz, 1, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: QwenConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, cos, sin, mode, pool: BlockPool, block_tables: list[BlockTable], decode_ctx=None, prefix_len: int = 0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mode, pool, block_tables, decode_ctx, prefix_len)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class QwenModel(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta, config.max_position_embeddings)

    def forward(self, input_ids, positions, mode: str, pool: BlockPool, block_tables: list[BlockTable], prefix_len: int = 0):
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, x.device, x.dtype)

        decode_ctx = None
        if mode == "decode":
            # Sliding-window sparsity: slice each table down to only its last
            # `window_blocks` blocks before handing it to the (unmodified)
            # paged decode kernel -- the kernel treats "whatever blocks it's
            # given" as the whole sequence, so this slice IS the sparse
            # computation, with a per-step cost bounded by window_blocks
            # regardless of how long the sequence has actually grown.
            window_blocks = max(1, (self.config.sliding_window_tokens + pool.block_size - 1) // pool.block_size)
            kept_ids_per_seq: list[list[int]] = []
            windowed_lengths: list[int] = []
            for t in block_tables:
                total_blocks = len(t.block_ids)
                n_kept = min(total_blocks, window_blocks)
                skipped = total_blocks - n_kept
                kept_ids_per_seq.append(t.block_ids[-n_kept:] if n_kept > 0 else [])
                windowed_lengths.append((t.length + 1) - skipped * pool.block_size)
            max_blocks = max(len(ids) for ids in kept_ids_per_seq)
            block_tables_tensor = torch.tensor(
                [ids + [0] * (max_blocks - len(ids)) for ids in kept_ids_per_seq],
                dtype=torch.long,
                device=x.device,
            )
            lengths_tensor = torch.tensor(windowed_lengths, dtype=torch.long, device=x.device)
            decode_ctx = (block_tables_tensor, lengths_tensor)

        for layer in self.layers:
            x = layer(x, cos, sin, mode, pool, block_tables, decode_ctx, prefix_len)
        return self.norm(x)


class QwenForCausalLM(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.config = config
        self.model = QwenModel(config)
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids,
        positions,
        mode: str,
        pool: BlockPool,
        block_tables: list[BlockTable],
        last_only: bool = False,
        prefix_len: int = 0,
    ):
        hidden = self.model(input_ids, positions, mode, pool, block_tables, prefix_len)
        if last_only:
            hidden = hidden[:, -1:, :]
        if self.lm_head is None:
            logits = F.linear(hidden, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden)
        return logits

    def new_block_pool(self, num_blocks: int, block_size: int = 16, dtype: torch.dtype | None = None, device: str = "cpu") -> BlockPool:
        return BlockPool(
            num_layers=self.config.num_hidden_layers,
            n_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            block_size=block_size,
            num_blocks=num_blocks,
            dtype=dtype or next(self.parameters()).dtype,
            device=device,
        )
