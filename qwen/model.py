import torch
import torch.nn as nn
import torch.nn.functional as F

from .block_manager import BlockPool, BlockTable
from .config import QwenConfig
from .paged_attention import paged_attention_decode

# Whether F.scaled_dot_product_attention supports grouped-query attention
# natively (enable_gqa=True, torch >= 2.5 on most backends). When it does,
# prefill attention skips materializing the n_rep-times-expanded K/V
# (repeat_interleave copies the whole cached prefix 7x for Qwen2.5-0.5B --
# hundreds of MB of pure memory traffic on long prompts). Probed lazily on
# first use because support depends on backend, not just torch version.
_SDPA_GQA_OK: bool | None = None


def _sdpa_gqa(q, k, v, n_rep, **kwargs):
    global _SDPA_GQA_OK
    if n_rep == 1:
        return F.scaled_dot_product_attention(q, k, v, **kwargs)
    if _SDPA_GQA_OK is None:
        try:
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)
            _SDPA_GQA_OK = True
            return out
        except (TypeError, RuntimeError):
            _SDPA_GQA_OK = False
    if _SDPA_GQA_OK:
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)
    return F.scaled_dot_product_attention(
        q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), **kwargs
    )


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
    """Attention with a real paged KV cache.

    Prefill (mode="prefill"): a single fresh sequence (batch=1) is processed
    with ordinary causal SDPA over its own just-computed K/V, which are then
    written into the sequence's newly-allocated blocks in one vectorized
    scatter (plus one small write for a partial trailing block) -- not a
    Python loop per block.

    Decode (mode="decode"): one new token per active sequence in the batch.
    The new K/V are written into each sequence's current block, then
    attention is computed by `paged_attention_decode`, which reads every
    sequence's blocks directly from the shared pool via its block table --
    blocks are not gathered into one contiguous per-sequence tensor first
    (on CUDA; the non-CUDA fallback does gather, since SDPA requires it).
    """

    def __init__(self, config: QwenConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.sm_scale = self.head_dim**-0.5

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

    def _gather_prefix_kv(self, pool: BlockPool, table: BlockTable, prefix_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        num_blocks = prefix_len // pool.block_size
        ids = torch.tensor(table.block_ids[:num_blocks], dtype=torch.long, device=pool.k_pool[self.layer_idx].device)
        k = pool.k_pool[self.layer_idx][ids].reshape(prefix_len, -1, self.head_dim)  # (prefix_len, n_kv_heads, head_dim)
        v = pool.v_pool[self.layer_idx][ids].reshape(prefix_len, -1, self.head_dim)
        return k, v

    @staticmethod
    def _staircase_mask(prefix_len: int, suffix_len: int, dtype, device) -> torch.Tensor:
        """Additive bias so suffix query i (the (prefix_len+i)-th token
        overall) attends to keys [0, prefix_len+i] inclusive -- ordinary
        causal masking, just offset by an already-cached prefix. PyTorch's
        is_causal=True does NOT do this for rectangular (L != S) inputs (it
        top-left-aligns instead, verified empirically), so it's built
        explicitly here rather than relying on that flag."""
        total = prefix_len + suffix_len
        row = torch.arange(suffix_len, device=device).unsqueeze(1)
        col = torch.arange(total, device=device).unsqueeze(0)
        allowed = col <= (prefix_len + row)
        mask = torch.zeros(suffix_len, total, dtype=dtype, device=device)
        mask.masked_fill_(~allowed, float("-inf"))
        return mask

    def _write_decode(self, pool: BlockPool, tables: list[BlockTable], k: torch.Tensor, v: torch.Tensor) -> None:
        # k, v: (batch, n_kv_heads, 1, head_dim), one new token per sequence.
        for i, table in enumerate(tables):
            block_id, offset, _ = table.write_slices(1)[0]
            pool.write(self.layer_idx, block_id, offset, k[i].transpose(0, 1), v[i].transpose(0, 1))

    def _write_decode_slots(self, pool: BlockPool, slots: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Vectorized decode-step KV write: one scatter per pool instead of one
        Python-level write per sequence. `slots` is a (batch,) int64 tensor of
        flat token slots (block_id * block_size + offset) precomputed by the
        caller once for the whole decode run; k/v are (batch, n_kv_heads, 1,
        head_dim)."""
        flat_k = pool.k_pool[self.layer_idx].view(-1, pool.n_kv_heads, pool.head_dim)
        flat_v = pool.v_pool[self.layer_idx].view(-1, pool.n_kv_heads, pool.head_dim)
        flat_k.index_copy_(0, slots, k[:, :, 0, :])
        flat_v.index_copy_(0, slots, v[:, :, 0, :])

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
                k_prefix, v_prefix = self._gather_prefix_kv(pool, table, prefix_len)
                k_total = torch.cat([k_prefix, k_suffix], dim=0).transpose(0, 1).unsqueeze(0)
                v_total = torch.cat([v_prefix, v_suffix], dim=0).transpose(0, 1).unsqueeze(0)
                mask = self._staircase_mask(prefix_len, seq_len, q.dtype, q.device)
                out = _sdpa_gqa(q, k_total, v_total, self.n_rep, attn_mask=mask)
            else:
                self._write_prefill(pool, table, k_suffix, v_suffix)
                out = _sdpa_gqa(q, k, v, self.n_rep, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        else:
            block_tables_tensor, lengths_tensor, write_slots = decode_ctx
            if write_slots is not None:
                self._write_decode_slots(pool, write_slots, k, v)
            else:
                self._write_decode(pool, block_tables, k, v)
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

    def forward(self, input_ids, positions, mode: str, pool: BlockPool, block_tables: list[BlockTable], prefix_len: int = 0, decode_ctx=None):
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, x.device, x.dtype)

        if mode == "decode" and decode_ctx is None:
            max_blocks = max(len(t.block_ids) for t in block_tables)
            block_tables_tensor = torch.tensor(
                [t.block_ids + [0] * (max_blocks - len(t.block_ids)) for t in block_tables],
                dtype=torch.long,
                device=x.device,
            )
            lengths_tensor = torch.tensor([t.length + 1 for t in block_tables], dtype=torch.long, device=x.device)
            decode_ctx = (block_tables_tensor, lengths_tensor, None)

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
        decode_ctx=None,
    ):
        hidden = self.model(input_ids, positions, mode, pool, block_tables, prefix_len, decode_ctx)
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
