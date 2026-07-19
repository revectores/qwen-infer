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
    """RoPE cos/sin served from a cached table indexed by position, instead
    of recomputing einsum+cos+sin on every forward call (that recompute is
    three extra kernels per model call, and decode calls it every step).

    `max_position` lets the caller pass an already-known Python int upper
    bound so the cache check never needs positions.max() (a GPU sync). The
    table doubles in size on demand and, once built, indexing it is a single
    gather -- which also makes it safe to use inside a CUDA graph as long as
    the table is pre-grown to its final size before capture."""

    def __init__(self, head_dim: int, base: float, max_position_embeddings: int):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings
        self._cache_len = 0
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None

    def _ensure_cache(self, needed: int, device, dtype) -> None:
        if (
            self._cos_cache is not None
            and self._cache_len >= needed
            and self._cos_cache.device.type == torch.device(device).type
            and self._cos_cache.dtype == dtype
        ):
            return
        new_len = max(needed, self._cache_len * 2, 4096)
        t = torch.arange(new_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos_cache = emb.cos().to(dtype)
        self._sin_cache = emb.sin().to(dtype)
        self._cache_len = new_len

    def forward(
        self, positions: torch.Tensor, device, dtype, max_position: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: (batch, seq_len) int64
        if max_position is None:
            max_position = int(positions.max().item()) + 1
        self._ensure_cache(max_position, device, dtype)
        return self._cos_cache[positions], self._sin_cache[positions]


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
        self._qkv_w: torch.Tensor | None = None
        self._qkv_b: torch.Tensor | None = None

    def fuse_inference(self) -> None:
        # One GEMM for Q, K and V instead of three. Weights are read-only at
        # inference time, so concatenating them is safe, and each output
        # element is still the same dot product against the same weight row
        # -- verified to leave greedy generation byte-identical.
        self._qkv_w = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0).contiguous()
        self._qkv_b = torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias], dim=0).contiguous()

    def _write_prefill(
        self, pool: BlockPool, table: BlockTable, k: torch.Tensor, v: torch.Tensor, start_block: int = 0, write_ids=None
    ) -> None:
        # k, v: (seq_len, n_kv_heads, head_dim) for the NEW (uncached) suffix
        # only. start_block is how many of table.block_ids are already
        # occupied by a reused cached prefix (skip writing those).
        # write_ids: optional pre-built GPU tensor of the full-block ids,
        # shared across all layers so it's built once per forward, not 24x.
        seq_len = k.shape[0]
        block_size = pool.block_size
        n_full = seq_len // block_size
        rem = seq_len % block_size
        if n_full > 0:
            ids = write_ids
            if ids is None:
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

    def _gather_prefix_kv(self, pool: BlockPool, table: BlockTable, prefix_len: int, ids=None) -> tuple[torch.Tensor, torch.Tensor]:
        if ids is None:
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

    def forward(self, x, cos, sin, mode, pool: BlockPool, block_tables: list[BlockTable], decode_ctx=None, prefix_len: int = 0, prefill_ctx=None):
        bsz, seq_len, _ = x.shape

        if self._qkv_w is not None:
            qkv = F.linear(x, self._qkv_w, self._qkv_b)
            q_dim = self.n_heads * self.head_dim
            kv_dim = self.n_kv_heads * self.head_dim
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        else:
            q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if mode == "prefill":
            table = block_tables[0]
            write_ids = prefix_ids = mask = None
            k_prefix_all = v_prefix_all = grouped_mask = None
            if prefill_ctx is not None:
                write_ids, prefix_ids, mask, k_prefix_all, v_prefix_all, grouped_mask = prefill_ctx
            k_suffix = k[0].transpose(0, 1)  # (seq_len, n_kv_heads, head_dim)
            v_suffix = v[0].transpose(0, 1)
            # NOTE: K/V are expanded with repeat_interleave rather than
            # SDPA's enable_gqa=True: on sm_75 (no flash-attention backend)
            # enable_gqa falls back to the math backend, which is slower
            # than the explicit expansion (measured on the 2080 Ti).
            if prefix_len > 0:
                start_block = prefix_len // pool.block_size
                self._write_prefill(pool, table, k_suffix, v_suffix, start_block=start_block, write_ids=write_ids)
                if k_prefix_all is not None:
                    k_prefix, v_prefix = k_prefix_all[self.layer_idx], v_prefix_all[self.layer_idx]
                else:
                    k_prefix, v_prefix = self._gather_prefix_kv(pool, table, prefix_len, ids=prefix_ids)
                k_total = torch.cat([k_prefix, k_suffix], dim=0).transpose(0, 1).unsqueeze(0)
                v_total = torch.cat([v_prefix, v_suffix], dim=0).transpose(0, 1).unsqueeze(0)
                if mask is None:
                    mask = self._staircase_mask(prefix_len, seq_len, q.dtype, q.device)
                if grouped_mask is not None:
                    # Query-grouped GQA: q (1, H, L, d) -> (1, KV, n_rep*L, d)
                    # rowwise-tiled mask; K/V stay at KV heads, no expansion.
                    q_g = q.reshape(bsz, self.n_kv_heads, self.n_rep * seq_len, self.head_dim)
                    out_g = F.scaled_dot_product_attention(q_g, k_total, v_total, attn_mask=grouped_mask)
                    out = out_g.reshape(bsz, self.n_heads, seq_len, self.head_dim)
                else:
                    k_attn = k_total.repeat_interleave(self.n_rep, dim=1)
                    v_attn = v_total.repeat_interleave(self.n_rep, dim=1)
                    out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
            else:
                self._write_prefill(pool, table, k_suffix, v_suffix, write_ids=write_ids)
                k_attn = k.repeat_interleave(self.n_rep, dim=1)
                v_attn = v.repeat_interleave(self.n_rep, dim=1)
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)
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
        self.intermediate_size = config.intermediate_size
        self._gate_up_w: torch.Tensor | None = None

    def fuse_inference(self) -> None:
        # gate and up projections read the same input: one concatenated GEMM.
        self._gate_up_w = torch.cat([self.gate_proj.weight, self.up_proj.weight], dim=0).contiguous()

    def forward(self, x):
        if self._gate_up_w is not None:
            gate_up = F.linear(x, self._gate_up_w)
            gate, up = gate_up.split([self.intermediate_size, self.intermediate_size], dim=-1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: QwenConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, cos, sin, mode, pool: BlockPool, block_tables: list[BlockTable], decode_ctx=None, prefix_len: int = 0, prefill_ctx=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mode, pool, block_tables, decode_ctx, prefix_len, prefill_ctx)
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

    def forward(self, input_ids, positions, mode: str, pool: BlockPool, block_tables: list[BlockTable], prefix_len: int = 0, decode_ctx=None, max_position=None):
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, x.device, x.dtype, max_position=max_position)

        if mode == "decode" and decode_ctx is None:
            max_blocks = max(len(t.block_ids) for t in block_tables)
            block_tables_tensor = torch.tensor(
                [t.block_ids + [0] * (max_blocks - len(t.block_ids)) for t in block_tables],
                dtype=torch.long,
                device=x.device,
            )
            lengths_tensor = torch.tensor([t.length + 1 for t in block_tables], dtype=torch.long, device=x.device)
            decode_ctx = (block_tables_tensor, lengths_tensor, None)

        prefill_ctx = None
        if mode == "prefill":
            # Hoist per-layer tensor construction (block-id tensors and the
            # staircase attention mask) out of the 24-layer loop: every layer
            # needs exactly the same ones, so build them once here.
            table = block_tables[0]
            seq_len = input_ids.shape[1]
            bs_ = pool.block_size
            start_block = prefix_len // bs_
            n_full = seq_len // bs_
            write_ids = None
            if n_full > 0:
                write_ids = torch.tensor(
                    table.block_ids[start_block : start_block + n_full], dtype=torch.long, device=x.device
                )
            prefix_ids = mask = None
            k_prefix_all = v_prefix_all = grouped_mask = None
            if prefix_len > 0:
                prefix_ids = torch.tensor(table.block_ids[:start_block], dtype=torch.long, device=x.device)
                mask = Attention._staircase_mask(prefix_len, seq_len, x.dtype, x.device)
                # Gather the cached prefix K/V for ALL layers in one indexed
                # read each (the pool is one (L, blocks, ...) tensor), instead
                # of 2 gathers per layer inside the layer loop.
                hd = self.config.head_dim
                k_prefix_all = pool.k_all[:, prefix_ids].reshape(len(self.layers), prefix_len, -1, hd)
                v_prefix_all = pool.v_all[:, prefix_ids].reshape(len(self.layers), prefix_len, -1, hd)
                n_rep = self.config.num_attention_heads // self.config.num_key_value_heads
                if n_rep > 1 and seq_len <= 64:
                    # Short-suffix (warm cached-prefix) attention runs in
                    # query-grouped GQA form: the n_rep q-heads of each kv
                    # head are stacked into the query-length dim, so K/V are
                    # never expanded n_rep-fold. The mask just tiles row-wise
                    # (row r*seq_len + t is query head r, token t). Bounded
                    # to small suffixes because the tiled mask is n_rep times
                    # taller.
                    grouped_mask = mask.repeat(n_rep, 1)
            prefill_ctx = (write_ids, prefix_ids, mask, k_prefix_all, v_prefix_all, grouped_mask)

        for layer in self.layers:
            x = layer(x, cos, sin, mode, pool, block_tables, decode_ctx, prefix_len, prefill_ctx)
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
        max_position=None,
    ):
        hidden = self.model(input_ids, positions, mode, pool, block_tables, prefix_len, decode_ctx, max_position)
        if last_only:
            hidden = hidden[:, -1:, :]
        if self.lm_head is None:
            logits = F.linear(hidden, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden)
        return logits

    def fuse_inference(self) -> None:
        """Concatenate per-layer Q/K/V and gate/up projection weights so each
        attention block runs one QKV GEMM instead of three and each MLP runs
        one gate-up GEMM instead of two. Inference-only (weights frozen)."""
        for layer in self.model.layers:
            layer.self_attn.fuse_inference()
            layer.mlp.fuse_inference()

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
