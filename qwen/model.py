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
    """Attention with a real paged KV cache, plus StreamingLLM-style sparsity:
    every query attends to (a) a fixed handful of "sink" tokens at the very
    start of the sequence (always kept, regardless of recency -- these carry
    a disproportionate share of attention mass in practice and dropping them
    causes the quality collapse plain sliding-window attention suffers from)
    plus (b) a recency window of the last `window_tokens` tokens. Both are
    rounded to whole blocks since our KV storage is already block-based.

    Prefill (mode="prefill"): a single fresh sequence (batch=1) is processed
    with causal SDPA over its own just-computed K/V, using an explicit
    sink+window mask so cached-prefix reuse (RadixAttention) composes
    correctly. Only the sink blocks and the windowed tail of any cached
    prefix are actually gathered (real memory/compute reduction on long
    cached prefixes); a fresh, uncached long prompt's own suffix is still
    one dense masked SDPA call (see commit message for why -- same
    reasoning as the sliding-window-attention branch).

    Decode (mode="decode"): one new token per active sequence in the batch.
    The new K/V are written into each sequence's current block, then
    attention is computed by `paged_attention_decode`, which reads every
    sequence's blocks directly from the shared pool via its block table --
    blocks are not gathered into one contiguous per-sequence tensor first
    (on CUDA; the non-CUDA fallback does gather, since SDPA requires it).
    The block table handed to the kernel is pre-filtered to only the sink
    blocks plus the last `window_blocks` blocks (see QwenModel.forward) --
    a non-contiguous block list, which the existing kernel already
    supports (that's the whole point of the paged design: a sequence's
    blocks need not be contiguous or exhaustive). No kernel changes needed.
    """

    def __init__(self, config: QwenConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.sm_scale = self.head_dim**-0.5
        self.window_tokens = config.streaming_window_tokens
        self.sink_blocks_cfg = config.streaming_sink_blocks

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

    def _gather_sink_window_prefix_kv(
        self, pool: BlockPool, table: BlockTable, prefix_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gathers only the sink blocks (first `sink_blocks_cfg` blocks of the
        cached prefix) plus the windowed tail (last `window_blocks` blocks),
        deduplicated for short prefixes. A cached prefix is always a whole
        number of blocks (prefix_len is block-aligned, guaranteed by
        generate.py), so every gathered block here is fully valid -- no
        partial-block trimming is needed (unlike the decode side, where the
        sequence's live tail block can be partial).

        Returns (k, v, col_abs): col_abs is the absolute token position of
        every gathered key, in the same order as k/v's token dimension --
        needed by the caller to build a sink+window-aware mask, since the
        gathered set is non-contiguous in general.
        """
        block_size = pool.block_size
        total_blocks = prefix_len // block_size
        sink_blocks = min(self.sink_blocks_cfg, total_blocks)
        window_blocks = self._window_blocks(pool)
        window_kept = min(total_blocks, window_blocks)
        window_start = total_blocks - window_kept
        overlap = max(0, sink_blocks - window_start)
        window_start = window_start + overlap
        window_kept = window_kept - overlap

        sink_ids = table.block_ids[:sink_blocks]
        window_ids = table.block_ids[window_start : window_start + window_kept] if window_kept > 0 else []
        ids = sink_ids + window_ids
        n = len(ids)
        device = pool.k_pool[self.layer_idx].device
        ids_t = torch.tensor(ids, dtype=torch.long, device=device)
        k = pool.k_pool[self.layer_idx][ids_t].reshape(n * block_size, -1, self.head_dim)
        v = pool.v_pool[self.layer_idx][ids_t].reshape(n * block_size, -1, self.head_dim)
        col_abs = torch.cat(
            [
                torch.arange(sink_blocks * block_size, device=device),
                torch.arange(window_start * block_size, (window_start + window_kept) * block_size, device=device),
            ]
        )
        return k, v, col_abs

    def _sink_window_mask(
        self,
        col_abs: torch.Tensor,
        suffix_len: int,
        prefix_len_abs: int,
        sink_tokens: int,
        dtype,
        device,
    ) -> torch.Tensor:
        """Additive bias: suffix query i (absolute position prefix_len_abs+i)
        may attend to key at absolute position col iff col <= prefix_len_abs+i
        (ordinary causal -- PyTorch's is_causal=True does NOT do this for
        rectangular (L != S) inputs, verified empirically) AND (col is one of
        the fixed sink positions [0, sink_tokens) OR col is within
        window_tokens of the query). col_abs gives the absolute position of
        every key column, letting the caller pass a non-contiguous gathered
        set (sink blocks ++ windowed prefix tail ++ suffix)."""
        row = torch.arange(suffix_len, device=device).unsqueeze(1)
        row_abs = prefix_len_abs + row
        col = col_abs.unsqueeze(0)
        causal = col <= row_abs
        in_window = col > (row_abs - self.window_tokens)
        is_sink = col < sink_tokens
        allowed = causal & (in_window | is_sink)
        mask = torch.zeros(suffix_len, col_abs.shape[0], dtype=dtype, device=device)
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
            sink_tokens = self.sink_blocks_cfg * pool.block_size
            if prefix_len > 0:
                start_block = prefix_len // pool.block_size
                self._write_prefill(pool, table, k_suffix, v_suffix, start_block=start_block)
                k_prefix, v_prefix, col_abs_prefix = self._gather_sink_window_prefix_kv(pool, table, prefix_len)
                k_total = torch.cat([k_prefix, k_suffix], dim=0).transpose(0, 1).unsqueeze(0)
                v_total = torch.cat([v_prefix, v_suffix], dim=0).transpose(0, 1).unsqueeze(0)
                k_attn = k_total.repeat_interleave(self.n_rep, dim=1)
                v_attn = v_total.repeat_interleave(self.n_rep, dim=1)
                col_abs = torch.cat(
                    [col_abs_prefix, torch.arange(prefix_len, prefix_len + seq_len, device=q.device)]
                )
                mask = self._sink_window_mask(col_abs, seq_len, prefix_len, sink_tokens, q.dtype, q.device)
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
            else:
                self._write_prefill(pool, table, k_suffix, v_suffix)
                k_attn = k.repeat_interleave(self.n_rep, dim=1)
                v_attn = v.repeat_interleave(self.n_rep, dim=1)
                col_abs = torch.arange(seq_len, device=q.device)
                mask = self._sink_window_mask(col_abs, seq_len, 0, sink_tokens, q.dtype, q.device)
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
            # StreamingLLM sparsity: keep only the sink blocks (always) plus
            # the last window_blocks blocks, and hand this non-contiguous
            # block list to the (unmodified) paged decode kernel. The kernel
            # only special-cases the LAST iterated block for partial-token
            # masking, so as long as our synthesized `seq_len` makes it
            # compute the right number of blocks (= len(kept_ids)) with the
            # true partial-fill count landing on that last position, every
            # other kept block (sink blocks, and all but the newest window
            # block) is correctly treated as fully valid -- true for both,
            # since sink blocks are never the sequence's live/current block
            # and only the newest window block can ever be partial.
            block_size = pool.block_size
            window_blocks = max(1, (self.config.streaming_window_tokens + block_size - 1) // block_size)
            sink_blocks_cfg = self.config.streaming_sink_blocks
            kept_ids_per_seq: list[list[int]] = []
            synth_lengths: list[int] = []
            for t in block_tables:
                total_blocks = len(t.block_ids)
                true_length = t.length + 1
                last_block_fill = true_length - (total_blocks - 1) * block_size

                sink_blocks = min(sink_blocks_cfg, total_blocks)
                window_kept = min(total_blocks, window_blocks)
                window_start = total_blocks - window_kept
                overlap = max(0, sink_blocks - window_start)
                window_start += overlap
                window_kept -= overlap

                kept_ids = t.block_ids[:sink_blocks] + (
                    t.block_ids[window_start : window_start + window_kept] if window_kept > 0 else []
                )
                kept_ids_per_seq.append(kept_ids)
                n_kept = len(kept_ids)
                synth_lengths.append((n_kept - 1) * block_size + last_block_fill)
            max_blocks = max(len(ids) for ids in kept_ids_per_seq)
            block_tables_tensor = torch.tensor(
                [ids + [0] * (max_blocks - len(ids)) for ids in kept_ids_per_seq],
                dtype=torch.long,
                device=x.device,
            )
            lengths_tensor = torch.tensor(synth_lengths, dtype=torch.long, device=x.device)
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
