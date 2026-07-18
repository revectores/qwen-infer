import torch
from triton.testing import do_bench

from qwen.block_manager import BlockPool
from qwen.paged_attention import _decode_reference, _decode_triton

torch.manual_seed(0)
n_heads, n_kv_heads, head_dim = 14, 2, 64
n_rep = n_heads // n_kv_heads
block_size = 16
sm_scale = head_dim ** -0.5
device = "cuda"
dtype = torch.float16

for batch, seq_len in [(1, 250), (4, 250), (1, 4000), (4, 4000)]:
    num_blocks_per_seq = (seq_len + block_size - 1) // block_size
    num_blocks = num_blocks_per_seq * batch + 8
    pool = BlockPool(1, n_kv_heads, head_dim, block_size, num_blocks, dtype, device)

    block_tables = []
    for _ in range(batch):
        ids = pool.allocate(num_blocks_per_seq)
        k = torch.randn(seq_len, n_kv_heads, head_dim, dtype=dtype, device=device)
        v = torch.randn(seq_len, n_kv_heads, head_dim, dtype=dtype, device=device)
        n_full = seq_len // block_size
        rem = seq_len % block_size
        ids_t = torch.tensor(ids, dtype=torch.long, device=device)
        if n_full > 0:
            pool.write_blocks(0, ids_t[:n_full], k[: n_full * block_size].reshape(n_full, block_size, n_kv_heads, head_dim), v[: n_full * block_size].reshape(n_full, block_size, n_kv_heads, head_dim))
        if rem > 0:
            pool.write(0, ids[n_full], 0, k[n_full * block_size :], v[n_full * block_size :])
        block_tables.append(ids)

    q = torch.randn(batch, n_heads, head_dim, dtype=dtype, device=device)
    block_tables_t = torch.tensor(block_tables, dtype=torch.long, device=device)
    seq_lens_t = torch.full((batch,), seq_len, dtype=torch.long, device=device)

    ms_ref = do_bench(lambda: _decode_reference(q, pool.k_pool[0], pool.v_pool[0], block_tables_t, seq_lens_t, block_size, n_rep, sm_scale), warmup=25, rep=100)
    ms_tri = do_bench(lambda: _decode_triton(q, pool.k_pool[0], pool.v_pool[0], block_tables_t, seq_lens_t, block_size, n_rep, sm_scale), warmup=25, rep=100)
    print(f"batch={batch:2d} seq_len={seq_len:5d}  reference={ms_ref:.4f}ms  triton={ms_tri:.4f}ms  ratio={ms_tri/ms_ref:.2f}x")
