import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak)
        b = tl.load(b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn)
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc.to(tl.float16))


M, N, K = 4096, 4096, 4096
a = torch.randn(M, K, dtype=torch.float16, device="cuda")
b = torch.randn(K, N, dtype=torch.float16, device="cuda")
c = torch.empty(M, N, dtype=torch.float16, device="cuda")

flops = 2 * M * N * K
peak = 107.6

configs = [
    (64, 64, 32, 4, 2),
    (64, 64, 64, 4, 2),
    (128, 128, 32, 8, 2),
    (128, 128, 32, 4, 1),
    (128, 64, 32, 4, 2),
    (32, 32, 32, 2, 1),
    (128, 128, 64, 8, 1),
]

for BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages in configs:
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    def run_triton():
        matmul_kernel[grid](
            a, b, c, M, N, K,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=num_warps, num_stages=num_stages,
        )

    try:
        ms = do_bench(run_triton, warmup=10, rep=30)
        tflops = flops / (ms / 1000) / 1e12
        print(f"BM={BLOCK_M:4d} BN={BLOCK_N:4d} BK={BLOCK_K:3d} warps={num_warps} stages={num_stages}  "
              f"{ms:9.4f} ms  {tflops:6.2f} TFLOPS ({tflops/peak*100:5.1f}% peak)")
    except Exception as e:
        print(f"BM={BLOCK_M:4d} BN={BLOCK_N:4d} BK={BLOCK_K:3d} warps={num_warps} stages={num_stages}  FAILED: {e}")

ms_torch = do_bench(lambda: torch.matmul(a, b), warmup=10, rep=30)
tflops_torch = flops / (ms_torch / 1000) / 1e12
print(f"\ntorch (cuBLAS): {ms_torch:.4f} ms  {tflops_torch:.2f} TFLOPS ({tflops_torch/peak*100:.1f}% of peak)")
