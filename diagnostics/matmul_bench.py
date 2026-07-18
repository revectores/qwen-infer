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

BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 32
grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))


def run_triton():
    matmul_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=8, num_stages=3,
    )


def run_torch():
    return torch.matmul(a, b)


ms_triton = do_bench(run_triton, warmup=25, rep=100)
ms_torch = do_bench(run_torch, warmup=25, rep=100)

flops = 2 * M * N * K
tflops_triton = flops / (ms_triton / 1000) / 1e12
tflops_torch = flops / (ms_torch / 1000) / 1e12
peak = 107.6
print(f"Triton matmul:  {ms_triton:.4f} ms  {tflops_triton:.2f} TFLOPS ({tflops_triton/peak*100:.1f}% of peak)")
print(f"torch (cuBLAS): {ms_torch:.4f} ms  {tflops_torch:.2f} TFLOPS ({tflops_torch/peak*100:.1f}% of peak)")
