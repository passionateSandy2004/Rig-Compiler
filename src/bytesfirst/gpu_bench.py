"""[option b] Measure this GPU's compute rates with short Triton microbenchmarks (decode-like shapes).

  * tensor-core rate: each program keeps a [16 x 128] query-like tile and a [128 x 64] cache-like tile in
    registers and runs a dependent chain of tl.dot (acc = dot(a, b, acc)); many programs per SM hide the
    MMA latency. Measured for bf16 inputs and for fp32 inputs (Triton's default for fp32 tl.dot is TF32
    tensor cores, the same path the generated kernels use).
  * CUDA-core FMA rate: an fp32 multiply-add chain on [1024] vectors (used for score terms that cannot use
    tensor cores, e.g. a per-head cache read once per head).
Returns FLOP/s. Requires torch (for device buffers) and triton.
"""
import statistics
import torch
import triton
import triton.language as tl


@triton.jit
def _dot_chain(A, B, Out, ITERS: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    rm, rk, rn = tl.arange(0, BM), tl.arange(0, BK), tl.arange(0, BN)
    a = tl.load(A + pid * BM * BK + rm[:, None] * BK + rk[None, :])
    b = tl.load(B + pid * BK * BN + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros([BM, BN], tl.float32)
    for _ in range(ITERS):
        acc = tl.dot(a, b, acc)
    tl.store(Out + pid * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def _fma_chain(X, Out, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    x = tl.load(X + pid * BLOCK + r)
    y = x
    for _ in range(ITERS):
        y = y * 0.999 + x
    tl.store(Out + pid * BLOCK + r, y)


def _time(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / 1e3)
    return statistics.median(ts)


def dot_rate(dtype, sms, BM=16, BK=128, BN=64, ITERS=512):
    progs = sms * 32
    a = torch.randn(progs, BM, BK, device="cuda").to(dtype)
    b = (torch.randn(progs, BK, BN, device="cuda") * 0.01).to(dtype)
    o = torch.empty(progs, BM, BN, device="cuda")
    t = _time(lambda: _dot_chain[(progs,)](a, b, o, ITERS=ITERS, BM=BM, BK=BK, BN=BN))
    return 2.0 * BM * BK * BN * ITERS * progs / t


def fma_rate(sms, BLOCK=1024, ITERS=2048):
    progs = sms * 32
    x = torch.rand(progs * BLOCK, device="cuda")
    o = torch.empty_like(x)
    t = _time(lambda: _fma_chain[(progs,)](x, o, ITERS=ITERS, BLOCK=BLOCK))
    return 2.0 * BLOCK * ITERS * progs / t
