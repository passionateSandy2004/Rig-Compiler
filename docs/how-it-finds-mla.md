# How the compiler plans MLA attention (DeepSeek-V2-Lite walkthrough)

DeepSeek-V2 uses **Multi-head Latent Attention (MLA)**, designed by DeepSeek. Every past token is stored as one
small latent vector, and each head's keys and values are computed from it with up-projection matrices. Serving
engines (SGLang v0.3 in [Sep 2024](https://lmsys.org/blog/2024-09-04-sglang-v0-3/), vLLM
[v0.7.1](https://github.com/vllm-project/vllm/releases/tag/v0.7.1) in Feb 2025) added hand-written MLA support.
That support uses these optimisations:

1. **Cache the latent, not the per-head K/V.**
2. **Absorb** the key up-projection `W_UK` into the query, so keys are never rebuilt.
3. **Hoist** the value up-projection `W_UV` out of the sum over tokens, and apply it once to the output.
4. Keep the **RoPE part** of the key as its own small cache, because rotation blocks absorption.
5. Use **one tile load for all heads**, and reuse the latent tile as the value tile.

Measured on an RTX 3050 Laptop GPU (4 GB), bf16, attention only, one layer, same cache contents (see
[RESULTS.md](../RESULTS.md), section 5). Single runs vary; treat ratios as ±30%.

| 1 sequence | generated kernel | vLLM MLA path | per-head K/V path |
|---|---|---|---|
| 4k tokens | 57.0 µs | 169.3 µs | 403.8 µs |
| 32k tokens | 302.6 µs | 443.9 µs | 2982.5 µs |

The compiler has no MLA-specific code: no file mentions MLA or DeepSeek in its planning or code generation. It
arrives at all five from generic rules, applied to the model's own `transformers` attention code. This page
follows one real run, step by step:

```bash
aiec fetch deepseek_v2_lite
aiec compile configs_hub/deepseek_v2_lite.json --explain --lengths 4096,32768
```

The full output is in [deepseek_v2_lite_explain.txt](deepseek_v2_lite_explain.txt). The generated package is in
[examples/deepseek_v2_lite/](../examples/deepseek_v2_lite/). The config is the official one at a pinned revision
(`deepseek-ai/DeepSeek-V2-Lite @ 604d5664`), the weights are random, and the GPU is an RTX 3050 Laptop (4 GB).

> The same rules produce the GQA plans for Qwen and Llama-style models, and the soft-cap and sink variants. The
> scope is listed at the end.

---

## Step 1: trace the model's own code

The front end builds one `DeepseekV2Attention` layer from the config, runs one decode step on probe inputs, and
records every torch op (51 here). It is told nothing about what the ops mean. Compressed, with the probe's 5 tokens:

| ops | what the code does | shape |
|---|---|---|
| 0–3 | `q_proj`, then split each head's query into a 128 "nope" part and a 64 "rope" part | 1×16×5×(128+64) |
| 4–5 | `kv_a_proj_with_mqa`: down-project h_j to **576 = 512 latent + 64 rope key** | 1×5×576 → 512, 64 |
| 6–13 | `kv_a_layernorm` (RMSNorm) on the 512 latent | 1×5×512 |
| 14–17 | `kv_b_proj`: **up-project** the latent to per-head k_nope (128) and v (128) | 1×5×4096 → 16×(128+128) |
| 18–36 | RoPE on the rope parts (complex multiply), then expand the 64 rope key to all 16 heads | 1×16×5×64 |
| 37–38 | concatenate into full 192-wide q and k | 1×16×5×192 |
| 39–45 | score matmul, scale, softmax, value matmul | 1×16×5×5, 1×16×5×128 |
| 50 | `o_proj` | 1×5×2048 |

## Step 2: the IR, per-past-token tensors and how heads read them

From the trace, the front end derives every tensor that is computed **for each past token j**, and expresses it as
a chain of matrices applied to its parent. `[j]` marks a factor that depends on the token position (here, the RoPE
rotation). It cannot be precomputed once for all tokens.

```
kv_b_proj                 2048/token = W_kv_b_proj_0(128x512)    @ kv_a_layernorm_nonlinear   [16 slices, 1 head each]   <- k_nope
kv_a_layernorm_nonlinear   512/token = (input)                                                 [all heads share one copy] <- latent c
kv_a_proj_with_mqa          64/token = W_kv_a_proj(64x2048)      @ hidden_in                   [all heads share one copy] <- rope key, unrotated
hidden_in                 2048/token = (input)                                                 [all heads share one copy] <- h_j
kv_a_proj_with_mqa_pos      64/token = P_pos[j](64x64)           @ kv_a_proj_with_mqa          [all heads share one copy] <- rope key, rotated
kv_b_proj_2               2048/token = W_kv_b_proj_2(128x512)    @ kv_a_layernorm_nonlinear   [16 slices, 1 head each]   <- v
score(head h) = q_nope_h(1x128) . kv_b_proj  +  q_rope_h(1x64) . kv_a_proj_with_mqa_pos
value(head h) = kv_b_proj_2
```

The RMSNorm is non-linear, so the latent after it becomes a new "input" boundary: nothing can be factored through
it. The names are the module names from the model's code. The right-hand labels are added here for reading; the
compiler never sees them.

## Step 3: try every possible cache

The planner tries **every subset** of the 6 nodes (63 sets). It keeps a set only if every score and value can be
computed from it, and ranks the survivors by a roofline time per layer at 32k tokens:
`max(bytes / bandwidth, flops / compute)`.

```
35 valid, 28 invalid
rank  cached per token                                   B/token  MB/step  GFLOP  time us
   1  latent(512) + rope_rotated(64)                        1152     41.9   1.15   15.46  <= WINNER
   2  latent(512) + rope_unrotated(64)                      1152     41.9   5.44   15.46
   3  latent + both rope keys                               1280     46.1   1.15   17.00
   4  latent + rope_rotated + k_nope (or v)                 5248    174.1   0.74   64.15
  13  rope_rotated + k_nope + v        (per-head K/V)       8320    272.6   0.34  100.47
  35  hidden_in + latent                                    5120    172.2 142.88  335.97
```

Some invalid sets, with the reason the planner gives:

```
kv_b_proj alone            -> cannot produce rope key, v (value)
latent alone               -> cannot produce rope_rotated      (RoPE input is not derived from the latent)
k_nope + latent            -> cannot produce rope_rotated
rope_unrotated alone       -> cannot produce k_nope, v
```

**What it found:** caching the 512-wide latent plus the 64-wide rotated rope key costs 1152 bytes per token per
layer. That is DeepSeek's MLA cache. The best plan that stores per-head keys and values (the "standard" layout)
needs 8320 B/token, **7.2× more**. The `transformers` module itself caches full 192-wide k and 128-wide v per
head, 10240 B/token, which is 8.9× more.

Ranks 1 and 2 tie on bytes. The tie is broken by flops, which leads to Step 4.

## Step 4: reassociation, or why the query absorbs W_UK

Each score term is a chain of matrix products. Dynamic programming chooses the bracketing, and **any product that
touches a `[j]` factor costs n times** (n = number of tokens), because it must be done for every past token.
For head 0's nope term:

```
((q_nope @ W_kv_b_proj_0) @ cache[j])      33.7 MFLOP   <= chosen    query absorbs W_UK once per step
(q_nope @ (W_kv_b_proj_0 @ cache[j]))    4303.4 MFLOP               rebuilds every past key (128x more)
```

This is **weight absorption**. `q·W_UK` is a 1×512 vector computed once per step, and the kernel dots it with the
cached latent directly. The per-head key is never built.

**Why the RoPE part keeps its own cache.** With the unrotated rope key cached (rank 2), the score term becomes
`q_rope @ (P_pos[j] @ cache[j])`. The position-dependent rotation `P_pos[j]` sits between the query and the cache.
It differs for every token, so nothing can be folded past it, and the rotation is redone for every token:
5.44 GFLOP vs 1.15. Caching the *rotated* key removes `P_pos[j]` from the chain, giving `q_rope @ cache[j]` at
4.2 MFLOP. This is the same "decoupled RoPE" layout DeepSeek designed for. The compiler reaches it from the cost table alone.

## Step 5: linearity, or why W_UV moves out of the sum

The value of head h is `sum_j p_j · (W_UV @ c_j)`. `W_UV` does not depend on j, and a weighted sum commutes with
a matrix on its left, so the planner rewrites it as `W_UV @ (sum_j p_j · c_j)`:

```
inside the sum :  4303.4 MFLOP   (apply W_UV to every past token)
hoisted out    :    33.7 MFLOP   (sum the 512-wide latent rows, apply W_UV once)
```

So the value the kernel sums over is **the latent itself**, the same tile it already loaded for the scores.

## Step 6: kernel spec

```
- 1 head group(s) of 16: one cache tile load serves every head in a group
- value tile is the score tile 'kv_a_layernorm_nonlinear' already in registers: loaded once, used twice
query prep  (once per step, outside the kernel): Q0 = 16x512 (q_nope @ W_UK, absorbed), Q1 = 16x64 (rotated q_rope)
kernel reads per token: latent(512) + rope_rotated(64)
output prep (once per step): W_UV applied to the 512-wide kernel output per head
```

All 16 heads read the same two caches, so one program serves all 16 heads from a single tile load. In attention
terms this is MQA at 576 wide. The value path needs no extra memory read.

## Step 7: the generated Triton (key lines)

From [examples/deepseek_v2_lite/deepseek_v2_lite.py](../examples/deepseek_v2_lite/deepseek_v2_lite.py):

```python
q0 = tl.load(Q0 + offs_h[:, None] * W0 + d0[None, :], ...)   # 16 absorbed queries (16x512), loaded once per program
q1 = tl.load(Q1 + offs_h[:, None] * W1 + d1[None, :], ...)   # 16 rotated rope queries (16x64)
for t in range(start, end, BLOCK_N):                          # this split's share of the past tokens
    c0 = tl.load(C0 + (g * n_tokens + offs_n[:, None]) * W0 + d0[None, :], ...)  # latent tile: BLOCK_N x 512
    c1 = tl.load(C1 + (g * n_tokens + offs_n[:, None]) * W1 + d1[None, :], ...)  # rope-key tile: BLOCK_N x 64
    s = (tl.dot(q0, tl.trans(c0)) + tl.dot(q1, tl.trans(c1))) * sm_scale        # 16 heads' scores: two tensor-core dots
    m_new = tl.maximum(m_i, tl.max(s, 1))                     # online softmax: running max
    alpha = tl.exp(m_i - m_new)                               #   rescale factor for what is accumulated so far
    p = tl.exp(s - m_new[:, None])                            #   probabilities for this tile
    # value tile = score tile c0, already loaded: no second read from memory
    acc = acc * alpha[:, None] + tl.dot(p.to(c0.dtype), c0)   # p x latent (16x512): the hoisted value sum
tl.store(MidO + o_ptr, acc, ...)                              # partial result of this split (+ max, sum for merging)
# combine kernel:
out = tl.sum(o * wgt[:, None], 0) / tl.sum(l * wgt, 0)        # merge splits with log-sum-exp weights
```

The output prep then applies `W_UV` (128×512 per head) to `out`. This loop has the same structure as vLLM's
hand-written MLA decode kernel: latent and rope tiles, two dots, latent reused as V, split-K with an LSE merge.
The difference is that this one was generated from the plan above.

## Step 8: tiles, correctness, speed on this GPU

**Tile choice.** The tile search scores candidates with a time model of this GPU (measured 166 GB/s, tensor-core
rate, registers, shared memory), then times the top candidates. bf16 pick: `HB=16 heads, BLOCK_N=16, SPLITS=32,
8 warps, 2 stages`, about 37 KB of shared memory. 32 splits put 2 programs on each of the 16 SMs.

**Correctness.** One decode step is compared with the real `transformers` `DeepseekV2Attention` module, not with
our own reference. The limits are fp32 5e-3 and bf16 2e-2:

| | 200 tokens | 2048 tokens |
|---|---|---|
| fp32 | 1.40e-3 | 1.37e-3 |
| bf16 | 3.74e-3 | 2.60e-3 |

**PASS.**

**Speed** (one layer's attention decode, bf16, batch 1; two runs each):

| context | generated kernel | naive PyTorch path (expanded K/V) | library module step |
|---|---|---|---|
| 4096 | 65.0 µs | 349.6 µs | 1099 µs |
| 32768 | 295.9 µs | 2701.8 µs | 3441 µs |

At 32k tokens, the kernel reads 41.9 MB per step (Step 3). At 296 µs that is about 142 GB/s, roughly 85% of the
measured 166 GB/s. An earlier run of the same command measured 69.2 µs and 282.6 µs, so expect about ±5% run to run.
For a comparison with vLLM's own MLA kernel and its many-users behaviour, see [RESULTS.md](../RESULTS.md).

---

## Scope

**Generic (no model knowledge):**
- cache selection by trying every subset;
- chain ordering by DP with the n-multiplier for per-token factors;
- hoisting token-independent factors out of the sum;
- roofline ranking with ties broken by size, then flops;
- head grouping by which heads read the same slice;
- value-tile reuse when the value cache equals a score cache;
- the tile search.

The same code produced the GQA plans for Qwen and Llama-style models, and the q/k-norm, soft-cap and sink variants.

**Current limits:**
- **The front end recognises patterns.** RoPE becomes a `[j]` factor, and a non-linear op such as RMSNorm becomes an
  input boundary. A new kind of position encoding, or a non-linearity in an unusual place, would need front-end work.
- **The search grows exponentially.** Trying every subset is fine for 6 nodes (63 sets) but would need pruning for
  much larger graphs.
- **Ranking uses fixed constants.** The planner ranks with generic H100-like constants. Only the tile search uses
  the measured numbers of the local GPU. For this model, the winner wins on bytes by a wide margin, so this doesn't
  change the choice.
- **It plans one layer's attention decode only.** No prefill, MoE, or full serving. See [LIMITATIONS.md](../LIMITATIONS.md).
- **It is one GPU class.** Everything here was measured on a 4 GB laptop GPU.
