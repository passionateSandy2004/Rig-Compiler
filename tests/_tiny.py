"""Tiny model configs built in code (no downloaded files) and helpers shared by the tests."""
import numpy as np


def tiny_config(kind):
    from transformers import AutoConfig
    common = dict(hidden_size=64, num_hidden_layers=1, vocab_size=128, intermediate_size=64, max_position_embeddings=4096)
    if kind == "gqa":  # Llama-style grouped-query attention, 4 query heads sharing 2 key/value heads
        return AutoConfig.for_model("llama", num_attention_heads=4, num_key_value_heads=2, head_dim=16, **common)
    if kind == "qknorm":  # Qwen3-style: per-head RMSNorm on q and k
        return AutoConfig.for_model("qwen3", num_attention_heads=4, num_key_value_heads=2, head_dim=16, **common)
    if kind == "mla":  # DeepSeek-V3-style latent attention with decoupled RoPE
        return AutoConfig.for_model("deepseek_v3", num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=32,
                                    q_lora_rank=None, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16,
                                    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
                                    first_k_dense_replace=1, n_group=1, topk_group=1, **common)
    raise ValueError(kind)


def compile_tiny(kind):
    from bytesfirst import trace_frontend as tf
    from bytesfirst.byte_compiler import compile_model
    from bytesfirst.codegen import spec_from_plan
    cfg = tiny_config(kind)
    attn, rot, _ = tf.build_module(cfg, 0)
    ir = tf.build_ir(tf.trace_structure(attn, rot), f"tiny_{kind}")
    plan = compile_model(ir.model, 4096)[0]
    return tf, ir, attn, rot, plan, spec_from_plan(ir.model, plan)


def rel_err(got, ref):
    return float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
