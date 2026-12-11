"""CPU: the IR derived from the library's own attention module plans the same cache as a hand-written description
of the same design (models.py is only an oracle here)."""
import pytest
from _tiny import tiny_config
from bytesfirst import trace_frontend as tf
from bytesfirst.byte_compiler import compile_model
from bytesfirst.models import deepseek_mla, gqa


@pytest.mark.parametrize("kind,hand", [
    ("mla", lambda: deepseek_mla(H=4, hid=64, r=32, dn=16, dr=16, dv=16)),
    ("gqa", lambda: gqa(H=4, G=2, hid=64, d=16)),
])
def test_auto_ir_matches_hand_written(kind, hand):
    attn, rot, _ = tf.build_module(tiny_config(kind), 0)
    ir = tf.build_ir(tf.trace_structure(attn, rot), kind)
    hm = hand()
    auto, ref = compile_model(ir.model, 4096)[0], compile_model(hm, 4096)[0]
    assert auto.cache_elems == ref.cache_elems
    assert sorted(ir.model.nodes[c].width for c in auto.cache) == sorted(hm.nodes[c].width for c in ref.cache)


def test_mla_keeps_latent_cache():
    """Latent attention: the plan caches the 32-wide latent + 16-wide rope key (48 per token), not per-head K/V."""
    attn, rot, _ = tf.build_module(tiny_config("mla"), 0)
    ir = tf.build_ir(tf.trace_structure(attn, rot), "mla")
    assert compile_model(ir.model, 4096)[0].cache_elems == 32 + 16


def test_explain_shows_absorption_and_hoist():
    """--explain on the tiny latent-attention model: winner caches latent + rotated rope key, query absorbs W_UK."""
    from bytesfirst.codegen import spec_from_plan, emit_triton
    from bytesfirst.explain import explain
    attn, rot, _ = tf.build_module(tiny_config("mla"), 0)
    tr = tf.trace_structure(attn, rot)
    ir = tf.build_ir(tr, "mla")
    plans = compile_model(ir.model, 32768)
    spec = spec_from_plan(ir.model, plans[0])
    out = []
    explain(tr, ir, plans, spec, emit_triton(spec, "tiny_mla"), p=out.append)
    text = "\n".join(out)
    assert "<= WINNER" in text and "hoisted out" in text
    assert any("@ W_" in l and l.strip().startswith("score term") and "@ cache[j])" in l and l.count("((") for l in out)
