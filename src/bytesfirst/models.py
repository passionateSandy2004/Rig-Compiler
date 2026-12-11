"""Three attention designs written as plain per-layer math. No design is named to the compiler."""
import math
from .byte_compiler import Leaf, Model, Node


def deepseek_mla(H=128, hid=7168, r=512, dn=128, dr=64, dv=128):
    """DeepSeek-V3 layer: latent c, decoupled RoPE key kr shared by heads."""
    nodes = {
        "h": Node("h", hid, hid, None, None),
        "c": Node("c", r, r, lambda h: [Leaf("W_DKV", r, hid)], "h"),
        "kr": Node("kr", dr, dr, lambda h: [Leaf(f"R{dr}", dr, dr, True), Leaf("W_KR", dr, hid)], "h"),
        "k": Node("k", H * dn, dn, lambda h: [Leaf(f"W_UK.{h}", dn, r)], "c", lambda h: h),
        "v": Node("v", H * dv, dv, lambda h: [Leaf(f"W_UV.{h}", dv, r)], "c", lambda h: h),
    }
    return Model("DeepSeek-V3-style latent attention (decoupled RoPE)", H, nodes,
                 lambda h: [(Leaf(f"q.{h}", 1, dn), "k"), (Leaf(f"qr.{h}", 1, dr), "kr")], "v",
                 1 / math.sqrt(dn + dr))


def latent_coupled_rope(H=128, hid=7168, r=512, dk=192, dv=128):
    """Same latent idea, but RoPE applied to the whole key after up-projection."""
    nodes = {
        "h": Node("h", hid, hid, None, None),
        "c": Node("c", r, r, lambda h: [Leaf("W_DKV", r, hid)], "h"),
        "k": Node("k", H * dk, dk, lambda h: [Leaf(f"R{dk}", dk, dk, True), Leaf(f"W_UK.{h}", dk, r)], "c", lambda h: h),
        "v": Node("v", H * dv, dv, lambda h: [Leaf(f"W_UV.{h}", dv, r)], "c", lambda h: h),
    }
    return Model("Latent attention with coupled RoPE", H, nodes,
                 lambda h: [(Leaf(f"q.{h}", 1, dk), "k")], "v", 1 / math.sqrt(dk))


def gqa(H=32, G=8, hid=4096, d=128):
    """Llama-3.1-8B layer: grouped-query attention."""
    g = lambda h: h // (H // G)
    nodes = {
        "h": Node("h", hid, hid, None, None),
        "k": Node("k", G * d, d, lambda h: [Leaf(f"R{d}", d, d, True), Leaf(f"W_K.{g(h)}", d, hid)], "h", g),
        "v": Node("v", G * d, d, lambda h: [Leaf(f"W_V.{g(h)}", d, hid)], "h", g),
    }
    return Model("Llama-3.1-8B-style grouped-query attention", H, nodes,
                 lambda h: [(Leaf(f"q.{h}", 1, d), "k")], "v", 1 / math.sqrt(d))
