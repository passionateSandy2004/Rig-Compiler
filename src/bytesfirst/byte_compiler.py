"""Prototype of the bytes-first compiler core (CPU, numpy). Not the product: a test of the idea.

Input: a model's per-layer decode math, written as a producer graph (what is computed for every
past token from its hidden state h) and attention consumers (scores and outputs per head).
The compiler is NOT told "MLA", "GQA" or "absorption". It only sees shapes, which factors vary with
the past-token index j (e.g. RoPE rotations), and these generic rules:

  1. Cache selection: try every set of graph nodes that could be stored per token; keep the sets from
     which all consumers can be computed.
  2. Reassociation: every matrix chain is ordered by dynamic programming, where any product that
     involves a per-token factor costs n times (n = context length).
  3. Linearity: a weighted sum over tokens commutes with a token-independent matrix on its left,
     so such matrices are hoisted out of the sum.
  4. Roofline cost: time = max(bytes / bandwidth, flops / compute); pick the cheapest plan.

Correctness: the chosen plan is executed numerically and compared to an independent, naive
reference implementation of the same model on random weights.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

BW = 3.35e12 * 0.81  # H100 HBM, bytes/s achieved (aie default efficiency)
PEAK = 989e12 * 0.43  # H100 BF16 dense, decode-GEMM efficiency (aie default)
ELEM = 2  # bf16 bytes


@dataclass(frozen=True)
class Leaf:
    name: str
    rows: int
    cols: int
    per_token: bool = False


@dataclass
class Node:
    """A per-past-token tensor: value(head) = factors(head)[0] @ ... @ value_of_parent."""
    name: str
    width: int  # elements stored per token if cached (all heads/groups of this node)
    rows: int  # rows of the slice one head reads
    factors: callable  # head -> list[Leaf]
    parent: str | None  # None for the root input h
    slice: callable = lambda h: None  # head -> slice id (head or KV group), None if shared


@dataclass
class Model:
    name: str
    heads: int
    nodes: dict
    score_terms: callable  # head -> list[(q_leaf, node_name)]
    out_node: str
    scale: float
    values: callable = None  # numeric weights (filled by tests)
    notes: list = field(default_factory=list)


# ---------------------------------------------------------------- expansion
def expand(model: Model, node: str, head: int, cache: frozenset):
    """Factor chain computing `node` (for one head) from cached per-token tensors, or None."""
    n = model.nodes[node]
    if node in cache:
        sl = n.slice(head)
        return [Leaf(f"cache:{node}" + ("" if sl is None else f".{sl}"), n.rows, 1, True)]
    if n.parent is None:
        return None
    rest = expand(model, n.parent, head, cache)
    return None if rest is None else n.factors(head) + rest


# ---------------------------------------------------------------- chain DP
def chain_dp(f: list[Leaf], n: int):
    m = len(f)
    pt = [[any(x.per_token for x in f[i:j + 1]) for j in range(m)] for i in range(m)]
    cost = [[0.0] * m for _ in range(m)]
    tree = [[None] * m for _ in range(m)]
    for i in range(m):
        tree[i][i] = i
    for span in range(1, m):
        for i in range(m - span):
            j = i + span
            best = None
            for k in range(i, j):
                mult = n if (pt[i][k] or pt[k + 1][j]) else 1
                c = cost[i][k] + cost[k + 1][j] + 2.0 * f[i].rows * f[k].cols * f[j].cols * mult
                if best is None or c < best[0]:
                    best = (c, (tree[i][k], tree[k + 1][j]))
            cost[i][j], tree[i][j] = best
    return cost[0][m - 1], tree[0][m - 1]


def tree_str(t, f):
    if isinstance(t, int):
        return f[t].name.split(":")[0] + ("[j]" if f[t].per_token else "")
    return "(" + tree_str(t[0], f) + " @ " + tree_str(t[1], f) + ")"


# ---------------------------------------------------------------- planning
@dataclass
class Plan:
    cache: frozenset
    cache_elems: int
    flops: float
    bytes: float
    time: float
    score_chains: dict
    out_chains: dict
    hoisted: int


def plan_for(model: Model, cache: frozenset, n: int) -> Plan | None:
    flops = 0.0
    weights = {}
    score_chains, out_chains = {}, {}
    hoisted = 0
    for h in range(model.heads):
        sc = []
        for q, node in model.score_terms(h):
            chain = expand(model, node, h, cache)
            if chain is None:
                return None
            f = [q] + chain
            c, t = chain_dp(f, n)
            flops += c
            sc.append((f, t))
            for x in f:
                if not x.per_token and not x.name.startswith("q"):
                    weights[x.name] = x.rows * x.cols
        score_chains[h] = sc
        chain = expand(model, model.out_node, h, cache)
        if chain is None:
            return None
        # linearity: hoist token-independent leading factors out of sum_j p_j (...)
        k = 0
        while k < len(chain) and not chain[k].per_token:
            k += 1
        lead, rest = chain[:k], chain[k:]
        hoisted += len(lead)
        c_in, t_in = chain_dp(rest, n)
        flops += c_in + 2.0 * n * rest[0].rows  # per-token product + weighted sum
        sum_leaf = Leaf("sum_j", rest[0].rows, 1)
        c_out, t_out = chain_dp(lead + [sum_leaf], n) if lead else (0.0, 0)
        flops += c_out
        flops += 2.0 * n  # softmax-ish
        out_chains[h] = (lead, rest, t_in, t_out)
        for x in chain:
            if not x.per_token:
                weights[x.name] = x.rows * x.cols
    cache_elems = sum(model.nodes[c].width for c in cache)
    byts = n * cache_elems * ELEM + sum(weights.values()) * ELEM
    t = max(byts / BW, flops / PEAK)
    return Plan(cache, cache_elems, flops, byts, t, score_chains, out_chains, hoisted)


def compile_model(model: Model, n: int):
    names = list(model.nodes)
    plans = []
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            p = plan_for(model, frozenset(combo), n)
            if p is not None:
                plans.append(p)
    # drop redundant supersets: a cached node nobody reads
    # [option c] ties in time and size go to the plan with fewer flops (e.g. cache a rotated key rather than
    # rotate it per token inside the score)
    plans.sort(key=lambda p: (p.time, p.cache_elems, p.flops))
    return plans


# ---------------------------------------------------------------- execution
def eval_tree(t, vals):
    if isinstance(t, int):
        return vals[t]
    return np.matmul(eval_tree(t[0], vals), eval_tree(t[1], vals))


def execute(model: Model, plan: Plan, env: dict):
    """Run the plan numerically. env provides leaves by name (per-token leaves as (n, r, c))."""
    outs = []
    for h in range(model.heads):
        s = 0.0
        for f, t in plan.score_chains[h]:
            s = s + eval_tree(t, [env[x.name] for x in f])
        s = np.asarray(s).reshape(-1) * model.scale
        p = np.exp(s - s.max())
        p /= p.sum()
        lead, rest, t_in, t_out = plan.out_chains[h]
        x = eval_tree(t_in, [env[y.name] for y in rest])  # (n, a, 1)
        summed = np.einsum("j,jab->ab", p, x)
        if lead:
            o = eval_tree(t_out, [env[y.name] for y in lead] + [summed])
        else:
            o = summed
        outs.append(o.reshape(-1))
    return np.stack(outs)
