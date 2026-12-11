"""Automatic front end: a model's own PyTorch code + config -> the compiler's IR (Leaf / Node / Model).

Nothing here knows a model, class or architecture name. It runs ONE decoder layer's attention module from the
library (transformers) on random weights, records every torch op it executes, and derives the IR from the
recorded math with general rules:

  * The attention core is found from the math: a softmax whose input is a product of two token-dependent
    tensors (score product), and whose output multiplies a token-dependent tensor (value product). Between the
    score product and the softmax only a constant scale (and casts) are allowed; anything else (tanh soft-capping,
    concatenated extra logits / sinks, added biases such as ALiBi) raises Unsupported naming the op.
  * "Cut" ops end a linear stretch: an op with a parameter operand (linear / matmul) is a weight; any other op
    that is not linear in the token data (norms, activations, bias adds) is a node boundary (a root the compiler
    may cache at or after, but never reassociate through).
  * Everything between cuts ("glue": views, transposes, splits, concatenations, broadcasts, casts, elementwise
    products with constants or position-dependent tables, complex rotations, ...) is MEASURED, not interpreted:
    the recorded ops are replayed with unit vectors and the resulting per-token linear map is read off.
      - a map that is a 0/1 selection becomes a per-head slice (head groups follow from which heads select the
        same features: repeat_kv / expand give group sharing);
      - a map that changes with the token position becomes a per-token linear factor (RoPE, in any form);
      - a constant non-selection map becomes a weight factor;
      - features of the key that come from different cut tensors become separate score terms (concatenation).
  * The softmax scale is the product of the constants between the score product and the softmax.
"""
from __future__ import annotations

import hashlib, inspect, json, math, os, re
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from .byte_compiler import Leaf, Model, Node


class Unsupported(Exception):
    pass


# ------------------------------------------------------------------ op recording
def _tensors(obj, path=()):
    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, (list, tuple)):
        for i, x in enumerate(obj):
            yield from _tensors(x, path + (i,))
    elif isinstance(obj, dict):
        for k, x in obj.items():
            yield from _tensors(x, path + (k,))


def _subst(obj, env):
    if isinstance(obj, torch.Tensor):
        return env.get(id(obj), obj)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*[_subst(x, env) for x in obj])
    if isinstance(obj, (list, tuple)):
        return type(obj)(_subst(x, env) for x in obj)
    if isinstance(obj, dict):
        return {k: _subst(x, env) for k, x in obj.items()}
    return obj


def _opname(func):
    n = getattr(func, "__name__", str(func))
    if n == "__get__":
        n = getattr(getattr(func, "__self__", None), "__name__", n)
    return n


@dataclass
class Rec:
    idx: int
    func: object
    name: str
    args: tuple
    kwargs: dict
    out: object
    module: str
    in_ids: list = field(default_factory=list)
    out_ids: list = field(default_factory=list)


class Recorder(TorchFunctionMode):
    """Records every torch function call (with its inputs and outputs) made while active."""
    SKIP = {"size", "dim", "shape", "numel", "is_floating_point", "is_complex", "__len__", "device", "dtype",
            "requires_grad", "is_contiguous", "stride", "data_ptr", "element_size", "ndim", "__format__",
            "__bool__", "is_leaf", "grad_fn", "__repr__", "__hash__", "__eq__" if False else "_skip_none"}

    def __init__(self):
        super().__init__()
        self.recs, self.producer, self.keep, self.module_stack = [], {}, [], [""]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = _opname(func)
        if name in self.SKIP:
            return out
        outs = list(_tensors(out))
        if not outs:
            return out
        r = Rec(len(self.recs), func, name, args, kwargs, out, self.module_stack[-1])
        r.in_ids = [id(t) for _, t in _tensors((args, kwargs))]
        for _, t in _tensors((args, kwargs)):
            self.keep.append(t)
        for p, t in outs:
            r.out_ids.append(id(t))
            if id(t) not in self.producer:
                self.producer[id(t)] = r.idx
            self.keep.append(t)
        self.recs.append(r)
        return out


def _hook_modules(root: torch.nn.Module, rec: Recorder):
    hs = []
    for name, m in root.named_modules():
        hs.append(m.register_forward_pre_hook(lambda mod, a, n=name: (rec.module_stack.append(n), None)[1]))
        hs.append(m.register_forward_hook(lambda mod, a, o: (rec.module_stack.pop(), None)[1]))
    return hs


# ------------------------------------------------------------------ op classes (by what they compute)
SHAPE_OPS = {"view", "reshape", "transpose", "permute", "contiguous", "split", "split_with_sizes", "chunk", "narrow",
             "__getitem__", "cat", "concat", "concatenate", "stack", "expand", "expand_as", "repeat",
             "repeat_interleave", "unsqueeze", "squeeze", "flatten", "unflatten", "unbind", "movedim", "moveaxis",
             "select", "t", "T", "mT", "swapaxes", "swapdims", "type_as", "to", "float", "double", "view_as_complex",
             "view_as_real", "clone", "detach", "real", "imag", "pad", "contiguous", "view_as", "reshape_as"}
MUL_OPS = {"mul", "__mul__", "__rmul__", "multiply"}
DIV_OPS = {"div", "__truediv__", "divide", "true_divide"}
ADD_OPS = {"add", "__add__", "__radd__", "sub", "__sub__", "__rsub__", "subtract"}
NEG_OPS = {"neg", "__neg__", "negative"}
PARAM_LINEAR = {"linear", "matmul", "__matmul__", "bmm", "mm", "einsum"}
SOFTMAX = {"softmax", "_softmax"}


class Trace:
    """One recorded forward of the attention module, with token-dependence (taint) of every tensor."""

    def __init__(self, rec: Recorder, inputs: list, T: int, params: dict):
        self.recs, self.producer, self.T = rec.recs, rec.producer, T
        self.inputs = {id(t) for t in inputs}
        self.input_t = {id(t): t for t in inputs}
        self.params = params  # id(param) -> qualified name
        self.tensor = {}
        for r in self.recs:
            for _, t in _tensors((r.args, r.kwargs)):
                self.tensor[id(t)] = t
            for _, t in _tensors(r.out):
                self.tensor[id(t)] = t
        for t in inputs:
            self.tensor[id(t)] = t
        self.tainted = set(self.inputs)
        for r in self.recs:
            if any(i in self.tainted for i in r.in_ids):
                if r.name.endswith("_") and not r.name.endswith("__") and r.name not in ("__getitem__",):
                    raise Unsupported(f"in-place op '{r.name}' on token data (module {r.module})")
                self.tainted.update(r.out_ids)

    # classification of a record that touches token data
    def kind(self, r: Rec) -> str:
        tin = [i for i in r.in_ids if i in self.tainted]
        if not tin:
            return "const"
        n = r.name
        if n in SHAPE_OPS:
            if n == "pad" and (r.kwargs.get("value", r.args[3] if len(r.args) > 3 else 0) or 0) != 0:
                return "nonlinear"
            return "glue"
        if n == "dropout" or n == "dropout_":
            training = r.kwargs.get("training", r.args[2] if len(r.args) > 2 else False)
            p = r.kwargs.get("p", r.args[1] if len(r.args) > 1 else 0.0)
            return "glue" if (not training or p == 0) else "nonlinear"
        others = [a for a in r.args if not (isinstance(a, torch.Tensor) and id(a) in self.tainted)]
        if "other" in r.kwargs:
            others.append(r.kwargs["other"])
        if n in MUL_OPS:
            return "glue" if len(tin) == 1 else "nonlinear"
        if n in DIV_OPS:
            return "glue" if (len(tin) == 1 and isinstance(r.args[0], torch.Tensor) and id(r.args[0]) in self.tainted) else "nonlinear"
        if n in NEG_OPS:
            return "glue"
        if n in ADD_OPS:
            nonzero_const = [a for a in others if isinstance(a, torch.Tensor) or (isinstance(a, (int, float)) and a != 0)]
            return "glue" if not nonzero_const else "affine"
        if n in PARAM_LINEAR:
            if len(tin) == 1:
                if n == "linear":
                    b = r.kwargs.get("bias", r.args[2] if len(r.args) > 2 else None)
                    return "linear" if b is None else "affine"
                return "linear"
            return "bilinear"
        return "nonlinear"

    def token_axis(self, t: torch.Tensor) -> int:
        ax = [i for i, s in enumerate(t.shape) if s == self.T]
        if len(ax) != 1:
            raise _Ambiguous(f"tensor of shape {tuple(t.shape)} has {len(ax)} axes of the token length {self.T}")
        return ax[0]

    def sources(self, tid) -> set:
        """Cut tensors from which `tid` is reached through glue only."""
        out, stack, seen = set(), [tid], set()
        while stack:
            x = stack.pop()
            if x in seen or x not in self.tainted:
                continue
            seen.add(x)
            if x in self.inputs:
                out.add(x); continue
            r = self.recs[self.producer[x]]
            if self.kind(r) != "glue":
                out.add(x); continue
            stack.extend(i for i in r.in_ids if i in self.tainted)
        return out

    def ancestors(self, tid) -> list:
        """Records (in order) on token-dependent paths into `tid`."""
        need, stack = set(), [tid]
        while stack:
            x = stack.pop()
            if x in self.inputs or x not in self.tainted:
                continue
            ri = self.producer[x]
            if ri in need:
                continue
            need.add(ri)
            stack.extend(i for i in self.recs[ri].in_ids if i in self.tainted)
        return sorted(need)

    def replay(self, target, subs: dict, recs: list):
        env = dict(subs)
        pinned = set(subs)
        for ri in recs:
            r = self.recs[ri]
            if any(o in pinned for o in r.out_ids) or not any(i in env for i in r.in_ids):
                continue  # substituted tensors stay as given; untouched records keep their recorded outputs
            out = r.func(*_subst(r.args, env), **_subst(r.kwargs, env))
            for (_, t), oid in zip(_tensors(out), r.out_ids):
                env[oid] = t
        return env[target]


class _Ambiguous(Exception):
    pass


def _probe_like(t: torch.Tensor, ax: int):
    """(tensor shaped like t, [T, F] contiguous view of it with tokens first) for writing unit vectors."""
    shp = list(t.shape)
    T = shp.pop(ax)
    base = torch.zeros([T] + shp, dtype=t.dtype)
    return torch.movedim(base, 0, ax), base.view(T, -1)


def _tok_first(t: torch.Tensor, ax: int) -> torch.Tensor:
    t = torch.movedim(t, ax, 0)
    if t.is_complex():
        t = torch.view_as_real(t)
    return t.reshape(t.shape[0], -1)


@dataclass
class GlueMap:
    """Per-token linear map from source features (columns) to target features (rows), stored sparse:
    rows[k], cols[k], vals[k, token]."""
    rows: np.ndarray
    cols: np.ndarray
    vals: np.ndarray

    def constant(self, tol=1e-5):
        return bool(np.all(np.abs(self.vals - self.vals[:, :1]) <= tol * (1 + np.abs(self.vals[:, :1]))))


def probe_glue(tr: Trace, src, dst) -> GlueMap:
    """Measure the linear map src -> dst (both token-dependent) by replaying the recorded glue with unit vectors.
    Other cut tensors feeding dst are set to zero, so the map is the part of dst that comes from src."""
    recs = tr.ancestors(dst)
    s_t, d_t = tr.tensor[src], tr.tensor[dst]
    sa, da = tr.token_axis(s_t), tr.token_axis(d_t)
    others = [o for o in tr.sources(dst) if o != src]
    base = {o: torch.zeros_like(tr.tensor[o]) for o in others}
    zero = tr.replay(dst, {**base, src: torch.zeros_like(s_t)}, recs)
    if torch.count_nonzero(zero):
        raise Unsupported(f"the glue into tensor {tuple(d_t.shape)} is not linear (non-zero output for zero input)")
    # token locality: data at one token must not reach another token
    x, xv = _probe_like(s_t, sa)
    xv[0] = torch.randn(xv.shape[1])
    y = _tok_first(tr.replay(dst, {**base, src: x}, recs), da)
    if torch.count_nonzero(y[1:]):
        raise Unsupported("an op mixes different tokens' data before attention (not a per-token cache)")
    F = _tok_first(s_t, sa).shape[1]
    rows, cols, vals = [], [], []
    if s_t.is_complex():
        raise Unsupported("complex-valued cached tensor")
    for i in range(F):
        p, pv = _probe_like(s_t, sa)
        pv[:, i] = 1.0
        y = _tok_first(tr.replay(dst, {**base, src: p}, recs), da).detach()
        nz = torch.nonzero(torch.any(y != 0, dim=0)).flatten()
        if len(nz):
            rows.append(nz.numpy())
            cols.append(np.full(len(nz), i))
            vals.append(y[:, nz].T.double().numpy())
    if not rows:
        return GlueMap(np.zeros(0, int), np.zeros(0, int), np.zeros((0, tr.T)))
    return GlueMap(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals))


def probe_linear(tr: Trace, r: Rec, x_id, s_id) -> np.ndarray:
    """Constant matrix of a cut op with a parameter (linear / matmul / einsum): out features x in features.
    F.linear on [.., T, in] is read from its weight; other forms are measured (T unit vectors per replay)."""
    x, s = tr.tensor[x_id], tr.tensor[s_id]
    xa, sa = tr.token_axis(x), tr.token_axis(s)
    if r.name == "linear" and all(d == 1 for i, d in enumerate(x.shape) if i not in (xa, x.dim() - 1)) \
            and xa == x.dim() - 2:
        W = r.kwargs.get("weight", r.args[1])
        return W.detach().double().numpy()
    Fin = _tok_first(x, xa).shape[1]
    Fout = _tok_first(s, sa).shape[1]
    M = np.zeros((Fout, Fin))
    for i0 in range(0, Fin, tr.T):
        p, pv = _probe_like(x, xa)
        idx = list(range(i0, min(Fin, i0 + tr.T)))
        for t, i in enumerate(idx):
            pv[t, i] = 1.0
        y = _tok_first(tr.replay(s_id, {x_id: p}, [r.idx]), sa).detach().double().numpy()
        for t, i in enumerate(idx):
            M[:, i] = y[t]
    return M


# ------------------------------------------------------------------ the attention core
@dataclass
class Core:
    q: int  # query operand (token rows on axis -2, features on -1)
    k: int  # key operand of the score product
    k_tok: int
    k_feat: int  # contraction axis of k
    v: int
    v_tok: int
    v_feat: int
    scale: float
    out: int  # output of the value product [.., Tq, dv]
    heads: int
    k_head_of: callable  # head -> flat batch index of k
    v_head_of: callable
    q_head_of: callable
    softcap: float = None  # [option d] scores = softcap * tanh(scale * raw) when set
    sink_lse: object = None  # [option d] per-head log-sum-exp of extra logits that join the softmax denominator
    sink_ids: tuple = ()  # [option d] ids of the extra-logit tensors (for sink_parameters)


def _bcast_index(shape_small, shape_big):
    """head (flat index over shape_big batch) -> flat index over shape_small (broadcast)."""
    big = list(shape_big)
    small = [1] * (len(big) - len(shape_small)) + list(shape_small)

    def f(h):
        idx = np.unravel_index(h, big) if big else ()
        sm = tuple(i if s != 1 else 0 for i, s in zip(idx, small))
        return int(np.ravel_multi_index(sm, small)) if small else 0
    return f


def _is_rowmax_of(tr, m, x):
    """m is max(x) over the last dim (possibly via .values / [0] / detach)."""
    if not isinstance(m, torch.Tensor) or id(m) not in tr.producer:
        return False
    r = tr.recs[tr.producer[id(m)]]
    for _ in range(3):
        if r.name in ("max", "amax"):
            return isinstance(r.args[0], torch.Tensor) and r.args[0] is x
        if r.name in ("values", "__getitem__", "detach") and isinstance(r.args[0], torch.Tensor) and id(r.args[0]) in tr.producer:
            r = tr.recs[tr.producer[id(r.args[0])]]
            continue
        return False
    return False


def _drops_sink_columns(p, key, offset, T):
    """[option d] p[key] keeps exactly the score columns offset .. offset+T-1 of the last dim, all else unchanged."""
    lab = torch.arange(p.shape[-1]).expand(p.shape)
    try:
        got = lab[key]
    except Exception:
        return False
    return got.shape[:-1] == p.shape[:-1] and got.shape[-1] == T and bool((got == torch.arange(offset, offset + T)).all())


def find_core(tr: Trace) -> Core:
    sm = [r for r in tr.recs if r.name in SOFTMAX and tr.kind(r) != "const"]
    if len(sm) != 1:
        raise Unsupported(f"expected one softmax over token data in the attention module, found {len(sm)}")
    s = sm[0]
    dim = s.kwargs.get("dim", s.args[1] if len(s.args) > 1 else -1)
    x = s.args[0]
    if dim not in (-1, x.dim() - 1):
        raise Unsupported(f"softmax over dim {dim}, not the last (token) dim")
    scale, t = 1.0, id(x)
    softcap, sink = None, None
    while True:
        r = tr.recs[tr.producer[t]]
        n = r.name
        if tr.kind(r) == "bilinear" and n in ("matmul", "__matmul__", "bmm"):
            break
        if n in ("to", "float", "type_as", "double", "contiguous", "clone"):
            t = id(r.args[0]); continue
        if n in ("sub", "__sub__") and _is_rowmax_of(tr, r.args[1], r.args[0]):
            t = id(r.args[0]); continue  # x - max(x) over the token dim: softmax-invariant
        if n == "tanh" and softcap is None and sink is None:
            # [option d] soft-capping: c_out * tanh(c_in * raw); constants after tanh are the cap
            softcap, scale = scale, 1.0
            t = id(r.args[0]); continue
        if n in ("cat", "concat", "concatenate") and sink is None and softcap is None:
            # [option d] token-independent logits concatenated along the score's token axis (attention sinks):
            # they join the softmax denominator and carry no value
            parts = list(r.args[0])
            dim = r.kwargs.get("dim", r.args[1] if len(r.args) > 1 else 0)
            out_t = tr.tensor[r.out_ids[0]]
            tainted = [i for i, a in enumerate(parts) if id(a) in tr.tainted]
            if dim in (-1, out_t.dim() - 1) and len(tainted) == 1:
                k = tainted[0]
                sink = dict(offset=sum(a.shape[-1] for a in parts[:k]), extra=[a for i, a in enumerate(parts) if i != k],
                            scale=scale)
                t = id(parts[k]); continue
        consts = [a for a in list(r.args[1:]) + list(r.kwargs.values()) if not isinstance(a, torch.Tensor)
                  or a.numel() == 1 and id(a) not in tr.tainted]
        if n in MUL_OPS | DIV_OPS and len([i for i in r.in_ids if i in tr.tainted]) == 1 and consts:
            c = float(consts[0]) if not isinstance(consts[0], torch.Tensor) else float(consts[0].item())
            first_tainted = isinstance(r.args[0], torch.Tensor) and id(r.args[0]) in tr.tainted
            scale *= c if n in MUL_OPS else (1 / c if first_tainted else float("nan"))
            t = next(i for i in r.in_ids if i in tr.tainted); continue
        what = {"tanh": "score soft-capping (tanh)", "cat": "extra logits concatenated to the scores (attention sinks)",
                "concat": "extra logits concatenated to the scores (attention sinks)"}.get(n)
        if n in ADD_OPS:
            what = "a bias added to the scores (e.g. ALiBi / relative position bias)"
        raise Unsupported(f"op '{n}' between the score product and the softmax" + (f": {what}" if what else "")
                          + (f" (module {r.module})" if r.module else ""))
    smr = r
    qa, kb = smr.args[0], smr.args[1]
    # value product: softmax output -> (casts, dropout) -> matmul(p, v)
    pid = s.out_ids[0]
    users = lambda tid: [r for r in tr.recs if tid in r.in_ids]
    while True:
        u = [r for r in users(pid) if tr.kind(r) != "const" and pid not in r.out_ids]  # skip ops returning their input
        if len(u) != 1:
            raise Unsupported(f"softmax output used by {len(u)} ops; expected one value product")
        r = u[0]
        if r.name in ("matmul", "__matmul__", "bmm") and r.args[0] is tr.tensor[pid]:
            break
        if r.name in ("to", "float", "type_as", "contiguous", "dropout", "clone"):
            pid = r.out_ids[0]; continue
        if sink is not None and r.name == "__getitem__" and _drops_sink_columns(tr.tensor[pid], r.args[1], sink["offset"], tr.T):
            pid = r.out_ids[0]; continue
        raise Unsupported(f"op '{r.name}' between the softmax and the value product (module {r.module})")
    vr = r
    P, V = vr.args[0], vr.args[1]
    if id(V) not in tr.tainted:
        raise Unsupported("value product does not read token data")
    # layouts: scores [.., Tq, Tk] = q [.., Tq, d] @ k [.., d, Tk];  out [.., Tq, dv] = p [.., Tq, Tk] @ v [.., Tk, dv]
    if kb.shape[-1] != tr.T or V.shape[-2] != tr.T:
        raise Unsupported("score/value products are not laid out as (query x feature) @ (feature x token)")
    sb = torch.broadcast_shapes(qa.shape[:-2], kb.shape[:-2])
    heads = int(np.prod(sb)) if len(sb) else 1
    vb = torch.broadcast_shapes(P.shape[:-2], V.shape[:-2])
    if tuple(vb) != tuple(sb):
        raise Unsupported("value product batches heads differently from the score product")
    sink_lse = None
    if sink is not None:
        if P.shape[-1] != tr.T:
            raise Unsupported("extra logits concatenated to the scores are not removed before the value product")
        ex = torch.cat([e.detach().double() for e in sink["extra"]], -1) * sink["scale"]
        ex = torch.broadcast_to(ex, tuple(sb) + tuple(ex.shape[-2:]))  # [heads..., Tq, extra]
        flat = ex.reshape(-1, ex.shape[-2], ex.shape[-1])[:, -1, :]  # last query row; sinks are token-independent
        if ex.shape[-2] > 1 and not torch.allclose(ex[..., 0, :], ex[..., -1, :]):
            raise Unsupported("extra logits depend on the query position")
        sink_lse = torch.logsumexp(flat, -1).numpy()
    return Core(id(qa), id(kb), kb.dim() - 1, kb.dim() - 2, id(V), V.dim() - 2, V.dim() - 1, scale, vr.out_ids[0],
                heads, _bcast_index(kb.shape[:-2], sb), _bcast_index(V.shape[:-2], sb), _bcast_index(qa.shape[:-2], sb),
                softcap, sink_lse, tuple(id(e) for e in sink["extra"]) if sink is not None else ())


# ------------------------------------------------------------------ IR construction
def _san(s):
    return re.sub(r"[^A-Za-z0-9_]", "_", s).strip("_") or "x"


class IRBuilder:
    def __init__(self, tr: Trace, core: Core, model_label: str, hidden_name="in"):
        self.tr, self.core = tr, core
        self.nodes = {}  # name -> dict(rows: {h: list}, parent, factor: {h: (leafname)}, kind, src, ...)
        self.node_key = {}
        self.leaves = {}  # leaf name -> numpy matrix (constant) or ('per_token', glue info)
        self.glue_cache, self.lin_cache = {}, {}
        self.names = set()
        self.label = model_label
        self.notes = []

    def _name(self, base):
        b = _san(base)[:40]
        n, k = b, 1
        while n in self.names:
            k += 1; n = f"{b}_{k}"
        self.names.add(n)
        return n

    def _cut_label(self, tid):
        tr = self.tr
        if tid in tr.inputs:
            return "hidden_in"
        r = tr.recs[tr.producer[tid]]
        k = tr.kind(r)
        mod = r.module.split(".")[-1] if r.module else ""
        return f"{mod or r.name}" + ("" if k in ("linear",) else f"_{k}")

    def glue(self, src, dst):
        key = (src, dst)
        if key not in self.glue_cache:
            self.glue_cache[key] = probe_glue(self.tr, src, dst)
        return self.glue_cache[key]

    def node_for(self, src, rows: dict):
        """Node holding, per head, the features rows[h] (ordered) of cut tensor src."""
        sig = (src, tuple(tuple(rows[h]) for h in sorted(rows)))
        if sig in self.node_key:
            return self.node_key[sig]
        L = {len(v) for v in rows.values()}
        if len(L) != 1:
            raise Unsupported("heads read different numbers of features of one cached tensor")
        distinct = []
        for h in sorted(rows):
            if tuple(rows[h]) not in distinct:
                distinct.append(tuple(rows[h]))
        name = self._name(self._cut_label(src))
        nd = dict(src=src, rows=rows, L=L.pop(), slices={h: distinct.index(tuple(rows[h])) for h in rows},
                  shared=len(distinct) == 1, width=len(set().union(*map(set, distinct))), parent=None, factor={})
        self.nodes[name] = nd
        self.node_key[sig] = name
        tr = self.tr
        if src not in tr.inputs:
            r = tr.recs[tr.producer[src]]
            if tr.kind(r) == "linear":
                self._attach_parent(name, nd, r)
        return name

    def _attach_parent(self, name, nd, r):
        tr = self.tr
        xs = [i for i in r.in_ids if i in tr.tainted]
        x = xs[0]
        srcs = tr.sources(x)
        if len(srcs) != 1:
            self.notes.append(f"{name}: input of its weight comes from {len(srcs)} cut tensors; treated as a root")
            return
        p = srcs.pop()
        if (r.idx, x) not in self.lin_cache:
            self.lin_cache[(r.idx, x)] = probe_linear(tr, r, x, r.out_ids[0])
        M = self.lin_cache[(r.idx, x)]
        if p == x:
            E = M
        else:
            g = self.glue(p, x)
            if not g.constant():
                self.notes.append(f"{name}: position-dependent map before its weight; treated as a root")
                return
            Fp = _tok_first(tr.tensor[p], tr.token_axis(tr.tensor[p])).shape[1]
            Gin = np.zeros((M.shape[1], Fp))
            Gin[g.rows, g.cols] = g.vals[:, 0]
            E = M @ Gin
        cols = {}
        for h, rw in nd["rows"].items():
            sub = E[np.asarray(rw)]
            cols[h] = list(np.nonzero(np.any(sub != 0, axis=0))[0])
        pname = self.node_for(p, cols)
        nd["parent"] = pname
        for h, rw in nd["rows"].items():
            lname = f"W_{name}_{nd['slices'][h]}_{self.nodes[pname]['slices'][h]}"
            if lname not in self.leaves:
                self.leaves[lname] = E[np.ix_(np.asarray(rw), np.asarray(cols[h]))]
            nd["factor"][h] = (lname, False)

    def factored_node(self, src, G_by_head: dict, supp: dict, label, dst):
        """Node = G_h(token) @ node_for(src, supp) (constant or per-token factor G_h)."""
        pname = self.node_for(src, supp)
        keyset = []
        for h in sorted(G_by_head):
            g = G_by_head[h]
            key = (self.nodes[pname]["slices"][h], hashlib.sha1(np.ascontiguousarray(g["vals"]).tobytes()).hexdigest())
            if key not in keyset:
                keyset.append(key)
        name = self._name(label)
        rows = {h: list(range(len(G_by_head[h]["frows"]))) for h in G_by_head}  # placeholder ordering
        slices = {h: keyset.index((self.nodes[pname]["slices"][h],
                                   hashlib.sha1(np.ascontiguousarray(G_by_head[h]["vals"]).tobytes()).hexdigest()))
                  for h in G_by_head}
        L = {len(G_by_head[h]["frows"]) for h in G_by_head}
        if len(L) != 1:
            raise Unsupported("heads read different numbers of features of one per-token tensor")
        nd = dict(src=src, rows=None, L=L.pop(), slices=slices, shared=len(keyset) == 1,
                  width=len(keyset) * len(next(iter(G_by_head.values()))["frows"]), parent=pname, factor={},
                  glue=G_by_head, virtual=True, dst=dst)
        self.nodes[name] = nd
        for h, g in G_by_head.items():
            per_tok = not g["constant"]
            lname = f"{'P' if per_tok else 'G'}_{name}_{slices[h]}"
            if lname not in self.leaves:
                self.leaves[lname] = g  # per-token: (T_struct, r, c) values at the structure positions
            nd["factor"][h] = (lname, per_tok)
        return name

    def operand_terms(self, D, feat_axis, head_of, what):
        """Split operand D (key or value of the core) into per-source terms.
        Returns list of (node_name, {h: operand feature indices (contraction / output index)})."""
        tr = self.tr
        Dt = tr.tensor[D]
        da = tr.token_axis(Dt)
        shape_nt = [s for i, s in enumerate(Dt.shape) if i != da]
        fa = feat_axis if feat_axis < da else feat_axis - 1
        batch_axes = [i for i in range(len(shape_nt)) if i != fa]
        terms = []
        for src in sorted(tr.sources(D)):
            g = self.glue(src, D)
            # feature -> (head batch index, operand index)
            idx = np.unravel_index(g.rows, shape_nt)
            fidx = idx[fa]
            bidx = np.ravel_multi_index([idx[i] for i in batch_axes], [shape_nt[i] for i in batch_axes]) if batch_axes else np.zeros_like(fidx)
            per_head = {}
            for h in range(self.core.heads):
                b = head_of(h)
                m = bidx == b
                if not m.any():
                    continue
                f_rows = sorted(set(fidx[m].tolist()))
                sel = np.nonzero(m)[0]
                pos = {f: i for i, f in enumerate(f_rows)}
                supp = sorted(set(g.cols[sel].tolist()))
                cpos = {c: i for i, c in enumerate(supp)}
                vals = np.zeros((tr.T, len(f_rows), len(supp)))
                for k in sel:
                    vals[:, pos[fidx[k]], cpos[g.cols[k]]] += g.vals[k]
                drow = {}
                for k in sel:
                    drow[fidx[k]] = int(g.rows[k])
                per_head[h] = dict(frows=f_rows, supp=supp, vals=vals, drows=[drow[f] for f in f_rows])
            if len(per_head) != self.core.heads:
                raise Unsupported(f"{what}: source tensor reaches only {len(per_head)} of {self.core.heads} heads")
            const = all(np.allclose(p["vals"], p["vals"][:1], rtol=1e-5, atol=1e-6) for p in per_head.values())
            for p in per_head.values():
                p["constant"] = const
            sel_only = const and all(_is_selection(p["vals"][0]) for p in per_head.values())
            if sel_only:
                rows = {h: [p["supp"][int(np.argmax(p["vals"][0][i]))] for i in range(len(p["frows"]))]
                        for h, p in per_head.items()}
                name = self.node_for(src, rows)
            else:
                base = self._cut_label(src) + ("_pos" if not const else "_lin")
                name = self.factored_node(src, per_head, {h: p["supp"] for h, p in per_head.items()}, base, D)
            terms.append((name, {h: p["frows"] for h, p in per_head.items()}))
        return terms


def _is_selection(m, tol=1e-6):
    if m.size == 0:
        return False
    nz = np.abs(m) > tol
    return bool(np.all(nz.sum(1) == 1) and np.all(nz.sum(0) <= 1) and np.allclose(m[nz], 1.0, atol=1e-6))


@dataclass
class AutoIR:
    model: Model
    builder: IRBuilder
    core: Core
    q_feats: list  # per term: {h: operand feature indices}
    out_feats: dict
    info: dict


def build_ir(tr: Trace, label: str) -> AutoIR:
    core = find_core(tr)
    b = IRBuilder(tr, core, label)
    kterms = b.operand_terms(core.k, core.k_feat, core.k_head_of, "score")
    vterms = b.operand_terms(core.v, core.v_feat, core.v_head_of, "value")
    if len(vterms) != 1:
        raise Unsupported(f"the value is built from {len(vterms)} different cached tensors; the kernels take one")
    vname, vfe = vterms[0]
    for h in range(core.heads):
        if vfe[h] != list(range(len(vfe[h]))):
            raise Unsupported("value features of a head are not contiguous from 0 (padding inside the value)")
    H = core.heads
    nodes = {}
    for name, nd in b.nodes.items():
        factors = (lambda nd: (lambda h: [Leaf(nd["factor"][h][0], nd["L"],
                                               b.nodes[nd["parent"]]["L"], nd["factor"][h][1])] if nd["parent"] else []))(nd)
        sl = (lambda nd: (lambda h: None if nd["shared"] else nd["slices"][h]))(nd)
        nodes[name] = Node(name, nd["width"], nd["L"], factors, nd["parent"], sl)
    score_terms = lambda h: [(Leaf(f"q_t{i}_h{h}", 1, len(fe[h])), name) for i, (name, fe) in enumerate(kterms)]
    model = Model(label, H, nodes, score_terms, vname, core.scale)
    model.softcap = core.softcap  # [option d]
    model.sink_lse = None if core.sink_lse is None else [float(core.sink_lse[h]) for h in range(H)]
    info = dict(heads=H, scale=core.scale, softcap=core.softcap, sinks=core.sink_lse is not None, score_terms=[dict(node=n, features=len(fe[0])) for n, fe in kterms],
                value=dict(node=vname, features=len(vfe[0])), notes=b.notes,
                nodes={n: dict(width=nd["width"], rows_per_head=nd["L"], parent=nd["parent"],
                               head_slices=1 if nd["shared"] else len(set(nd["slices"].values())),
                               kind=("per-token factor" if nd.get("virtual") and not next(iter(nd["glue"].values()))["constant"]
                                     else "constant factor" if nd.get("virtual") else
                                     ("input" if nd["src"] in tr.inputs else tr.kind(tr.recs[tr.producer[nd["src"]]]))))
                       for n, nd in b.nodes.items()})
    return AutoIR(model, b, core, [fe for _, fe in kterms], vfe, info)


# ------------------------------------------------------------------ building and running the library module
def load_config(src: str, allow_download=False, revision=None):
    """config.json path, or a Hugging Face model id (config.json only; needs allow_download)."""
    from transformers import AutoConfig
    meta = {}
    if os.path.isfile(src):
        path = src
    elif os.path.isdir(src) and os.path.isfile(os.path.join(src, "config.json")):
        path = os.path.join(src, "config.json")
    else:
        if not allow_download:
            raise FileNotFoundError(f"{src}: not a local config.json; pass allow_download to fetch it from the Hub")
        from huggingface_hub import hf_hub_download, HfApi
        path = hf_hub_download(src, "config.json", revision=revision)
        try:
            meta["revision"] = HfApi().model_info(src, revision=revision).sha
        except Exception:
            meta["revision"] = revision
    d = json.load(open(path))
    meta["source"] = d.pop("_aiec_source", path)
    meta["layer"] = d.pop("_aiec_layer", 0)
    mt = d.pop("model_type")
    cfg = AutoConfig.for_model(mt, **d)
    meta["model_type"] = mt
    return cfg, meta


def build_module(cfg, layer: int = 0, seed: int = 0):
    """The library's own attention module for one decoder layer (random fp32 weights) and its rotary-table
    module. The full model is instantiated on the meta device (no memory); only these two are materialised."""
    import copy
    from transformers import AutoModelForCausalLM
    cfg = copy.deepcopy(cfg)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        full = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    layers = next(m for m in full.modules() if isinstance(m, torch.nn.ModuleList))
    layer_mod = layers[layer]
    attn = [m for m in layer_mod.children() if "position_embeddings" in inspect.signature(m.forward).parameters]
    if len(attn) != 1:
        raise Unsupported(f"could not identify the attention block of decoder layer {layer} ({len(attn)} candidates)")
    attn = attn[0]
    rot = [m for m in full.modules() if "position_ids" in inspect.signature(m.forward).parameters
           and any(n.endswith("inv_freq") for n, _ in m.named_buffers(recurse=False))]
    if len(rot) != 1:
        raise Unsupported(f"could not identify the rotary-table module ({len(rot)} candidates)")
    rot_cls = type(rot[0])
    attn = attn.to_empty(device="cpu")
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in attn.named_parameters():
            if p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
            else:  # norms / biases: around their usual values, but not trivial
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g) if "norm" in n else 0.1 * torch.randn(p.shape, generator=g))
        for n, bf in attn.named_buffers():
            bf.zero_()
    attn.eval()
    sig = inspect.signature(rot_cls.__init__).parameters
    rotary = rot_cls(config=cfg) if "config" in sig else rot_cls(cfg)
    rotary.eval()
    return attn, rotary, cfg


def check_window(attn, cfg, layer):
    sw = getattr(attn, "sliding_window", None)
    lt = getattr(cfg, "layer_types", None)
    if sw or (lt and lt[layer] != "full_attention"):
        raise Unsupported(f"sliding-window attention in layer {layer} (window {sw}); the kernels attend to the whole cache")


def run_module(attn, rotary, T, positions=None, seed=1, record=True, dtype=torch.float32, x=None):
    """One forward of the attention module over T tokens with no mask: the last token's row is exactly a decode
    step attending to all T tokens (itself included)."""
    hid = attn.config.hidden_size if hasattr(attn, "config") else None
    g = torch.Generator().manual_seed(seed)
    if hid is None:
        hid = next(p for n, p in attn.named_parameters() if p.dim() == 2).shape[1]
    x = torch.randn(1, T, hid, generator=g, dtype=dtype) if x is None else x
    pos = torch.as_tensor(positions if positions is not None else np.arange(T)).reshape(1, T).long()
    with torch.no_grad():
        pe = rotary(x, pos)
    params = {id(p): n for n, p in attn.named_parameters()}
    sig = inspect.signature(attn.forward).parameters
    kw = dict(position_embeddings=pe, attention_mask=None)
    if "position_ids" in sig or any(p.kind == p.VAR_KEYWORD for p in sig.values()):
        kw["position_ids"] = pos
    rec = Recorder()
    hooks = _hook_modules(attn, rec) if record else []
    try:
        with torch.no_grad():
            if record:
                with rec:
                    out = attn(x, **kw)
            else:
                out = attn(x, **kw)
    finally:
        for h in hooks:
            h.remove()
    pe_list = [t for _, t in _tensors(pe)]
    return Trace(rec, [x], T, params) if record else None, x, pos, pe_list, out


def trace_structure(attn, rotary):
    """Short structural trace (T tokens at spread-out positions); T is chosen so no other dim equals it."""
    for T in (5, 7, 11, 13, 17):
        positions = [0, 1, 2, 7, 100, 333, 1000, 2047, 4093, 9001, 12345, 20000, 23456, 30000, 31000, 32000, 32767][:T]
        tr, *_ = run_module(attn, rotary, T, positions)
        try:
            core = find_core(tr)
            for t in (core.k, core.v, core.q, core.out):
                tr.token_axis(tr.tensor[t])
            for tid in tr.tainted:
                if tid in tr.tensor and tr.tensor[tid].dim() > 0:
                    pass
            return tr
        except _Ambiguous:
            continue
    raise Unsupported("could not pick a token count distinct from every other dimension")


# ------------------------------------------------------------------ numeric values for the kernels and the check
def sink_parameters(tr: Trace, core: Core, module):
    """[option d] The module parameters the sink logits are computed from (walked back through the graph)."""
    want, seen, stack = set(), set(), list(core.sink_ids)
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        if t in tr.params:
            want.add(t)
        if t in tr.producer:
            for _, a in _tensors((tr.recs[tr.producer[t]].args, tr.recs[tr.producer[t]].kwargs)):
                stack.append(id(a))
    return [p for _, p in module.named_parameters() if id(p) in want]


def decode_reference(attn, rotary, X, POS, chunk):
    """[option d] The library module's own decode step: tokens 0..T-2 go through the module in chunks with its own
    cache (DynamicCache; no mask, so a chunk attends to the cache and itself: this changes only the earlier tokens'
    outputs, not the keys and values they store), then token T-1 alone attends to all T tokens. Returns the output
    of the value product of that last step (same layout as the structural trace's value product)."""
    import copy
    from transformers import DynamicCache
    m = copy.deepcopy(attn)
    c2 = copy.deepcopy(attn.config)
    c2.num_hidden_layers = 1
    if getattr(c2, "layer_types", None):
        c2.layer_types = [c2.layer_types[attn.layer_idx]]
    m.config, m.layer_idx = c2, 0
    cache = DynamicCache(config=c2)
    T = X.shape[1]
    POS = torch.as_tensor(POS).reshape(1, T).long()
    with torch.no_grad():
        for a in range(0, T - 1, chunk):
            e = min(T - 1, a + chunk)
            m(X[:, a:e], position_embeddings=rotary(X[:, a:e], POS[:, a:e]), attention_mask=None, past_key_values=cache)
        x = X[:, T - 1:]
        pe = rotary(x, POS[:, T - 1:])
        rec = Recorder()
        with rec:
            m(x, position_embeddings=pe, attention_mask=None, past_key_values=cache)
    tr = Trace(rec, [x], 1, {id(p): n for n, p in m.named_parameters()})
    sm = [r for r in tr.recs if r.name in SOFTMAX and tr.kind(r) != "const"]
    if len(sm) != 1:
        raise Unsupported(f"decode step: expected one softmax, found {len(sm)}")
    pid = sm[0].out_ids[0]
    for _ in range(20):
        u = [r for r in tr.recs if pid in r.in_ids and pid not in r.out_ids and tr.kind(r) != "const"]
        if len(u) != 1:
            break
        if u[0].name in ("matmul", "__matmul__", "bmm"):
            return u[0].out
        pid = u[0].out_ids[0]
    raise Unsupported("decode step: value product not found after the softmax")


class AutoEnv(dict):
    """Leaves by name for codegen.run_compiled, taken from the library module's own run at the real length:
    cached tensors per slice (from the recorded cut tensors and glue), weights (from the parameters, as measured),
    queries (from the query operand of the last token)."""

    def __init__(self, ir: AutoIR, attn, rotary, n_tokens, seed=1, chunk=None):
        super().__init__()
        self.ir = ir
        H = ir.core.heads
        # [option d] long contexts: the full forward holds several heads x T x T score copies; above ~0.5 GB the
        # per-token values come from recorded runs over token chunks (they are token-local: checked by the glue
        # probes), and the reference from the library's own decode path (see decode_reference)
        if chunk is None:
            chunk = n_tokens if H * n_tokens * n_tokens * 16 <= 2 ** 29 else max(32, 2 ** 29 // (H * n_tokens * 16))
        chunk = math.ceil(n_tokens / math.ceil(n_tokens / chunk))  # even chunks (no 1-token tail)
        self.chunk = chunk
        hid = next(p for nm, p in attn.named_parameters() if p.dim() == 2).shape[1]
        hid = attn.config.hidden_size if hasattr(attn, "config") else hid
        X = torch.randn(1, n_tokens, hid, generator=torch.Generator().manual_seed(seed))
        POS = np.arange(n_tokens)
        b = ir.builder
        st = b.tr
        self.runs = []
        for a, e in [(a, min(n_tokens, a + chunk)) for a in range(0, n_tokens, chunk)]:
            trn, x, pos, pe, out = run_module(attn, rotary, e - a, positions=POS[a:e], seed=seed, x=X[:, a:e])
            if len(st.recs) != len(trn.recs) or any(u.name != c.name for u, c in zip(st.recs, trn.recs)):
                raise Unsupported("the module runs a different op sequence at a different length")
            mp = {}
            for u, c in zip(st.recs, trn.recs):
                for i, j in zip(u.out_ids, c.out_ids):
                    mp[i] = j
            for i, j in zip(st.inputs, trn.inputs):
                mp[i] = j
            self.runs.append((trn, mp))
        trn, self.map = self.runs[-1]
        self.tr = trn
        core = find_core(trn)
        self.core = core
        n = n_tokens
        self.n = n
        q = trn.tensor[core.q]
        if len(self.runs) == 1:
            self.ref = self._head_rows(trn.tensor[core.out], core.q_head_of)  # [H, dv] for the last query token
        else:
            self.ref = self._head_rows(decode_reference(attn, rotary, X, POS, chunk), core.q_head_of)
        qrows = self._head_rows(q, core.q_head_of)
        for t, fe in enumerate(ir.q_feats):
            for h in range(core.heads):
                self[f"q_t{t}_h{h}"] = qrows[h][np.asarray(fe[h])].reshape(1, -1)
        for name, mat in b.leaves.items():
            if isinstance(mat, np.ndarray):
                self[name] = mat
            elif mat["constant"]:
                self[name] = mat["vals"][0]
        self.values = {}

    def _head_rows(self, t, head_of):
        last = t[..., -1, :].detach().double().numpy()
        flat = last.reshape(-1, last.shape[-1])
        return [flat[head_of(h)] for h in range(self.core.heads)]

    def node_values(self, name):
        """[n, features] of the node for every slice: dict slice -> array (n, L) (chunks concatenated)."""
        if name in self.values:
            return self.values[name]
        parts = [self._node_values_run(name, trn, mp) for trn, mp in self.runs]
        res = {sl: np.concatenate([p_[sl] for p_ in parts], 0) for sl in parts[0]}
        self.values[name] = res
        return res

    def _node_values_run(self, name, trn, mp):
        b = self.ir.builder
        nd = b.nodes[name]
        src = mp[nd["src"]]
        st = b.tr  # token axes from the structural trace (a chunk length may equal a feature size)
        S = _tok_first(trn.tensor[src], st.token_axis(st.tensor[nd["src"]])).detach().double().numpy()
        res = {}
        if not nd.get("virtual"):
            for h, rw in nd["rows"].items():
                sl = nd["slices"][h]
                if sl not in res:
                    res[sl] = S[:, np.asarray(rw)]
        else:
            # the operand this node feeds, recomputed from src alone (other sources set to zero)
            Dn = mp[nd["dst"]]
            others = {o: torch.zeros_like(trn.tensor[o]) for o in trn.sources(Dn) if o != src}
            y = trn.replay(Dn, others, trn.ancestors(Dn)) if others else trn.tensor[Dn]
            Y = _tok_first(y, st.token_axis(st.tensor[nd["dst"]])).detach().double().numpy()
            for h, g in nd["glue"].items():
                sl = nd["slices"][h]
                if sl not in res:
                    res[sl] = Y[:, np.asarray(g["drows"])]
        return res

    def __missing__(self, key):
        if key.startswith("cache:"):
            node, _, sl = key[6:].partition(".")
            vals = self.node_values(node)
            v = vals[int(sl)] if sl != "" else next(iter(vals.values()))
            v = v.reshape(self.n, -1, 1)
            self[key] = v
            return v
        raise KeyError(f"{key}: not available (a plan needing per-token factors at runtime is not executed here)")
