"""Naive reference for correctness checks: expand every key and value for every past token, then attend."""
import math
import numpy as np

rng = np.random.default_rng(0)


def rot(d, n, base=10000.0):
    R = np.zeros((n, d, d))
    for j in range(n):
        for i in range(d // 2):
            a = j * base ** (-2 * i / d)
            R[j, 2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return R


class Env(dict):
    """Leaves on demand: random weights/queries, rotations, cached tensors materialised from h."""
    def __init__(self, model, n):
        super().__init__()
        self.model, self.n = model, n
        self.h = rng.standard_normal((n, model.nodes["h"].width, 1)) * 0.1
        self.memo = {}

    def __missing__(self, name):
        n = self.n
        if name.startswith("R"):
            v = rot(int(name[1:]), n)
        elif name.startswith("cache:"):
            node, _, sl = name[6:].partition(".")
            v = self.materialise(node, self.head_for(node, sl))
        else:
            leaf = self.find_leaf(name)
            v = rng.standard_normal((leaf.rows, leaf.cols)) / math.sqrt(leaf.cols)
        self[name] = v
        return v

    def head_for(self, node, sl):
        if sl == "":
            return 0
        for h in range(self.model.heads):
            if str(self.model.nodes[node].slice(h)) == sl:
                return h

    def find_leaf(self, name):
        for h in range(self.model.heads):
            for q, _ in self.model.score_terms(h):
                if q.name == name:
                    return q
            for nd in self.model.nodes.values():
                if nd.parent is not None:
                    for x in nd.factors(h):
                        if x.name == name:
                            return x
        raise KeyError(name)

    def materialise(self, node, head):
        nd = self.model.nodes[node]
        if nd.parent is None:
            return self.h
        key = (node, nd.slice(head))
        if key in self.memo:
            return self.memo[key]
        x = self.materialise(nd.parent, head)
        for f in reversed(nd.factors(head)):
            x = np.matmul(self[f.name], x)
        self.memo[key] = x
        return x


def reference(model, env):
    outs = []
    for h in range(model.heads):
        s = 0.0
        for q, node in model.score_terms(h):
            k = env.materialise(node, h)
            s = s + np.matmul(env[q.name], k).reshape(-1)
        s = s * model.scale
        p = np.exp(s - s.max()); p /= p.sum()
        v = env.materialise(model.out_node, h)
        outs.append(np.einsum("j,jab->ab", p, v).reshape(-1))
    return np.stack(outs)
