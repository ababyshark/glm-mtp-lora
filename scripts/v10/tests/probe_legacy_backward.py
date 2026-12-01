#!/usr/bin/env python3
"""Find the EXACT backward op the legacy t3[hsl, g0] uses, on CPU.

t3[hsl, g0] = MIXED basic(slice)+advanced(tensor) indexing. The autograd
backward for it is some scatter-accumulate. We probe candidates bitwise
against the real autograd grad on a duplicate-heavy case.
"""
import torch

torch.manual_seed(11)
H, S, D = 3, 50, 8
CH, NK = 6, 12
h0, h1 = 1, 3                      # hs=2

k3 = torch.randn(H, S, D, requires_grad=True)
# duplicate-heavy: indices in [10, 30), lots of repeats
g0 = torch.randint(10, 30, (CH, NK))

# ---- legacy: the trainer's exact expression ----
go = torch.randn(h1 - h0, CH, NK, D)
kg = k3[h0:h1, g0]
(kg * go).sum().backward()
ref = k3.grad.clone()
print("ref grad norm", float(ref.float().abs().sum()), "dup? ",
      ref[:, 10:30].abs().sum().item() > 0)


def probe(name, mk):
    k = torch.randn(H, S, D)
    g = mk(k)
    same = torch.equal(g, ref)
    md = float((g - ref).abs().max())
    print(f"CAND {name:44s} {'PASS' if same else 'FAIL'} maxdiff={md:.3e}")


# C1: expanded-arange index_put_ (mixed-index canonical form)
def c1(k):
    g = torch.zeros_like(k)
    ar = torch.arange(h0, h1)
    ii = ar.view(-1, 1, 1).expand(h1 - h0, CH, NK)
    jj = g0.unsqueeze(0).expand(h1 - h0, CH, NK)
    g.index_put_((ii, jj), go, accumulate=True)
    return g


# C2: index_put_ per-head (one call per h)
def c2(k):
    g = torch.zeros_like(k)
    for hh in range(h0, h1):
        g.index_put_((torch.full_like(g0, hh),), go[hh - h0], accumulate=True)
    return g


# C3: flat index_add on [H*S, D]
def c3(k):
    g = torch.zeros(H * S, D)
    idx = (g0.reshape(1, -1) +
           (torch.arange(h0, h1) * S).view(-1, 1)).reshape(-1)
    g.index_add(0, idx, go.reshape(-1, D))
    return g.view(H, S, D)


# C4: index_put_ flat (index_add's sibling, flat form)
def c4(k):
    g = torch.zeros(H * S, D)
    idx = (g0.reshape(1, -1) +
           (torch.arange(h0, h1) * S).view(-1, 1)).reshape(-1)
    g.index_put_((idx,), go.reshape(-1, D), accumulate=True)
    return g.view(H, S, D)


# C5: slice-form setitem accumulate (g[h0:h1, g0] += go) — semantics probe
def c5(k):
    g = torch.zeros_like(k)
    g[h0:h1, g0] += go
    return g


probe("C1 index_put_ expanded-arange", c1)
probe("C2 index_put_ per-head loop", c2)
probe("C3 index_add flat", c3)
probe("C4 index_put_ flat", c4)
probe("C5 g[h0:h1,g0] += go", c5)
print("PROBE-DONE")
