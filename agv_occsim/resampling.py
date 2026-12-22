"""Baseline resampling steps for the differentiable PF (torch, batched, no learned parameters).

A resampler is a callable  (logw, X, gen) -> (new_logw, new_X)
    logw (B, N)     normalised log-weights
    X (B, N, D)     particle states
    new_logw        normalised in value; may carry gradient
All but ``ot`` take a fourth argument n: number of particles to draw, default N.
Make one with ``make_resampler(name, ...)``:

  multinomial, stratified, systematic, residual
            ordinary resampling; new weights are the constant 1/N, so the gradient is cut at
            every resampling step (truncated gradient).
  soft      Karkus et al. 2018: ancestors from q = alpha w + (1 - alpha)/N, new weights w/q.
            Gradient through w/q only (the choice of ancestors is ignored -> biased).
  stopgrad  Scibior & Wood 2021: ordinary ancestors, new weights 1/N * w / stopgrad(w): same
            filter in the forward pass, but the weight keeps its score-function gradient.
  ot        Corenflos et al. 2021: entropy-regularised optimal transport from the weighted to
            the uniform cloud; each new particle is a weighted mean of old ones. Deterministic
            and differentiable in weights and states; biased by the regularisation (the cloud
            shrinks, and particles can land between separate modes). Cost O(N^2).

A new scheme plugs in with ``@register("name")`` on a factory that returns such a callable.
"""
from __future__ import annotations

import math

import torch

RESAMPLERS: dict = {}


def register(name: str):
    def deco(factory):
        if name in RESAMPLERS:
            raise ValueError(f"resampler {name!r} already registered")
        RESAMPLERS[name] = factory
        return factory
    return deco


def make_resampler(name: str, **kw):
    if name not in RESAMPLERS:
        raise ValueError(f"resampler: {sorted(RESAMPLERS)}")
    return RESAMPLERS[name](**kw)


def take(X, idx):
    return X.gather(1, idx.unsqueeze(-1).expand(-1, -1, X.shape[-1]))


# ---------------------------------------------------------------- ancestor indices (no gradient)
def _search(w, u):
    cum = w.cumsum(1)
    cum = cum / cum[:, -1:]
    return torch.searchsorted(cum, u.contiguous(), right=True).clamp_max(w.shape[1] - 1)


@torch.no_grad()
def ancestors(w, scheme: str, gen=None, n: int | None = None):
    """w (B, N) normalised weights -> ancestor indices (B, n), n = N by default; E[copies of i] = n w_i."""
    w = w.double()
    B, N = w.shape
    n = n or N
    rand = lambda *s: torch.rand(*s, device=w.device, dtype=w.dtype, generator=gen)
    grid = torch.arange(n, device=w.device, dtype=w.dtype)
    if scheme == "multinomial":
        return _search(w, rand(B, n))
    if scheme == "stratified":
        return _search(w, (grid + rand(B, n)) / n)
    if scheme == "systematic":
        return _search(w, (grid + rand(B, 1)) / n)
    if scheme == "residual":
        nw = n * w
        counts = torch.floor(nw + 1e-9)
        rest = (nw - counts).clamp_min(0.0)
        extra = _search(rest + 1e-300, rand(B, n))             # only the first n - sum(counts) are used
        out = []
        for b in range(B):
            det = torch.repeat_interleave(torch.arange(N, device=w.device), counts[b].long())
            out.append(torch.cat([det, extra[b, :n - len(det)]]))
        return torch.stack(out)
    raise ValueError("scheme: multinomial | stratified | systematic | residual")


def _ordinary(scheme):
    def factory():
        def step(logw, X, gen=None, n=None):
            idx = ancestors(logw.detach().exp(), scheme, gen, n)
            return torch.full_like(X[:, :1, 0], -math.log(idx.shape[1])).expand(idx.shape).detach().clone(), take(X, idx)
        step.sizes = True                                          # accepts n
        return step
    return factory


for _s in ("multinomial", "stratified", "systematic", "residual"):
    register(_s)(_ordinary(_s))


@register("soft")
def soft(alpha: float = 0.5, scheme: str = "multinomial"):
    if not 0 < alpha <= 1:
        raise ValueError("alpha in (0, 1]")

    def step(logw, X, gen=None, n=None):
        q = alpha * logw.exp() + (1 - alpha) / logw.shape[1]
        idx = ancestors(q.detach(), scheme, gen, n)
        new = logw.gather(1, idx) - torch.log(q.gather(1, idx))
        return new - torch.logsumexp(new, 1, keepdim=True), take(X, idx)
    step.sizes = True
    return step


@register("stopgrad")
def stopgrad(scheme: str = "systematic"):
    def step(logw, X, gen=None, n=None):
        idx = ancestors(logw.detach().exp(), scheme, gen, n)
        a = logw.gather(1, idx)
        return a - a.detach() - math.log(idx.shape[1]), take(X, idx)
    step.sizes = True
    return step


# ---------------------------------------------------------------- optimal transport
@torch.no_grad()
def _solve_potential(logw, C, eps, iters, tol, inner: int = 20):
    """Scaled column potential g of the entropic plan. Double precision; the regularisation is
    annealed from 1 down to eps; each round = one log-domain update (stable) followed by
    ``inner`` cheap matrix-scaling updates around it."""
    n = logw.shape[1]
    lw, C = logw.double(), C.double()
    w, e = lw.exp(), max(1.0, eps)
    g = torch.zeros_like(lw)
    for _ in range(max(1, iters // inner)):
        K = -C / e
        f = -math.log(n) - torch.logsumexp(K + g[:, None, :], 2)
        M = torch.exp(K + f[:, :, None] + g[:, None, :])                       # rows sum to 1/n
        if e <= eps and float((M.sum(1) - w).abs().sum(1).max()) < tol:
            break
        u = torch.ones_like(w)
        for _ in range(inner):
            v = w / torch.einsum("bij,bi->bj", M, u).clamp_min(1e-300)
            u = (1.0 / n) / torch.einsum("bij,bj->bi", M, v).clamp_min(1e-300)
        g = g + v.clamp_min(1e-300).log()
        if e > eps:
            e_new = max(eps, 0.5 * e)
            g, e = g * e / e_new, e_new                                         # keep the unscaled potential
    return g.to(logw.dtype)


def sinkhorn_plan(logw, C, eps: float, iters: int = 2000, tol: float = 1e-3):
    """Row-normalised entropic transport plan T (B, N, N): new particle i = sum_j T_ij x_j.
    Marginals: rows uniform (exact), columns sum_i T_ij / N = w_j (up to ``tol``, L1).
    Sinkhorn runs without gradient; the gradient is the implicit one at the fixed point (one
    N x N linear solve), so it does not depend on the number of iterations."""
    n = logw.shape[1]
    K = -C / eps
    logw = logw.clamp_min(-100.0)

    def half(g):                        # g: scaled column potential -> row potential
        return -math.log(n) - torch.logsumexp(K + g[:, None, :], 2)

    def update(g):
        return logw - torch.logsumexp(K + half(g)[:, :, None], 1)

    g = _solve_potential(logw.detach(), C.detach(), eps, iters, tol)
    new = update(g)
    if new.requires_grad:
        with torch.no_grad():           # J = d update / d g at the fixed point = S^T T
            T = torch.softmax(K + g[:, None, :], 2).double()
            S = torch.softmax(K + half(g)[:, :, None], 1).double()
            # I - J is singular along constant shifts of g, which do not change the plan: 1/N fixes them
            A = torch.eye(n, dtype=T.dtype, device=T.device) - T.transpose(1, 2) @ S + 1.0 / n
        new.register_hook(lambda v: torch.linalg.solve(A, v.double().unsqueeze(-1)).squeeze(-1).to(v.dtype))
    return torch.softmax(K + new[:, None, :], 2)


@register("ot")
def ot(eps: float = 0.02, iters: int = 2000, angle_dims=(), lengths=None):
    """eps: regularisation relative to the cost scale (D x largest per-dimension variance of the
    cloud); larger = faster but more shrinkage and more particles between modes. angle_dims: state columns that are angles (averaged on the circle). lengths (D,):
    metres per unit of each column, so that the columns are comparable in the cost."""
    def step(logw, X, gen=None):
        D = X.shape[-1]
        ln = X.new_ones(D) if lengths is None else X.new_tensor(lengths)
        cols, cost = [], []
        for d in range(D):
            x = X[..., d:d + 1]
            parts = [torch.cos(x), torch.sin(x)] if d in angle_dims else [x]
            cols.append(parts)
            cost += [p * ln[d] for p in parts]
        Y = torch.cat(cost, -1)
        scale = (Y.detach().var(1, unbiased=False).amax(-1) * Y.shape[-1]).clamp_min(1e-12)
        C = ((Y[:, :, None] - Y[:, None]) ** 2).sum(-1) / scale[:, None, None]
        T = sinkhorn_plan(logw, C, eps, iters)
        new = []
        for parts in cols:
            m = [T @ p for p in parts]
            new.append(m[0] if len(m) == 1 else torch.atan2(m[1], m[0]))
        return torch.full_like(logw, -math.log(logw.shape[1])), torch.cat(new, -1)
    return step


__all__ = ["RESAMPLERS", "register", "make_resampler", "ancestors", "sinkhorn_plan"]
