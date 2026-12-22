import math

import pytest

torch = pytest.importorskip("torch")

from agv_occsim.resampling import RESAMPLERS, ancestors, make_resampler, sinkhorn_plan  # noqa: E402

BASELINES = ("multinomial", "stratified", "systematic", "residual", "soft", "stopgrad", "ot")


def _cloud(B=2, N=64, D=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    logw = torch.log_softmax(1.5 * torch.randn(B, N, generator=g, dtype=torch.float64), 1)
    return logw, torch.randn(B, N, D, generator=g, dtype=torch.float64)


def test_ancestor_schemes_are_unbiased():
    w = _cloud(1, 16)[0].exp().expand(4000, -1)
    for scheme in ("multinomial", "stratified", "systematic", "residual"):
        idx = ancestors(w, scheme, torch.Generator().manual_seed(0))
        assert idx.shape == w.shape
        counts = torch.nn.functional.one_hot(idx, 16).double().sum(1)
        assert torch.allclose(counts.mean(0), 16 * w[0], atol=0.1), scheme
        if scheme == "systematic":
            assert ((counts - 16 * w).abs() < 1 + 1e-6).all()


def test_resamplers_keep_the_weighted_mean():
    logw, X = _cloud()
    mean = (logw.exp()[..., None] * X).sum(1)
    for name in BASELINES:
        f, g = make_resampler(name), torch.Generator().manual_seed(0)
        est = []
        for _ in range(1 if name == "ot" else 600):
            lw, Y = f(logw, X, g)
            assert torch.allclose(lw.logsumexp(1), torch.zeros(2, dtype=lw.dtype), atol=1e-9), name
            est.append((lw.exp()[..., None] * Y).sum(1))
        assert torch.allclose(torch.stack(est).mean(0), mean, atol=0.04), name


def test_gradient_paths_of_the_resamplers():
    """Which schemes pass a gradient from after the resampling to the weights before it."""
    for name in BASELINES:
        a, X = _cloud()
        a = a.clone().requires_grad_(True)
        lw, Y = make_resampler(name)(torch.log_softmax(a, 1), X, torch.Generator().manual_seed(0))
        loss = (torch.softmax(lw, 1)[..., None] * Y).sum()
        passes = name in ("soft", "stopgrad", "ot")
        assert loss.requires_grad == passes, name
        if passes:
            loss.backward()
            assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0, name


def test_stopgrad_gradient_is_unbiased_and_forward_unchanged():
    a, X = _cloud(1, 32, 1)
    a = a.clone().requires_grad_(True)
    h = X[..., 0] ** 2
    exact, = torch.autograd.grad((torch.softmax(a, 1) * h).sum(), a)
    g, f, tot, R = torch.Generator().manual_seed(0), make_resampler("stopgrad"), 0.0, 3000
    for _ in range(R):
        lw, Y = f(torch.log_softmax(a, 1), X, g)
        tot = tot + (lw.exp() * Y[..., 0] ** 2).sum()             # unnormalised weights, as in the paper
    est, = torch.autograd.grad(tot / R, a)
    assert torch.allclose(est, exact, atol=0.03)
    y1 = make_resampler("systematic")(a, X, torch.Generator().manual_seed(3))
    y2 = f(a, X, torch.Generator().manual_seed(3))
    assert torch.equal(y1[1], y2[1]) and torch.allclose(y1[0], y2[0])


def test_ot_plan_marginals_angles_and_gradient():
    logw, X = _cloud(1, 24, 2)
    C = ((X[:, :, None] - X[:, None]) ** 2).sum(-1) / 2
    T = sinkhorn_plan(logw, C, 0.1, iters=2000, tol=1e-8)
    assert torch.allclose(T.sum(2), torch.ones(1, 24, dtype=T.dtype))
    assert torch.allclose(T.mean(1), logw.exp(), atol=1e-6)
    # implicit gradient vs finite differences of the converged map
    a = logw.clone().requires_grad_(True)
    v = torch.randn(24, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    fn = lambda b: ((sinkhorn_plan(torch.log_softmax(b, 1), C, 0.02, 20000, 1e-12) @ X)[0] * v).sum()
    grad, = torch.autograd.grad(fn(a), a)
    e = torch.eye(24, dtype=torch.float64) * 1e-5
    fd = torch.stack([(fn(logw + d) - fn(logw - d)) / 2e-5 for d in e]).detach()
    assert (grad[0] - fd).norm() < 1e-3 * fd.norm()
    # yaw is averaged on the circle: a cloud around +-pi stays there
    th = torch.remainder(math.pi + 0.1 * X[..., :1] + math.pi, 2 * math.pi) - math.pi
    out = make_resampler("ot", angle_dims=(0,))(logw, th)[1]
    assert (out.abs() > math.pi - 0.5).all()
