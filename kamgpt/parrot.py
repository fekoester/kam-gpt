"""Context-parroting baseline: Nadaraya-Watson regression of the context orbit's own increments.

    F_kr(z) = z + sum_i w_i(z) Delta_i,   Delta_i = wrap(z_{i+1} - z_i),
    w_i(z) = softmax_i( -d(z, z_i)^2 / (2 tau^2) ),   d = geodesic distance on the torus,

for context points i = 0..L-2. No learning: it only copies what the context orbit did nearby. Shares the
LearnedMap interface (F, F_and_J, logdet_field, lyapunov, periodic_orbit), so the same analysis applies.
"""
import numpy as np
import torch

from .learned_map import LearnedMap, wrap, TWO_PI


def torus_d2(a, b):
    """Squared geodesic distance between (..., 2) and (M, 2) -> (..., M)."""
    d = wrap(a[..., None, :] - b)
    return (d ** 2).sum(-1)


class ParrotMap(LearnedMap):
    def __init__(self, ctx, tau):
        c = torch.as_tensor(np.mod(ctx, TWO_PI), dtype=torch.float64)
        self.src = c[:-1]
        self.inc = wrap(c[1:] - c[:-1])
        self.tau = float(tau)

    def F(self, z):
        w = torch.softmax(-torus_d2(torch.remainder(z, TWO_PI), self.src) / (2 * self.tau ** 2), -1)
        return z + w @ self.inc


def loo_tau(ctx, taus=np.geomspace(0.02, 1.0, 25)):
    """Bandwidth by leave-one-out one-step error on the context itself."""
    c = torch.as_tensor(np.mod(ctx, TWO_PI), dtype=torch.float64)
    src, inc = c[:-1], wrap(c[1:] - c[:-1])
    D2 = torus_d2(src, src)
    D2.fill_diagonal_(float('inf'))
    errs = []
    for tau in taus:
        w = torch.softmax(-D2 / (2 * tau ** 2), -1)
        errs.append(float((wrap(w @ inc - inc) ** 2).sum(-1).mean()))
    return float(taus[int(np.argmin(errs))]), errs
