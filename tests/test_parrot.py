"""Parrot baseline: copies the context orbit's increments; near-exact on a dense context, area-defective off it."""
import numpy as np
import torch

from kamgpt.parrot import ParrotMap, loo_tau
from kamgpt.learned_map import wrap
from kamgpt.stdmap import orbits


def test_parrot_exact_on_support_and_tau_small():
    torch.set_num_threads(1)
    K = 1.4
    ctx = orbits(np.array([0.3]), np.array([2.0]), np.array([K]), 2000)[0]
    tau, _ = loo_tau(ctx)
    pm = ParrotMap(ctx, tau)
    z = torch.as_tensor(np.mod(ctx[1000:1010], 2 * np.pi))
    p = z[:, 1] + K * torch.sin(z[:, 0]); Ft = torch.stack([z[:, 0] + p, p], 1)
    with torch.no_grad():
        err = torch.linalg.norm(wrap(pm.F(z) - Ft), dim=-1)
    assert tau < 0.2
    assert float(err.max()) < 0.1  # a context point itself is in the support: near-exact copy
