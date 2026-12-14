"""kamgpt.learned_map against a stub 'model' returning the exact standard-map increments."""
import numpy as np
import pytest
import torch

from kamgpt.learned_map import LearnedMap, wrap
from kamgpt.stdmap import label_orbits
from kamgpt.upo import residue_at

K = 0.97


class Exact(torch.nn.Module):
    def __init__(self, K):
        super().__init__()
        self.K = K
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, z, K=None):
        dp = self.K * torch.sin(z[..., 0])
        return torch.stack([wrap(z[..., 1] + dp), dp], -1)


@pytest.fixture(scope="module")
def lm():
    torch.set_num_threads(1)
    return LearnedMap(Exact(K), np.zeros((8, 2)))


def test_area_preserving(lm):
    assert np.abs(lm.logdet_field(32)).max() < 1e-12


def test_lyapunov_matches_ftle(lm):
    lam, _ = lm.lyapunov(torch.tensor([[0.1, 0.2]], dtype=torch.float64), 3000)
    L = label_orbits(np.array([0.1]), np.array([0.2]), np.full(1, K), N=1500)
    assert abs(lam[0, 0] + lam[0, 1]) < 1e-10           # lambda1 + lambda2 = <log det J> = 0
    assert abs(lam[0, 0] - L['ftle'][0]) < 0.02


@pytest.mark.parametrize("m,n", [(0, 1), (1, 3), (2, 5), (3, 8)])
def test_newton_residues(lm, m, n):
    R_true, p_true, _ = residue_at(np.pi, m, n, K)
    z, R, G, M, ok = lm.periodic_orbit([np.pi + 0.01, p_true + 0.01], n)
    assert ok and abs(R - R_true) < 1e-8


def test_kv_cache_matches_full_pass():
    import numpy as np
    import torch
    from kamgpt.model import OrbitGPT
    from kamgpt.learned_map import LearnedMap
    torch.manual_seed(0)
    for head, use_K in (('circ', False), ('circ', True), ('reg', False)):
        m = OrbitGPT(d=32, n_layer=2, n_head=4, T=80, use_K=use_K, head=head)
        ctx = np.random.default_rng(0).uniform(0, 2 * np.pi, (64, 2))
        lm = LearnedMap(m, ctx, K=0.9 if use_K else None)
        z = torch.rand(40, 2, dtype=torch.float64) * 2 * np.pi
        fast = lm.F(z)
        lm.kv = None
        slow = lm.F(z)
        assert torch.allclose(fast, slow, atol=1e-10), (head, use_K, (fast - slow).abs().max())
