"""The 'symp' head is exactly area preserving in z_t for a fixed context, and can represent the standard map."""
import numpy as np
import torch

from kamgpt.model import OrbitGPT
from kamgpt.learned_map import LearnedMap


def test_symp_head_area_preserving():
    torch.manual_seed(0); torch.set_num_threads(1)
    m = OrbitGPT(d=32, n_layer=1, n_head=2, T=16, use_K=False, head='symp')
    torch.nn.init.normal_(m.head.weight, std=0.3); torch.nn.init.normal_(m.head.bias, std=0.3)
    lm = LearnedMap(m, np.random.default_rng(0).uniform(0, 6.28, (8, 2)))
    ld = lm.logdet_field(16)
    assert np.median(np.abs(ld)) < 1e-9 and np.abs(ld).max() < 1e-6  # round-off with large random coefficients


def test_symp_head_represents_standard_map():
    torch.set_num_threads(1)
    m = OrbitGPT(d=32, n_layer=1, n_head=2, T=16, use_K=False, head='symp').double()
    K = 0.9
    with torch.no_grad():
        c = torch.zeros(m.n_shear, 2, 2, m.n_mode, dtype=torch.float64)
        c[-1, 0, 1, 0] = K  # last kick f(q) = K sin q, all else 0
        m.head.bias.copy_(c.flatten())
    z = torch.rand(1, 5, 2, dtype=torch.float64) * 6.28
    inc = m(z)
    p = z[..., 1] + K * torch.sin(z[..., 0]); q = z[..., 0] + p
    true_inc = torch.remainder(torch.stack([q, p], -1) - z + np.pi, 2 * np.pi) - np.pi
    assert torch.allclose(inc[:, 1:], true_inc[:, 1:], atol=1e-12)  # position 0 uses coef0


def test_learned_map_symp_fast_path():
    """LearnedMap's precomputed-coefficient path must equal the full transformer pass."""
    import numpy as np
    from kamgpt.learned_map import LearnedMap
    torch.manual_seed(0)
    m = OrbitGPT(d=32, n_layer=2, n_head=2, T=80, use_K=False, head='symp')
    with torch.no_grad():
        m.head.weight.normal_(0, 0.05); m.head.bias.normal_(0, 0.05)
    ctx = np.random.default_rng(0).uniform(0, 2 * np.pi, (64, 2))
    lm = LearnedMap(m, ctx)
    z = torch.rand(50, 2, dtype=torch.float64) * 2 * np.pi
    fast = lm.F(z)
    lm.coef = None
    slow = lm.F(z)
    assert torch.allclose(fast, slow, atol=1e-12)
