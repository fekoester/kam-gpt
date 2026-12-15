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


def test_bottleneck_paths_agree():
    """K-bottleneck model: the map depends on the context only through K_hat; the LearnedMap fast path, the full
    causal pass and the K-given readout are consistent, and the map is exactly area preserving."""
    import numpy as np
    from kamgpt.learned_map import LearnedMap
    torch.manual_seed(0)
    m = OrbitGPT(d=32, n_layer=2, n_head=2, T=80, use_K=False, head='symp', bottleneck=True, d_dec=16)
    with torch.no_grad():
        m.Khead.weight.normal_(0, 0.1); m.dec[-1].weight.normal_(0, 0.2); m.dec[-1].bias.normal_(0, 0.2)
    ctx = np.random.default_rng(0).uniform(0, 2 * np.pi, (40, 2))
    lm = LearnedMap(m, ctx)
    z = torch.rand(30, 2, dtype=torch.float64) * 2 * np.pi
    fast = lm.F(z)
    lm.coef = None
    slow = lm.F(z)
    assert torch.allclose(fast, slow, atol=1e-12)
    # same K_hat -> same map, whatever the context
    seq = torch.as_tensor(ctx, dtype=torch.float64)[None]
    Kh = m.K_hat(m.blocks[-1](m.blocks[0](m.embed(seq))))[0][:, -1]
    lmK = LearnedMap(m, ctx[:5], K=float(Kh))
    assert torch.allclose(lmK.F(z), fast, atol=1e-12)
    assert np.abs(LearnedMap(m, ctx).logdet_field(12)).max() < 1e-9
    # train_outputs agrees with forward
    zz = torch.rand(3, 20, 2, dtype=torch.float64) * 6.28; K = torch.rand(3, dtype=torch.float64) + 0.5
    oh, ot, _, _ = m.train_outputs(zz, K)
    assert torch.allclose(oh, m(zz), atol=1e-12) and torch.allclose(ot, m(zz, K), atol=1e-12)


def test_bottleneck_detach_dec():
    torch.manual_seed(0)
    m = OrbitGPT(d=16, n_layer=1, n_head=2, T=10, use_K=False, head='symp', bottleneck=True, d_dec=8)
    with torch.no_grad():
        m.Khead.weight.normal_(0, 0.1); m.dec[-1].weight.normal_(0, 0.2)
    z = torch.rand(2, 10, 2) * 6.28; K = torch.rand(2) + 0.5
    oh, _, _, _ = m.train_outputs(z, K, detach_dec=True)
    oh.pow(2).sum().backward()
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in m.dec.parameters())
    assert m.Khead.weight.grad.abs().max() > 0
    oh2, _, _, _ = m.train_outputs(z, K)
    assert torch.allclose(oh, oh2)



def test_encoder_variants():
    """enc_trans / ratio / local heads: causal (K_hat_t unchanged by later points), paths agree, ratio head starts at K0."""
    import numpy as np
    from kamgpt.learned_map import LearnedMap
    for et, kh in [(True, 'direct'), (False, 'ratio'), (True, 'ratio'), (False, 'local')]:
        torch.manual_seed(0)
        m = OrbitGPT(d=32, n_layer=2, n_head=2, T=40, use_K=False, head='symp', bottleneck=True, d_dec=16,
                     enc_trans=et, khead=kh).double()
        z = torch.rand(2, 30, 2, dtype=torch.float64) * 6.28
        if kh in ('ratio', 'local'):
            assert torch.allclose(m._forward_bn(z, None, return_K=True)[1], torch.ones(2, 30, dtype=torch.float64))
        with torch.no_grad():
            for p in [m.Khead.weight, m.dec[-1].weight] + ([m.trans.weight] if et else []) + \
                     ([m.loc[-1].weight] if kh == 'local' else []):
                p.normal_(0, 0.2)
        _, Kh, _ = m._forward_bn(z, None, return_K=True)
        z2 = z.clone(); z2[:, 20:] = torch.rand(2, 10, 2, dtype=torch.float64) * 6.28
        _, Kh2, _ = m._forward_bn(z2, None, return_K=True)
        assert torch.allclose(Kh[:, :20], Kh2[:, :20], atol=1e-12) and not torch.allclose(Kh[:, 20:], Kh2[:, 20:])
        ctx = z[0].numpy()
        lm = LearnedMap(m, ctx); q = torch.rand(20, 2, dtype=torch.float64) * 6.28
        fast = lm.F(q); lm.coef = None
        assert torch.allclose(fast, lm.F(q), atol=1e-12)


def test_local_head_is_least_squares():
    """local head with the ideal statistics a = dp sin q_prev, b = sin^2 q_prev recovers K exactly from 2 points."""
    import math
    import numpy as np
    from kamgpt.stdmap import orbits
    m = OrbitGPT(d=32, n_layer=1, n_head=2, T=40, use_K=False, head='symp', bottleneck=True, d_dec=16,
                 khead='local').double()
    z = torch.tensor(orbits(np.array([0.7]), np.array([2.1]), np.array([0.83]), 6))
    prev = z[:, :-1]; dp = z[:, 1:, 1] - z[:, :-1, 1]
    b = torch.sin(prev[..., 0]) ** 2; a = dp * torch.sin(prev[..., 0])
    # feed (u, beta) = (a - b, softplus^-1(b)) with lam0 -> 0
    o = torch.stack([a - b, torch.log(torch.expm1(b))], -1)
    o = torch.cat([torch.zeros(1, 1, 2, dtype=o.dtype), o], 1)
    with torch.no_grad():
        m.lam0_raw.fill_(-40.0)
    Kh, _ = m._ratio(o, mask=(torch.arange(6) > 0).double())
    assert torch.allclose(Kh[:, 1:], torch.full((1, 5), 0.83, dtype=torch.float64), atol=1e-12)
