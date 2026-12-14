"""Sanity test of kamgpt.learned_map with a stub 'model' that returns the exact standard-map increments."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, torch
torch.set_num_threads(1)
from kamgpt.learned_map import LearnedMap, wrap
from kamgpt.upo import residue_at
from kamgpt.stdmap import label_orbits

class Exact(torch.nn.Module):
    def __init__(self, K): super().__init__(); self.K = K; self.w = torch.nn.Parameter(torch.zeros(1))
    def forward(self, z, K=None):
        dp = self.K * torch.sin(z[..., 0]); return torch.stack([wrap(z[..., 1] + dp), dp], -1)

K = 0.97
lm = LearnedMap(Exact(K), np.zeros((8, 2)))
print('max |log det J| :', np.abs(lm.logdet_field(32)).max())
z0 = torch.tensor([[3.0, 3.0], [0.1, 0.2]], dtype=torch.float64)
lam, _ = lm.lyapunov(z0, 3000)
L = label_orbits(np.array([3.0, 0.1]), np.array([3.0, 0.2]), np.full(2, K), N=1500)
print('Lyapunov (learned-map code):', lam.round(4), ' FTLE (numba truth):', L['ftle'].round(4))
for (m, n, q0) in [(0, 1, np.pi), (1, 3, np.pi), (2, 5, np.pi), (3, 8, np.pi)]:
    R_true, p_true, _ = residue_at(q0, m, n, K)
    z, R, G, M, ok = lm.periodic_orbit([q0 + 0.01, p_true + 0.01], n)
    print(f'{m}/{n}: R newton={R:.6f}  R true={R_true:.6f}  |G|={G:.1e} ok={ok}')
