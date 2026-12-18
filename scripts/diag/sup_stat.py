"""Control: supervised fit of the ideal LS statistics (dp sin q_prev, sin^2 q_prev) by the local-head MLP."""
import os, sys, math, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from kamgpt.model import fourier_features
from kamgpt.stdmap import orbits
torch.set_num_threads(1); torch.manual_seed(0)
nf = 4; d = int(sys.argv[1]) if len(sys.argv) > 1 else 128; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
net = nn.Sequential(nn.Linear(8 * nf + 2, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95))
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
rng = np.random.default_rng(0)
def batch(B=64):
    K = rng.uniform(0.5, 1.4, B)
    z = torch.tensor(orbits(rng.uniform(0, 2*np.pi, B), rng.uniform(0, 2*np.pi, B), K, 128), dtype=torch.float32)
    prev, cur = z[:, :-1], z[:, 1:]
    dz = torch.remainder(cur - prev + math.pi, 2*math.pi) - math.pi
    x = torch.cat([fourier_features(prev, nf), fourier_features(cur, nf), dz], -1)
    s = torch.sin(prev[..., 0]); y = torch.stack([dz[..., 1] * s, s * s], -1)
    return x, y, torch.tensor(K)
for it in range(steps):
    x, y, _ = batch()
    loss = ((net(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
with torch.no_grad():
    x, y, K = batch(512); o = net(x).double()
    a, b = o[..., 0], o[..., 1]
    rms = ((o - y.double()) ** 2).mean(0).mean(0).sqrt()
    Kh = a.cumsum(1) / b.cumsum(1)
    e = (Kh - K[:, None]).abs()
    print(f'd={d} steps={steps}: rms err a {rms[0]:.1e} b {rms[1]:.1e};  median |K_LS - K| at L=1,8,32,127:',
          ' '.join(f'{e[:, L-1].median():.1e}' for L in (1, 8, 32, 127)))
