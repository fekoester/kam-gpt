"""Closed-loop (autonomous) generation: the evaluation used in the reservoir-computing literature.

From a context of L = 64 true points the model generates n_gen steps, feeding back its own predictions.
For the reservoir computer the full (r, z) state evolves; for a transformer the context window slides
(the last T-1 points are kept). We compare the generated portraits with the true map, and estimate the
largest Lyapunov exponent of the generator by twin-trajectory divergence (perturb the context's last point
by 1e-8, renormalise every step).

Usage: python scripts/analyze_closed_loop.py runs/A runs/B ...  -> figs/closed_loop.png, runs/closed_loop.json
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.stdmap import orbits, label_orbits, TWO_PI

torch.set_num_threads(int(os.environ.get('THREADS', 2)))
root = os.path.join(os.path.dirname(__file__), '..')
L, n_gen, n_traj = 64, 600, 24
Ks = (0.7, 0.97, 1.4)


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


class RCGen:
    def __init__(self, run):
        from kamgpt.rc import Reservoir, feats
        self.rc = Reservoir.from_state(dict(np.load(os.path.join(run, 'rc.npz'), allow_pickle=True)))
        self.feats = feats

    def generate(self, ctx, K, n):
        """ctx: (B, L, 2). Returns (B, n, 2) generated points."""
        rc = self.rc; B = ctx.shape[0]
        Kd = (K - 1.0)[:, None] * rc.w_K[None] if rc.use_K else 0.0
        r = np.zeros((B, rc.N)); z = None
        out = np.empty((B, n, 2))
        seq = list(np.moveaxis(ctx, 1, 0))
        for t in range(L + n - 1):
            z = seq[t] if t < L else out[:, t - L]
            u = self.feats(z)
            r = (1 - rc.leak) * r + rc.leak * np.tanh(r @ rc.A.T + u @ rc.W_in.T + Kd + rc.b)
            y = np.concatenate([r, u, np.ones((B, 1))], 1) @ rc.W_out.T
            nxt = np.mod(np.stack([np.arctan2(y[:, 1], y[:, 0]), np.arctan2(y[:, 3], y[:, 2])], 1), TWO_PI)
            if t >= L - 1:
                out[:, t - L + 1] = nxt
        return out


class GPTGen:
    def __init__(self, run):
        from kamgpt.model import OrbitGPT
        ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
        self.cfg = ck['cfg']
        self.m = OrbitGPT(**self.cfg).double().eval(); self.m.load_state_dict(ck['model'])
        self.m.double()

    @torch.no_grad()
    def generate(self, ctx, K, n):
        T = self.cfg['T']
        seq = torch.tensor(np.mod(ctx, TWO_PI), dtype=torch.float64)
        Kt = torch.tensor(K, dtype=torch.float64)
        out = []
        for _ in range(n):
            win = seq[:, -T:]
            g = self.m(win, Kt if self.cfg['use_K'] else None)[:, -1]
            nxt = torch.remainder(win[:, -1] + g, TWO_PI)
            out.append(nxt); seq = torch.cat([seq, nxt[:, None]], 1)
        return torch.stack(out, 1).numpy()


def contexts(K, seed=0):
    rng = np.random.default_rng(seed)
    q0 = rng.uniform(0, TWO_PI, 4 * n_traj); p0 = rng.uniform(0, TWO_PI, 4 * n_traj)
    lab = label_orbits(q0, p0, np.full(len(q0), K), N=5000)
    idx = np.concatenate([np.where(lab['kind'] == k)[0][:n_traj // 3] for k in (0, 1, 2)])
    idx = np.concatenate([idx, np.setdiff1d(np.arange(len(q0)), idx)])[:n_traj]
    o = orbits(q0[idx], p0[idx], np.full(len(idx), K), L + n_gen)
    return np.mod(o[:, :L], TWO_PI), np.mod(o[:, L:], TWO_PI), lab['kind'][idx]


def lyap_twin(gen, ctx, K, n=300, eps=1e-8):
    """Twin divergence of the generator: perturb the last context point and track separation (no renorm,
    fit the initial exponential phase while separation < 1e-3)."""
    c2 = ctx.copy(); c2[:, -1, 1] += eps
    a = gen.generate(ctx, np.full(len(ctx), K), n); b = gen.generate(c2, np.full(len(ctx), K), n)
    d = np.linalg.norm(wrap(a - b), axis=-1)
    lam = []
    for di in d:
        ok = np.where(di < 1e-3)[0]
        ok = ok[ok < np.argmax(di >= 1e-3)] if (di >= 1e-3).any() else ok
        if len(ok) > 10 and di[ok[-1]] > 0 and di[ok[0]] > 0:
            lam.append(np.polyfit(ok, np.log(di[ok]), 1)[0])
        else:
            lam.append(np.log(max(di[-1], 1e-300) / eps) / n)
    return np.array(lam)


runs = sys.argv[1:]
res = {}
fig, ax = plt.subplots(len(Ks), len(runs) + 1, figsize=(4 * (len(runs) + 1), 4 * len(Ks)), squeeze=False)
for i, K in enumerate(Ks):
    ctx, true_cont, kind = contexts(K)
    ax[i, 0].plot(true_cont[..., 0].ravel(), true_cont[..., 1].ravel(), ',', color='k', alpha=0.6)
    ax[i, 0].set_title(f'true map, K = {K} ({n_traj} orbits)')
    for j, run in enumerate(runs):
        name = os.path.basename(run.rstrip('/'))
        gen = RCGen(run) if os.path.exists(os.path.join(run, 'rc.npz')) else GPTGen(run)
        g = gen.generate(ctx, np.full(n_traj, K), n_gen)
        # short-horizon error and long-run statistics
        err = np.linalg.norm(wrap(g - true_cont), axis=-1)
        t_valid = np.array([np.argmax(e > 0.1) if (e > 0.1).any() else n_gen for e in err])
        lam = lyap_twin(gen, ctx, K)
        # fraction of generated points that leave the true orbit's p-band (regular orbits only): torus fidelity
        reg = kind < 2
        drift = float(np.median([np.ptp(g[b, :, 1]) / max(np.ptp(true_cont[b, :, 1]), 1e-3) for b in np.where(reg)[0]])) if reg.any() else np.nan
        res.setdefault(name, {})[str(K)] = dict(
            valid_steps_median=float(np.median(t_valid)), lam_twin_chaos=float(np.median(lam[kind == 2])) if (kind == 2).any() else np.nan,
            lam_twin_regular=float(np.median(lam[reg])) if reg.any() else np.nan, p_spread_ratio_regular=drift)
        print(name, K, res[name][str(K)], flush=True)
        ax[i, j + 1].plot(g[..., 0].ravel(), g[..., 1].ravel(), ',', color='C4', alpha=0.6)
        ax[i, j + 1].set_title(f'{name}: closed loop, K = {K}', fontsize=9)
for a in ax.ravel():
    a.set_xlim(0, TWO_PI); a.set_ylim(0, TWO_PI); a.set_xlabel('q'); a.set_ylabel('p')
fig.suptitle(f'closed-loop generation ({n_gen} steps after a {L}-step true context)', y=1.0)
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', 'closed_loop.png'), dpi=110, bbox_inches='tight')
jp = os.path.join(root, 'runs', 'closed_loop.json')
old = json.load(open(jp)) if os.path.exists(jp) else {}
old.update(res); json.dump(old, open(jp, 'w'), indent=1)
