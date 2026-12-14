"""Greene's criterion on a transformer's CLOSED-LOOP (autoregressive) dynamics.

Autoregressive generation with a window of W points is a map on w in (T^2)^W:
    Phi(w) = (w_1, ..., w_{W-1}, w_{W-1} + g_theta(w)),     g = predicted increment at the last position.
A period-n orbit of the generator satisfies Phi^n(w) = w + (2 pi m lift). In such an orbit the window holds the
cycle itself, so a hidden-K model must infer K from the cycle (no external context). The monodromy is the
product of the step Jacobians (a shift plus one dense row block dg/dw, by reverse mode), so Newton and the
Floquet spectrum are exact. The residue uses the two leading Floquet multipliers (the physical pair; the
delay-coordinate directions carry the remaining multipliers).

Usage: THREADS=2 python scripts/analyze_greene_gpt_closed.py runs/<run> [W]
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.model import OrbitGPT
from kamgpt.stdmap import orbits, TWO_PI, K_C
from kamgpt.upo import continue_orbit, greene_Kc

torch.set_num_threads(int(os.environ.get('THREADS', 2)))
run = sys.argv[1]; name = os.path.basename(run.rstrip('/'))
W = int(sys.argv[2]) if len(sys.argv) > 2 else 64
root = os.path.join(os.path.dirname(__file__), '..')
ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
cfg = ck['cfg']
model = OrbitGPT(**cfg); model.load_state_dict(ck['model']); model.double().eval()
for p in model.parameters():
    p.requires_grad_(False)


def wrap(x):
    return torch.remainder(x + np.pi, TWO_PI) - np.pi


class Gen:
    def __init__(self, K):
        self.K = torch.tensor([float(K)], dtype=torch.float64) if cfg['use_K'] else None

    def g(self, w):
        """w: (W, 2) -> predicted increment at the last position (2,)."""
        return model(torch.remainder(w, TWO_PI)[None], self.K)[0, -1]

    def step(self, w):
        return torch.cat([w[1:], (w[-1] + self.g(w))[None]], 0)

    def step_jac(self, w):
        """Jacobian of the flattened step map (2W x 2W): shift + last block row."""
        wr = w.detach().clone().requires_grad_(True)
        g = self.g(wr)
        rows = [torch.autograd.grad(g[i], wr, retain_graph=(i == 0))[0].reshape(-1) for i in range(2)]
        D = 2 * W
        J = torch.zeros(D, D, dtype=torch.float64)
        J[:D - 2, 2:] = torch.eye(D - 2, dtype=torch.float64)        # shift
        J[D - 2:] = torch.stack(rows)                                  # d g / d w
        J[D - 2, D - 2] += 1; J[D - 1, D - 1] += 1                     # w_{W-1} + g
        return J

    def flow_mono(self, w, n):
        M = torch.eye(2 * W, dtype=torch.float64)
        for _ in range(n):
            with torch.enable_grad():
                J = self.step_jac(w)
            M = J @ M
            with torch.no_grad():
                w = self.step(w)
        return w, M

    def newton(self, w0, n, iters=30, tol=1e-10, max_step=0.2):
        w = w0.clone()
        for it in range(iters):
            wn, M = self.flow_mono(w, n)
            G = wrap(wn - w).reshape(-1)
            ng = float(torch.linalg.norm(G))
            if ng < tol:
                break
            dz = torch.linalg.lstsq(M - torch.eye(2 * W, dtype=torch.float64), -G[:, None]).solution[:, 0]
            s = float(torch.linalg.norm(dz)) / np.sqrt(W)
            if s > max_step:
                dz = dz * (max_step / s)
            w = w + dz.view(W, 2)
        wn, M = self.flow_mono(w, n)
        return w, M, float(torch.linalg.norm(wrap(wn - w))), float((wn[-1, 0] - w[-1, 0]) / TWO_PI)


gk = greene_Kc(kmax=9)
fams = [(m, n, q0, Kn) for (m, n, q0, Kn) in gk if 5 <= n <= 34]
Ks = np.round(np.concatenate([np.arange(0.6, 0.9, 0.1), np.arange(0.90, 1.05 + 1e-9, 0.01), [1.1, 1.2]]), 3)
rows = []
t0 = time.time()
for K in Ks:
    gen = Gen(K)
    for (m, n, q0, Kn) in fams:
        P, R, E = continue_orbit(q0, m, n, np.array([K]), dk_max=0.0025)
        row = dict(K=float(K), m=m, n=n, R_true=float(R[0]), ok=False)
        if np.isfinite(P[0]):
            cyc = orbits(np.array([q0]), np.array([P[0]]), np.array([K]), W + n)[0]   # lifted true cycle
            w0 = torch.as_tensor(cyc[:W])
            w, M, g, wn = gen.newton(w0, n)
            ok = g < 1e-7 and abs(wn - round(wn)) < 1e-3 and (round(wn) - m) % n == 0
            row.update(G=g, winding=wn, ok=bool(ok))
            if ok:
                mu = np.linalg.eigvals(M.numpy()); mu = mu[np.argsort(-np.abs(mu))]
                tr = float(np.real(mu[0] + mu[1])); det = float(np.real(mu[0] * mu[1]))
                row.update(R_raw=(2 - tr) / 4, R_learned=(2 * np.sqrt(abs(det)) - tr) / 4, det=det,
                           gap=float(np.abs(mu[2]) / np.abs(mu[1])),
                           dz=float(torch.linalg.norm(wrap(w - w0)) / np.sqrt(W)))
        rows.append(row)
    print(f'K={K} ok={sum(r["ok"] for r in rows if r["K"] == K)}/{len(fams)} '
          + ' '.join(f'{r["m"]}/{r["n"]}:{r.get("R_learned", np.nan):.3f}({r["R_true"]:.3f})' for r in rows if r['K'] == K)
          + f' {time.time() - t0:.0f}s', flush=True)

summary = []
for (m, n, q0, Kn) in fams:
    rr = [r for r in rows if r['n'] == n and r['ok'] and r['R_learned'] > 0]
    x = np.array([r['K'] for r in rr]); Rv = np.array([r['R_learned'] for r in rr])
    lr = np.array([np.log(r['R_learned'] / r['R_true']) for r in rr if r['R_true'] > 0])
    w = np.abs(x - Kn) < 0.03
    Kx = np.nan
    if w.sum() >= 3:
        co = np.linalg.lstsq(np.stack([x[w], np.ones(w.sum())], 1), np.log(Rv[w]), rcond=None)[0]
        if co[0] > 0:
            Kx = float((np.log(0.25) - co[1]) / co[0])
    dets = [r['det'] for r in rr]
    summary.append(dict(m=m, n=n, K_n_true=Kn, K_n_theta=Kx, n_ok=len(rr), n_tot=sum(r['n'] == n for r in rows),
                        log_ratio_median=float(np.median(lr)) if len(lr) else np.nan,
                        det_median=float(np.median(dets)) if dets else np.nan))
    print(summary[-1], flush=True)
json.dump(dict(rows=rows, summary=summary, W=W), open(os.path.join(run, 'greene_closed.json'), 'w'), indent=1)

Kfine = np.arange(0.55, 1.25, 0.0025)
cols = plt.cm.viridis(np.linspace(0, 0.9, len(fams)))
fig, ax = plt.subplots(figsize=(7, 5))
for (m, n, q0, Kn), col, d in zip(fams, cols, summary):
    P, R, E = continue_orbit(q0, m, n, Kfine, dk_max=0.0025)
    ax.semilogy(Kfine, np.abs(R), color=col, lw=1)
    rr = [r for r in rows if r['n'] == n and r['ok']]
    ax.semilogy([r['K'] for r in rr], np.abs([r['R_learned'] for r in rr]), 'o', ms=4, color=col,
                label=f'{m}/{n}: K_n^θ = {d["K_n_theta"]:.4f} (true {Kn:.4f})')
ax.axhline(0.25, color='k', ls=':', lw=0.8); ax.axvline(K_C, color='r', ls='--', lw=0.8)
ax.set_xlabel('K of the cycle'); ax.set_ylabel('|residue|'); ax.legend(fontsize=7)
ax.set_title(f'{name}: closed-loop (window {W}) golden residues; lines = true map', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', f'greene_closed_{name}.png'), dpi=130, bbox_inches='tight')
print('done', time.time() - t0)
