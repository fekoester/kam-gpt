"""Approach to criticality on a learned map: golden approximants up to 89/144 on a fine K grid near K_c.

For a K-given model (no K-inference scatter) we compute, for K in a 2.5e-4 grid around K_c, the elliptic
m/n = F_k/F_{k+1} orbits of the learned map F_c (batched Newton, seeds from the true symmetric orbit) and their
residues, and compare with the exact standard map:
  - K_n^theta: crossing R_n^theta(K) = 1/4 (linear interpolation of log R between grid points)
  - successive-difference ratios (K_{n} - K_{n-1}) / (K_{n+1} - K_{n})
  - extrapolated K_c^theta from the last two crossings with the measured ratio.

Usage: THREADS=1 python scripts/analyze_critical.py runs/<K-given run> [n_ctx]
Writes runs/<run>/critical.json and figs/critical_<run>.png.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.maps import map_factory
from kamgpt.stdmap import orbits, TWO_PI, K_C
from kamgpt.upo import continue_orbit, greene_Kc

torch.set_num_threads(int(os.environ.get('THREADS', 1)))
run = sys.argv[1]; name = os.path.basename(run.rstrip('/'))
tag = os.environ.get('CRIT_TAG', '')
n_ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 2
root = os.path.join(os.path.dirname(__file__), '..')
make_map, use_K, desc = map_factory(run)
assert use_K, 'meant for K-given models'
t0 = time.time()

KMAX = int(os.environ.get('CRIT_KMAX', 11))           # 11 -> up to 89/144
gk = [g for g in greene_Kc(kmax=KMAX) if g[1] >= 5]
Kpath = np.round(np.concatenate([np.arange(0.0, 0.965, 0.0025), np.arange(0.965, 0.9781, 0.00025)]), 6)
Ptrue, Rtrue = {}, {}
for (m, n, q0, Kn) in gk:
    P, R, E = continue_orbit(q0, m, n, Kpath, dk_max=0.0025)
    Ptrue[n], Rtrue[n] = P, R
print('true K_n', [(m, n, round(Kn, 7)) for (m, n, q0, Kn) in gk], f'{time.time() - t0:.0f}s', flush=True)

Kgrid = np.round(np.arange(float(os.environ.get('CRIT_KLO', 0.9690)), float(os.environ.get('CRIT_KHI', 0.97401)),
                           0.00025), 6)


def contexts(K, k, seed):
    rng = np.random.default_rng(seed)
    return [orbits(rng.uniform(0, TWO_PI, 1), rng.uniform(0, TWO_PI, 1), np.array([K]), 64)[0] for _ in range(k)]


def winding(lm, z, n):
    w = torch.as_tensor(z, dtype=torch.float64).view(1, 2)
    with torch.no_grad():
        for _ in range(n):
            w = lm.F(w)
    return float((w[0, 0] - z[0]) / TWO_PI)


rows = []
for K in Kgrid:
    for ci, c in enumerate(contexts(K, n_ctx, seed=int(K * 1e5))):
        lm = make_map(c, K)
        for (m, n, q0, Kn) in gk:
            i = int(np.argmin(np.abs(Kpath - K)))
            p_s = Ptrue[n][i]
            if not np.isfinite(p_s):
                continue
            seeds = orbits(np.array([q0]), np.array([p_s]), np.array([K]), n)[0][:: max(1, n // 4)][:4]
            Zs, Rs, Gs, Ms, oks = lm.periodic_orbits(np.mod(seeds, TWO_PI), n, iters=80)
            best = None
            for z, Rl, M, ok in zip(Zs, Rs, Ms, oks):
                if not ok:
                    continue
                wn = winding(lm, z, n)
                if abs(wn - round(wn)) < 1e-3 and (round(wn) - m) % n == 0 and Rl > 0:
                    best = float(Rl); break
            rows.append(dict(K=float(K), ctx=ci, m=m, n=n, R=best, R_true=float(Rtrue[n][i])))
    print(f'K={K} {time.time() - t0:.0f}s', flush=True)


def crossing(Ks, R):
    """First K where log R crosses log 1/4 upward (linear interpolation)."""
    Ks, R = np.asarray(Ks), np.asarray(R, dtype=float)
    ok = np.isfinite(R) & (R > 0)
    Ks, y = Ks[ok], np.log(R[ok]) - np.log(0.25)
    for j in range(len(y) - 1):
        if y[j] < 0 <= y[j + 1]:
            return float(Ks[j] - y[j] * (Ks[j + 1] - Ks[j]) / (y[j + 1] - y[j]))
    return np.nan


res = []
for (m, n, q0, Kn) in gk:
    Kl, Rl = [], []
    for K in Kgrid:
        v = [r['R'] for r in rows if r['n'] == n and r['K'] == K and r['R'] is not None]
        Kl.append(K); Rl.append(np.exp(np.mean(np.log(v))) if v else np.nan)
    per_ctx = [crossing(Kgrid, [next((r['R'] for r in rows if r['n'] == n and r['K'] == K and r['ctx'] == ci), None)
                                or np.nan for K in Kgrid]) for ci in range(n_ctx)]
    Kt = crossing(Kgrid, Rl)
    Ktrue_grid = crossing(Kpath[(Kpath >= Kgrid[0]) & (Kpath <= Kgrid[-1])],
                          Rtrue[n][(Kpath >= Kgrid[0]) & (Kpath <= Kgrid[-1])])
    found = sum(r['R'] is not None for r in rows if r['n'] == n)
    res.append(dict(m=m, n=n, K_n_true=float(Kn), K_n_theta=Kt, K_n_theta_ctx=per_ctx, K_n_true_grid=Ktrue_grid,
                    found=found, total=len(Kgrid) * n_ctx))
    print(m, n, f'true {Kn:.6f}  learned {Kt:.6f}  diff {Kt - Kn:+.2e}  ctx {np.round(per_ctx, 6)}  '
                f'found {found}/{len(Kgrid) * n_ctx}', flush=True)


def ratios(K):
    d = np.diff(K)
    return [float(-d[i] / d[i + 1]) for i in range(len(d) - 1)]


Kt = np.array([r['K_n_theta'] for r in res]); Ktr = np.array([r['K_n_true'] for r in res])
rt, rl = ratios(Ktr), ratios(Kt)
print('ratios true   ', np.round(rt, 3))
print('ratios learned', np.round(rl, 3))


def extrap(K, r):
    return float(K[-1] + (K[-2] - K[-1]) / (1 + r))


ok = np.isfinite(Kt)
Kc_l = extrap(Kt[ok], np.nanmean(rl[-3:])) if ok.sum() >= 3 else np.nan
Kc_t = extrap(Ktr, np.mean(rt[-3:]))
print(f'K_c extrapolated: learned {Kc_l:.6f}  true-from-K_n {Kc_t:.6f}  (K_C = {K_C})')
json.dump(dict(desc=desc, Kgrid=Kgrid.tolist(), rows=rows, res=res, ratios_true=rt, ratios_learned=rl,
               Kc_learned=Kc_l, Kc_true_extrap=Kc_t), open(os.path.join(run, f'critical{tag}.json'), 'w'))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
cols = plt.cm.viridis(np.linspace(0, 0.9, len(gk)))
for (m, n, q0, Kn), col in zip(gk, cols):
    sel = (Kpath >= Kgrid[0] - 1e-9) & (Kpath <= Kgrid[-1] + 1e-9)
    ax[0].semilogy(Kpath[sel], Rtrue[n][sel], '-', color=col, lw=1)
    pts = [(r['K'], r['R']) for r in rows if r['n'] == n and r['R'] is not None]
    if pts:
        ax[0].semilogy(*zip(*pts), '.', color=col, ms=4, label=f'{m}/{n}')
ax[0].axhline(0.25, color='k', ls=':', lw=0.8); ax[0].axvline(K_C, color='r', ls='--', lw=0.8)
ax[0].set(xlabel='K', ylabel='elliptic residue', title=f'{name}: residues near K_c (lines true, dots learned)')
ax[0].legend(fontsize=7, ncol=2)
ns = [r['n'] for r in res]
ax[1].semilogy(ns, np.abs(Ktr - K_C), 'o-k', label='|K_n - K_c| true')
ax[1].semilogy(ns, np.abs(Kt - Kc_l), 's--', color='C1', label='|K_n^θ - K_c^θ| learned')
ax[1].semilogy(ns, np.abs(Kt - Ktr) + 1e-8, '^:', color='C3', label='|K_n^θ - K_n|')
ax[1].set_xscale('log')
ax[1].set(xlabel='period n', ylabel='ΔK', title=f'approach to K_c: K_c^θ = {Kc_l:.6f} vs {K_C:.6f}')
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(root, 'figs', f'critical_{name}{tag}.png'), dpi=130)
print('saved', f'{time.time() - t0:.0f}s')
