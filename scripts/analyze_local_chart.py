"""Error of the learned map F_c(z) vs the true map T_K, as a function of distance r from the actual next state
z_L = T_K(z_{L-1}). In training z_t is always T(z_{t-1}), so inputs away from z_L are counterfactual.

Usage: python scripts/analyze_local_chart.py runs/A runs/B ...   -> runs/local_chart.json (merged), figs/local_chart.png
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.maps import map_factory
from kamgpt.stdmap import orbits, label_orbits, TWO_PI

torch.set_num_threads(int(os.environ.get('THREADS', 2)))
root = os.path.join(os.path.dirname(__file__), '..')
bins = np.array([0, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3.2])
mid = np.sqrt(np.maximum(bins[:-1], 1e-3) * bins[1:])


def T(z, K):
    p = z[:, 1] + K * np.sin(z[:, 0]); return np.stack([z[:, 0] + p, p], 1)


def wrapd(a):
    return (a + np.pi) % TWO_PI - np.pi


jpath = os.path.join(root, 'runs', 'local_chart.json')
res = json.load(open(jpath)) if os.path.exists(jpath) else {}
for run in sys.argv[1:]:
    name = os.path.basename(run.rstrip('/'))
    make_map, use_K, desc = map_factory(run)
    res[name] = {'desc': desc}
    for K in (0.7, 0.97, 1.4):
        acc = [[] for _ in bins[1:]]
        for seed in range(6):
            rng = np.random.default_rng(200 + seed)
            q0 = rng.uniform(0, TWO_PI, 400); p0 = rng.uniform(0, TWO_PI, 400)
            lab = label_orbits(q0, p0, np.full(400, K), N=5000)
            for kind in (0, 1, 2):
                idx = np.where(lab['kind'] == kind)[0]
                if len(idx) == 0:
                    continue
                i = idx[0]; L = 64
                o = orbits(q0[i:i + 1], p0[i:i + 1], np.array([K]), L + 1)[0]
                lm = make_map(o[:L], K)
                zs = np.mod(o[L], TWO_PI)
                r = np.concatenate([[0], np.logspace(-3.5, np.log10(3), 40)])
                ang = rng.uniform(0, TWO_PI, len(r))
                Z = zs[None] + r[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
                with torch.no_grad():
                    F = lm.F(torch.tensor(Z)).numpy()
                e = np.linalg.norm(wrapd(F - T(Z, K)), axis=1)
                for j, (a, b) in enumerate(zip(bins[:-1], bins[1:])):
                    acc[j] += list(e[(r >= a) & (r < b)])
        res[name][str(K)] = [float(np.median(x)) for x in acc]
        print(name, K, np.round(res[name][str(K)], 4), flush=True)
res['bins'] = bins.tolist()
json.dump(res, open(jpath, 'w'), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
runs = [k for k in res if k != 'bins']
for j, K in enumerate(('0.7', '0.97', '1.4')):
    for i, rn in enumerate(runs):
        if K in res[rn]:
            ax[j].loglog(mid, res[rn][K], 'o-', ms=4, color=f'C{i}', label=rn)
    ax[j].set_title(f'K = {K}'); ax[j].set_xlabel('distance r from the actual next state z_L')
ax[0].set_ylabel('median |F_c(z) - T_K(z)|'); ax[0].legend(fontsize=7)
fig.suptitle('learned map is a local chart: error vs distance from the training manifold', y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', 'local_chart.png'), dpi=130, bbox_inches='tight')
