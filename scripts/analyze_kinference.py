"""In-context inference of the hidden K: how fast does the learned map's effective kick strength converge?

For a context of length L (the first L states of an orbit at true K) the free point at position L defines a
map F_c. We fit K_eff(c) by least squares of the momentum increment against sin q on a 48x48 grid of the
torus (as in analyze_greene.py) and record
  - dK      = K_eff - K                                  (inference error)
  - shape   = rms over the grid of [F_c - T_{K_eff}]     (map error that a K shift cannot absorb)
as functions of L, K and orbit type (rotational / island / chaotic).

Information-theoretic reference: the data are deterministic, so a single step identifies K exactly
(K = dp / sin q) unless sin q ~ 0. Any slow convergence in L is a property of the learned inference algorithm.

Usage: THREADS=2 python scripts/analyze_kinference.py runs/<run> [runs/<run2> ...]
Writes runs/kinference.json (merged by run name) and figs/kinference.png.
"""
import sys, os, json, time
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
Ls = [1, 2, 4, 8, 16, 32, 64, 127]
Ks = [0.5, 0.7, 0.97, 1.2, 1.4]
n_per_kind = 6
KIND = {0: 'rot', 1: 'isl', 2: 'chaos'}

g = (np.arange(48) + 0.5) * TWO_PI / 48
Q, P = np.meshgrid(g, g, indexing='ij')
Zg = torch.tensor(np.stack([Q.ravel(), P.ravel()], 1))
S = np.sin(Q.ravel())


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


def fit(lm):
    with torch.no_grad():
        d = (lm.F(Zg) - Zg).numpy()
    dp = wrap(d[:, 1])
    Ke = float((dp * S).sum() / (S * S).sum())
    # residual against the standard map at K_eff: dp_true = Ke sin q, dq_true = p + Ke sin q (wrapped)
    dq_true = wrap(Zg[:, 1].numpy() + Ke * S)
    res = np.sqrt(np.mean(wrap(d[:, 0] - dq_true) ** 2 + (dp - Ke * S) ** 2))
    return Ke, float(res)


def contexts(K, seed):
    rng = np.random.default_rng(seed)
    q0, p0 = rng.uniform(0, TWO_PI, 400), rng.uniform(0, TWO_PI, 400)
    lab = label_orbits(q0, p0, np.full(400, K), N=5000)
    out = []
    for k in (0, 1, 2):
        idx = np.where(lab['kind'] == k)[0][:n_per_kind]
        for i in idx:
            out.append((k, orbits(q0[i:i + 1], p0[i:i + 1], np.array([K]), 128)[0]))
    return out


jpath = os.path.join(root, 'runs', 'kinference.json')
allres = json.load(open(jpath)) if os.path.exists(jpath) else {}
for run in sys.argv[1:]:
    name = os.path.basename(run.rstrip('/')) + os.environ.get('KINF_TAG', '')
    make_map, use_K, desc = map_factory(run)
    t0 = time.time()
    rows = []
    for K in Ks:
        for k, orb in contexts(K, seed=int(K * 1000) + 7):
            for L in Ls:
                lm = make_map(orb[:L], K)
                Ke, res = fit(lm)
                rows.append(dict(K=K, kind=k, L=L, K_eff=Ke, dK=Ke - K, shape=res))
        print(f'{name} K={K} {time.time() - t0:.0f}s', flush=True)
    summ = {}
    for kk in ('all', 0, 1, 2):
        sel = [r for r in rows if kk == 'all' or r['kind'] == kk]
        summ[str(kk)] = {str(L): dict(
            rms_dK=float(np.sqrt(np.mean([r['dK'] ** 2 for r in sel if r['L'] == L]))),
            med_abs_dK=float(np.median([abs(r['dK']) for r in sel if r['L'] == L])),
            med_shape=float(np.median([r['shape'] for r in sel if r['L'] == L])),
            n=len([r for r in sel if r['L'] == L])) for L in Ls}
    allres[name] = dict(desc=desc, use_K=use_K, rows=rows, summary=summ)
    for L in Ls:
        s = summ['all'][str(L)]
        print(f'  L={L:3d} rms dK={s["rms_dK"]:.4f} med|dK|={s["med_abs_dK"]:.4f} shape={s["med_shape"]:.4f}')
json.dump(allres, open(jpath, 'w'))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
cols = plt.cm.tab20(np.arange(20))
for i, (name, R) in enumerate(allres.items()):
    for kk, ls in (('0', ':'), ('1', '--'), ('2', '-')):
        sm = R['summary'][kk]
        x = [L for L in Ls if sm[str(L)]['n'] > 0]
        ax[0].loglog(x, [sm[str(L)]['med_abs_dK'] + 1e-6 for L in x], ls, color=cols[i % 20],
                     label=f'{name} ({KIND[int(kk)]})' if kk == '2' else None)
        ax[1].loglog(x, [sm[str(L)]['med_shape'] for L in x], ls, color=cols[i % 20])
    rows = R['rows']
    for K in Ks:
        sel = [r for r in rows if r['K'] == K and r['L'] == 64]
        ax[2].scatter(np.full(len(sel), K) + 0.01 * (i - len(allres) / 2), [r['dK'] for r in sel], s=6,
                      color=cols[i % 20])
ax[0].set(xlabel='context length L', ylabel='median |K_eff - K|', title='in-context inference of K')
ax[0].legend(fontsize=7)
ax[1].set(xlabel='context length L', ylabel='median rms |F_c - T_{K_eff}|',
          title='map error not absorbed by K (solid chaos, -- island, : rot)')
ax[2].axhline(0, color='k', lw=0.5)
ax[2].set(xlabel='true K', ylabel='K_eff - K at L = 64', title='bias / scatter at L = 64', ylim=(-0.1, 0.1))
plt.tight_layout()
plt.savefig(os.path.join(root, 'figs', 'kinference.png'), dpi=130)
print('saved')
