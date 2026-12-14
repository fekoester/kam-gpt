"""Entropy-rate analysis for a tokenized run: per-position cross-entropy of the model vs the Bayes-optimal
particle-filter oracle vs Pesin (FTLE), split by orbit class and by K.

Usage: python scripts/analyze_entropy.py runs/pilot_Kgiven
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.stdmap import orbits
from kamgpt.data import tokenize
from kamgpt.oracle import oracle_ce

run = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), '..')
args = json.load(open(os.path.join(run, 'log.json')))  # just to check it exists
ev = dict(np.load(os.path.join(root, 'data', 'eval_grid.npz')))
ce_m = np.load(os.path.join(run, 'eval_ce.npy')).astype(float)  # (N, T)
N, T = ce_m.shape
nb = 32
orc_path = os.path.join(root, 'data', f'oracle_ce_nb{nb}_T{T}.npy')
if os.path.exists(orc_path):
    ce_o = np.load(orc_path)
else:
    Z = orbits(ev['q0'], ev['p0'], ev['K'], T + 1)
    ce_o, rs = oracle_ce(tokenize(Z, nb), ev['K'], nb, 20000)
    print('oracle restarts per orbit:', rs.mean())
    np.save(orc_path, ce_o)

names = ['rotational', 'island', 'chaotic']
cols = ['#2b6cb0', '#38a169', '#c53030']
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
t = np.arange(1, T + 1)
summary = {}
for k in range(3):
    s = ev['kind'] == k
    if not s.any():
        continue
    ax[0].loglog(t, ce_m[s].mean(0), c=cols[k], label=f'model, {names[k]} (n={s.sum()})')
    ax[0].loglog(t, ce_o[s].mean(0), c=cols[k], ls='--', label=f'Bayes oracle, {names[k]}')
    summary[names[k]] = dict(model_last32=ce_m[s, -32:].mean(), oracle_last32=ce_o[s, -32:].mean(),
                             ftle=ev['ftle'][s].mean())
lam = ev['ftle'][ev['kind'] == 2].mean()
ax[0].axhline(lam, c='k', ls=':', label='mean λ+ (chaotic, Pesin)')
ax[0].set_xlabel('context length t'); ax[0].set_ylabel('cross-entropy (nats / step)')
ax[0].set_title('next-cell cross-entropy vs context'); ax[0].legend(fontsize=7)

# per-K plateau on chaotic orbits vs lambda
Ks = np.unique(ev['K'])
rows = []
for K in Ks:
    s = (ev['K'] == K) & (ev['kind'] == 2)
    r = (ev['K'] == K) & (ev['kind'] < 2)
    rows.append([K, ce_m[s, -32:].mean() if s.any() else np.nan, ce_o[s, -32:].mean() if s.any() else np.nan,
                 ev['ftle'][s].mean() if s.any() else np.nan,
                 ce_m[r, -32:].mean() if r.any() else np.nan, ce_o[r, -32:].mean() if r.any() else np.nan])
rows = np.array(rows)
ax[1].plot(rows[:, 0], rows[:, 1], 'o-', c='#c53030', label='model (chaotic)')
ax[1].plot(rows[:, 0], rows[:, 2], 's--', c='#c53030', mfc='none', label='oracle (chaotic)')
ax[1].plot(rows[:, 0], rows[:, 3], 'k:', marker='x', label='mean FTLE (chaotic)')
ax[1].plot(rows[:, 0], rows[:, 4], 'o-', c='#38a169', label='model (regular)')
ax[1].plot(rows[:, 0], rows[:, 5], 's--', c='#38a169', mfc='none', label='oracle (regular)')
ax[1].axvline(0.9716, c='0.5', ls=':')
ax[1].set_xlabel('K'); ax[1].set_ylabel('CE, last 32 positions (nats/step)')
ax[1].set_title('plateau vs K'); ax[1].legend(fontsize=7)

# per-orbit: model excess over oracle vs FTLE
exc = ce_m[:, -32:].mean(1) - ce_o[:, -32:].mean(1)
for k in range(3):
    s = ev['kind'] == k
    ax[2].scatter(np.maximum(ev['ftle'][s], 1e-5), exc[s], s=3, c=cols[k], label=names[k])
ax[2].set_xscale('log'); ax[2].axhline(0, c='k', lw=0.5)
ax[2].set_xlabel('FTLE'); ax[2].set_ylabel('model − oracle CE (last 32)')
ax[2].set_title('per-orbit excess cross-entropy'); ax[2].legend(fontsize=7, markerscale=4)
fig.tight_layout()
name = os.path.basename(run.rstrip('/'))
fig.savefig(os.path.join(root, 'figs', f'entropy_{name}.png'), dpi=110)
np.savetxt(os.path.join(run, 'plateau_vsK.txt'), rows, fmt='%.4f',
           header='K model_chaos oracle_chaos ftle_chaos model_regular oracle_regular')
print(json.dumps({k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in summary.items()}, indent=1))
print(rows.round(4))
