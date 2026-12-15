"""Summary figure for the K-bottleneck models vs the earlier hidden-K / K-given transformers.

Reads runs/kinference.json, runs/local_chart.json and runs/<run>/greene*.json; writes figs/bottleneck.png.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = os.path.join(os.path.dirname(__file__), '..')
R = lambda *p: os.path.join(root, *p)
kinf = json.load(open(R('runs', 'kinference.json')))
chart = json.load(open(R('runs', 'local_chart.json')))

# one colour per model, fixed across panels (categorical slots in order)
C = {'old_nokick': '#f47230', 'old_kick': '#257de0', 'bn': '#00b894', 'bn_kick': '#f2a600',
     'refine': '#ee7fac', 'Kgiven': '#7a7a7a'}
LBL = {'old_nokick': 'hidden K, no kicks', 'old_kick': 'hidden K, 10% kicks',
       'bn': 'bottleneck, no kicks (encoder K̂)', 'bn_kick': 'bottleneck, kicks (encoder K̂)',
       'refine': 'bottleneck + decoder fit of K', 'Kgiven': 'K given'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

# (a) in-context inference
Ls = [1, 2, 4, 8, 16, 32, 64, 127]
for key, run in [('old_kick', 'cont_symp_kick_hiddenK'), ('bn', 'cont_symp_bnd_hiddenK'),
                 ('bn_kick', 'cont_symp_kick_bnd_hiddenK'), ('refine', 'cont_symp_kick_bnd_hiddenK_refine')]:
    s = kinf[run]['summary']['all']
    y = np.maximum([s[str(L)]['med_abs_dK'] for L in Ls], 1e-6)
    ax[0].loglog(Ls, y, '-o', color=C[key], lw=2, ms=4, label=LBL[key])
ax[0].axhline(1e-6, color='#bbbbbb', lw=0.6, ls=':')
ax[0].text(1.05, 1.4e-6, 'plot floor 1e-6', fontsize=7, color='#888888')
ax[0].set(xlabel='context length L', ylabel='median |K_eff − K|', title='(a) inferring the hidden K from context')
ax[0].legend(fontsize=7, frameon=False)

# (b) off-orbit error vs distance from the actual next state, K = 0.97
bins = np.array(chart['bins']); r = np.sqrt(np.maximum(bins[:-1], 1e-3) * bins[1:])
for key, run in [('old_nokick', 'cont_symp_hiddenK'), ('old_kick', 'cont_symp_kick_hiddenK'),
                 ('bn', 'cont_symp_bnd_hiddenK'), ('bn_kick', 'cont_symp_kick_bnd_hiddenK'),
                 ('Kgiven', 'cont_symp_kick_Kgiven')]:
    ax[1].loglog(r, chart[run]['0.97'], '-o', color=C[key], lw=2, ms=4, label=LBL[key])
ax[1].set(xlabel='distance r of the query point from the actual next state',
          ylabel='rms |F_c − T_K|', title='(b) map error off the orbit (K = 0.97)')
ax[1].legend(fontsize=7, frameon=False)

# (c) Greene thresholds of the learned map
for key, run, tag in [('old_kick', 'cont_symp_kick_hiddenK_30k', ''), ('refine', 'cont_symp_kick_bnd_hiddenK', '_refine'),
                      ('Kgiven', 'cont_symp_kick_Kgiven', '')]:
    g = json.load(open(R('runs', run, f'greene{tag}.json')))['summary']
    n = np.array([f['n'] for f in g]); d = np.array([f['K_n_theta_loglin'] - f['K_n_true'] for f in g])
    e = np.array([f['err_loglin'] for f in g]); e = np.where(e > 0.02, np.nan, e)
    lab = LBL[key] + (' (30k steps)' if key == 'old_kick' else '')
    ax[2].errorbar(n, d, yerr=e, fmt='-o', color=C[key], lw=2, ms=4, capsize=2, label=lab)
ax[2].axhline(0, color='#555555', lw=0.8)
ax[2].set_xscale('log'); ax[2].set_yscale('symlog', linthresh=1e-4)
ax[2].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax[2].set_xticks([5, 8, 13, 21, 34, 55]); ax[2].set_xticklabels(['3/5', '5/8', '8/13', '13/21', '21/34', '34/55'])
ax[2].set(xlabel='golden approximant m/n', ylabel='K_n^θ − K_n', title='(c) Greene thresholds of the learned map')
ax[2].legend(fontsize=7, frameon=False, loc='lower center')
fig.tight_layout()
fig.savefig(R('figs', 'bottleneck.png'), dpi=150, bbox_inches='tight')
print('saved figs/bottleneck.png')
