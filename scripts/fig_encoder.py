"""Encoder study figure: figs/encoder.png.

(a) in-context K inference vs context length L (runs/kinference.json)
(b) median |K_hat - K| at L = 127 during training (EVAL lines of runs_<run>.log)
(c) anatomy of the summed statistics: rms of sum_{s<=L} (a_s - K b_s) vs the iid prediction
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'diag'))
from anatomy import anatomy

root = os.path.join(os.path.dirname(__file__), '..')
R = lambda *p: os.path.join(root, *p)
kinf = json.load(open(R('runs', 'kinference.json')))
GREY = '#9a9a9a'
M = {  # key: (run, label, colour)
    'base': ('cont_symp_bnd_hiddenK', 'transformer, direct head', '#257de0'),
    'trans': ('cont_symp_bnd_trans_hiddenK', None, GREY),
    'ratio': ('cont_symp_bnd_ratio_hiddenK', 'transformer, ratio head', '#f47230'),
    'transratio': ('cont_symp_bnd_transratio_hiddenK', None, GREY),
    'local': ('cont_symp_bnd_local_hiddenK', 'per-transition statistic, 10k steps', '#f2a600'),
    'local100k': ('cont_symp_bnd_local100k_hiddenK', 'per-transition statistic, 100k steps', '#00b894'),
    'local512': ('cont_symp_bnd_local512_100k_hiddenK', 'per-transition, width 512, 100k', '#8e5bd0'),
    'local300k': ('cont_symp_bnd_local300k_hiddenK', 'per-transition statistic, 300k steps', '#5a3d00'),
    'refine': ('cont_symp_bnd_local300k_hiddenK_refine', 'decoder fit of K (300k model)', '#ee7fac'),
}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))

# (a)
Ls = [2, 4, 8, 16, 32, 64, 127]
grey_done = False
for key, (run, lab, col) in M.items():
    if run not in kinf:
        continue
    s = kinf[run]['summary']['all']
    y = [s[str(L)]['med_abs_dK'] for L in Ls]
    if col == GREY:
        ax[0].loglog(Ls, y, '-', color=col, lw=1.2, label=None if grey_done else 'transformer: transition inputs (± ratio)')
        grey_done = True
    else:
        ax[0].loglog(Ls, y, marker='o', color=col, lw=2, ms=3.5, label=lab, ls='--' if key == 'refine' else '-')
ax[0].set(xlabel='context length L', ylabel='median |K̂ − K|', title='(a) inferring the hidden K from context')
ax[0].set_ylim(2e-8, 0.4)
ax[0].legend(fontsize=7, frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.15))

# (b)
def evals(run):
    out = []
    p = R(f'runs_{run}.log')
    if not os.path.exists(p):
        return out
    for l in open(p):
        if l.startswith('EVAL'):
            d = json.loads(l[5:]); out.append((d['step'], d['medKerr_t127']))
    return sorted(dict(out).items())
grey_done = False
for key, (run, lab, col) in M.items():
    if key == 'refine':
        continue
    e = evals(run)
    if not e:
        continue
    st, y = np.array(e).T
    if col == GREY:
        ax[1].loglog(st, y, '-', color=col, lw=1.2, label=None if grey_done else 'transformer: transition inputs (± ratio)')
        grey_done = True
    else:
        ax[1].loglog(st, y, '-', color=col, lw=2, label=lab)
    ax[1].plot(st[-1], y[-1], 'o', color=col, ms=4)
ax[1].set(xlabel='training step (one-cycle LR schedule per run)', ylabel='median |K̂ − K| at L = 127',
          title='(b) encoder precision during training')
ax[1].legend(fontsize=7, frameon=False)

# (c)
for key in ('ratio', 'local', 'local100k', 'local300k'):
    run, lab, col = M[key]
    A = anatomy(R('runs', run))
    L = np.array(A['L'])
    ax[2].loglog(L, A['rms_cum_u'], '-', color=col, lw=2,
                 label=f"{lab}: corr(b, sin²q) = {A['corr_b_sin2']:.2f}")
    ax[2].loglog(L, A['iid_cum_u'], '--', color=col, lw=1)
ax[2].plot([], [], '--', color='#666666', lw=1, label='dashed: same per-token errors if independent (∝ √L)')
ax[2].set(xlabel='context length L', ylabel='rms of Σ_{s≤L} (a_s − K b_s)',
          title='(c) the summed statistics: telescoping, not averaging')
ax[2].legend(fontsize=7, frameon=False, loc='upper left')
fig.tight_layout()
fig.savefig(R('figs', 'encoder.png'), dpi=150, bbox_inches='tight')
print('saved figs/encoder.png')
