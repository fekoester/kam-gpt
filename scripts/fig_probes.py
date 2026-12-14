"""Probe summary figure: score per layer vs fixed-window controls, for each target, at t = 127,
plus the best layer's score per K bin. Reads runs/<name>/probes.json.

Usage: python scripts/fig_probes.py runs/pilot_Kgiven
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

run = sys.argv[1]; name = os.path.basename(run.rstrip('/'))
r = json.load(open(os.path.join(run, 'probes.json')))
root = os.path.join(os.path.dirname(__file__), '..')
targets = [('class', 'balanced accuracy'), ('winding', 'R²'), ('action', 'R² (rotational)'),
           ('logftle', 'R²'), ('K', 'R²')]
layers = sorted({int(k.split('|')[0]) for k in r if k.split('|')[0].isdigit()})
ctrl = ['win1', 'win8', 'win32']
t = 127
fig, ax = plt.subplots(2, len(targets), figsize=(4 * len(targets), 7.5))
for j, (tg, lab) in enumerate(targets):
    a = ax[0, j]
    ys = [r.get(f'{l}|{t}|{tg}', {}).get('all', np.nan) for l in layers]
    a.plot(layers, ys, 'o-', c='k', label='residual stream')
    for c, col in zip(ctrl, ['#a0aec0', '#718096', '#2d3748']):
        v = r.get(f'{c}|{t}|{tg}', {}).get('all', np.nan)
        a.axhline(v, c=col, ls='--', label=f'control: last {c[3:]} obs' + (' + K' if 'K' not in tg else ''))
    a.set_xticks(layers); a.set_xlabel('layer (0 = embedding)'); a.set_ylabel(lab)
    a.set_title(f'{tg}  (t = {t})'); a.set_ylim(min(0, np.nanmin(ys)) if tg != 'class' else 0.3, 1.02)
    if j == 0:
        a.legend(fontsize=7, loc='lower left')
    a = ax[1, j]
    best = max(layers, key=lambda l: r.get(f'{l}|{t}|{tg}', {}).get('all', -9))
    d = r.get(f'{best}|{t}|{tg}', {})
    kb = [k for k in d if k != 'all']
    a.bar(range(len(kb)), [d[k] for k in kb], color='k', alpha=0.7, label=f'layer {best}')
    dc = r.get(f'win32|{t}|{tg}', {})
    a.plot(range(len(kb)), [dc.get(k, np.nan) for k in kb], 's', c='tab:orange', label='control: last 32 obs')
    a.set_xticks(range(len(kb))); a.set_xticklabels([k[1:] for k in kb], rotation=30, fontsize=8)
    a.set_xlabel('K bin (K_c = 0.97)'); a.set_ylabel(lab); a.set_title(f'{tg}: by K')
    a.legend(fontsize=7)
fig.suptitle(f'{name}: linear probes vs fixed-window controls (held-out orbits)')
fig.tight_layout()
fig.savefig(os.path.join(root, 'figs', f'probes_{name}.png'), dpi=110)
print('saved')
