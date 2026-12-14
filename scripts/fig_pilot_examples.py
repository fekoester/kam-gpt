"""Visual sanity check of a tokenized run: training curves, and for three example orbits (rotational,
island, chaotic) at one K, the orbit, the model's vs the oracle's per-step cross-entropy, and the model's
predicted next-cell distribution at a late position, compared with the oracle's.

Usage: python scripts/fig_pilot_examples.py runs/pilot_Kgiven [K]
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.model import OrbitGPT
from kamgpt.stdmap import orbits, TWO_PI
from kamgpt.data import tokenize, bin_centres

torch.set_num_threads(int(os.environ.get('THREADS', 1)))
run = sys.argv[1]
Ksel = float(sys.argv[2]) if len(sys.argv) > 2 else 0.97
root = os.path.join(os.path.dirname(__file__), '..')
name = os.path.basename(run.rstrip('/'))
ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
model = OrbitGPT(**ck['cfg']).eval(); model.load_state_dict(ck['model'])
nb, T = ck['cfg']['nb'], ck['cfg']['T']
ev = dict(np.load(os.path.join(root, 'data', 'eval_grid.npz')))
ce_o = np.load(os.path.join(root, 'data', f'oracle_ce_nb{nb}_T{T}.npy'))
ce_m = np.load(os.path.join(run, 'eval_ce.npy'))
log = json.load(open(os.path.join(run, 'log.json')))

# ---- training curves
fig, ax = plt.subplots(figsize=(6.5, 4.2))
steps = [r['step'] for r in log]
cols = {'rot': '#2b6cb0', 'isl': '#38a169', 'chaos': '#c53030'}
lab = {'rot': 'rotational', 'isl': 'island', 'chaos': 'chaotic'}
for k in cols:
    ax.plot(steps, [r[k + '_last32'] for r in log], 'o-', c=cols[k], label=f'model, {lab[k]}')
orc = {'rot': ce_o[ev['kind'] == 0, -32:].mean(), 'isl': ce_o[ev['kind'] == 1, -32:].mean(),
       'chaos': ce_o[ev['kind'] == 2, -32:].mean()}
for k in cols:
    ax.axhline(orc[k], c=cols[k], ls='--', lw=1)
ax.set_yscale('log'); ax.set_xlabel('training step (64 orbits × 128 steps each)')
ax.set_ylabel('CE, last 32 positions (nats/step)')
ax.set_title(f'{name}: training curves (dashed = Bayes oracle)')
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(root, 'figs', f'training_{name}.png'), dpi=120)

# ---- example orbits
rng = np.random.default_rng(3)
picks = []
for k in (0, 1, 2):
    idx = np.where((ev['K'] == Ksel) & (ev['kind'] == k))[0]
    if len(idx) == 0:
        idx = np.where(ev['kind'] == k)[0]
    picks.append(rng.choice(idx))
t_show = 100
fig, ax = plt.subplots(3, 4, figsize=(18, 12.5))
for r, i in enumerate(picks):
    K = ev['K'][i]
    Z = orbits(ev['q0'][i:i + 1], ev['p0'][i:i + 1], ev['K'][i:i + 1], T + 1)
    tok = tokenize(Z, nb)
    zin = torch.tensor(bin_centres(tok[:, :-1], nb), dtype=torch.float32)
    with torch.no_grad():
        lg = model(zin, torch.tensor([K], dtype=torch.float32))[0]
    prob = torch.softmax(lg[t_show], -1).view(nb, nb).numpy()
    # background: long orbit for context
    bg = np.mod(orbits(ev['q0'][i:i + 1], ev['p0'][i:i + 1], ev['K'][i:i + 1], 3000)[0], TWO_PI)
    zt = np.mod(Z[0], TWO_PI)
    kind = ['rotational', 'island', 'chaotic'][ev['kind'][i]]
    a = ax[r, 0]
    a.scatter(bg[:, 0], bg[:, 1], s=0.3, c='0.75')
    a.plot(zt[:T, 0], zt[:T, 1], '.', ms=3, c=list(cols.values())[ev['kind'][i]])
    a.plot(zt[t_show + 1, 0], zt[t_show + 1, 1], 'k*', ms=12)
    a.set_xlim(0, TWO_PI); a.set_ylim(0, TWO_PI); a.set_xlabel('q'); a.set_ylabel('p')
    a.set_title(f'{kind} orbit, K={K}, FTLE={ev["ftle"][i]:.3g}\ngrey: 3000 steps, colour: 128 seen, ★: target t={t_show+1}')
    a = ax[r, 1]
    a.semilogy(np.arange(1, T + 1), ce_m[i], c='k', lw=1, label='model')
    a.semilogy(np.arange(1, T + 1), np.maximum(ce_o[i], 1e-4), c='tab:orange', lw=1, label='Bayes oracle')
    a.axhline(max(ev['ftle'][i], 1e-4), c='r', ls=':', label='FTLE')
    a.axvline(t_show, c='0.6', ls='--', lw=0.8)
    a.set_xlabel('position t'); a.set_ylabel('CE of true next cell (nats)')
    a.set_title('per-step surprise'); a.legend(fontsize=8)
    a = ax[r, 2]
    ext = [0, TWO_PI, 0, TWO_PI]
    im = a.imshow(np.log10(prob.T + 1e-6), origin='lower', extent=ext, cmap='viridis', vmin=-4, vmax=0)
    a.plot(zt[t_show + 1, 0], zt[t_show + 1, 1], 'r*', ms=12)
    a.set_title(f'model: log10 P(next cell) at t={t_show}'); plt.colorbar(im, ax=a)
    a.set_xlabel('q'); a.set_ylabel('p')
    # zoom around the target
    a = ax[r, 3]
    qc, pc = divmod(tok[0, t_show + 1], nb)
    w = 4
    qs = [(qc + d) % nb for d in range(-w, w + 1)]; ps = [(pc + d) % nb for d in range(-w, w + 1)]
    sub = prob[np.ix_(qs, ps)]
    im = a.imshow(sub.T, origin='lower', cmap='magma', vmin=0, vmax=max(sub.max(), 1e-3))
    a.plot(w, w, 'c*', ms=14)
    a.set_title(f'zoom ±{w} cells around true next cell (★)\nP(true) = {prob[qc, pc]:.2f}')
    a.set_xticks([]); a.set_yticks([]); plt.colorbar(im, ax=a)
fig.tight_layout()
fig.savefig(os.path.join(root, 'figs', f'examples_{name}_K{Ksel}.png'), dpi=100)
print('saved')
