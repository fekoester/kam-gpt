"""Experiment 1: linear probes on the residual stream of a tokenized run.

Probe set: 20k labelled orbits, K ~ U[0.4, 1.6] (the training distribution). Split 70/30 by orbit.
For each layer l (0 = embedding) and context position t in POS, fit
  * class    : logistic regression, rotational / island / chaotic (ambiguous excluded); balanced accuracy
  * winding  : ridge on (cos 2pi w, sin 2pi w), regular orbits; R^2
  * action   : ridge on (cos I, sin I) for rotational circles (I is defined mod 2pi); R^2
  * log FTLE : ridge, all orbits; R^2
  * K        : ridge (only meaningful for hidden-K runs; for K-given runs it is a sanity check)
Controls (same targets): 'window-k' = Fourier features of the last k observed cells (k = 1, 8, 32), plus
(K, K^2, K^3) for K-given runs, i.e. what a fixed-window, non-learned representation carries.
Results are also broken down by K bin to track the KAM transition.

Usage: python scripts/probe.py runs/pilot_Kgiven
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler
from kamgpt.model import OrbitGPT, fourier_features
from kamgpt.data import make_split, tokenize, bin_centres
from kamgpt.stdmap import orbits

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
run = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), '..')
ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
model = OrbitGPT(**ck['cfg']).eval(); model.load_state_dict(ck['model'])
nb, T = ck['cfg']['nb'], ck['cfg']['T']
POS = [7, 31, 63, 127]

pp = os.path.join(root, 'data', 'probe_set.npz')
if os.path.exists(pp):
    ds = dict(np.load(pp))
else:
    ds = make_split(20000, (0.4, 1.6), seed=777)
    np.savez(pp, **ds)
N = len(ds['K'])
Z = orbits(ds['q0'], ds['p0'], ds['K'], T)
zin = torch.tensor(bin_centres(tokenize(Z, nb), nb), dtype=torch.float32)
Kt = torch.tensor(ds['K'], dtype=torch.float32)

feats = {}  # (layer, pos) -> (N, d)
with torch.no_grad():
    for s in range(0, N, 500):
        _, resid = model(zin[s:s + 500], Kt[s:s + 500], return_resid=True)
        for l, r in enumerate(resid):
            for t in POS:
                feats.setdefault((l, t), []).append(r[:, t].numpy())
feats = {k: np.concatenate(v) for k, v in feats.items()}
n_layers = len(resid)
ff = fourier_features(zin, 4).numpy()  # (N, T, 16)
Kcol = ds['K'][:, None] if ck['cfg'].get('use_K', True) else np.zeros((N, 0))
for k in (1, 8, 32):
    for t in POS:
        # controls get K too when the model is given K, so they are compared on equal information
        win = ff[:, max(0, t - k + 1):t + 1].reshape(N, -1)
        feats[(f'win{k}', t)] = np.concatenate([win, Kcol, Kcol ** 2, Kcol ** 3], 1)

rng = np.random.default_rng(0)
perm = rng.permutation(N); tr, te = perm[:int(0.7 * N)], perm[int(0.7 * N):]
kind, om, I = ds['kind'], ds['omega'], ds['action']
targets = {
    'class': (kind < 3, kind, 'clf'),
    'winding': (kind < 2, np.stack([np.cos(2 * np.pi * om), np.sin(2 * np.pi * om)], 1), 'reg'),
    'action': ((kind == 0) & np.isfinite(I), np.stack([np.cos(np.nan_to_num(I)), np.sin(np.nan_to_num(I))], 1), 'reg'),
    'logftle': (np.ones(N, bool), np.log10(np.maximum(ds['ftle'], 1e-5)), 'reg'),
    'K': (np.ones(N, bool), ds['K'], 'reg'),
}
Kbins = [(0.4, 0.7), (0.7, 0.9), (0.9, 1.05), (1.05, 1.3), (1.3, 1.6)]


def fit_eval(X, name):
    mask, y, kindt = targets[name]
    a, b = tr[mask[tr]], te[mask[te]]
    if len(a) < 50 or len(b) < 20:
        return None
    sc = StandardScaler().fit(X[a]); Xa, Xb = sc.transform(X[a]), sc.transform(X[b])
    if kindt == 'clf':
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced').fit(Xa, y[a])
        pred = clf.predict(Xb)
        score = lambda s: balanced_accuracy_score(y[b][s], pred[s]) if s.sum() > 20 and len(np.unique(y[b][s])) > 1 else np.nan
    else:
        reg = Ridge(alpha=1.0).fit(Xa, y[a]); pred = reg.predict(Xb)
        score = lambda s: r2_score(y[b][s], pred[s]) if s.sum() > 20 else np.nan
    out = {'all': float(score(np.ones(len(b), bool)))}
    for lo, hi in Kbins:
        s = (ds['K'][b] >= lo) & (ds['K'][b] < hi)
        out[f'K{lo}-{hi}'] = float(score(s))
    return out


res = {}
for key, X in feats.items():
    for name in targets:
        r = fit_eval(X, name)
        if r is not None:
            res[f'{key[0]}|{key[1]}|{name}'] = r
json.dump(res, open(os.path.join(run, 'probes.json'), 'w'), indent=1)

# compact table: score on 'all' per target, rows = representation, columns = position
reps = [l for l in range(n_layers)] + ['win1', 'win8', 'win32']
for name in targets:
    print(f'\n== {name}  (' + ('balanced acc' if name == 'class' else 'R^2') + ')   positions ' + str(POS))
    for rp in reps:
        row = [res.get(f'{rp}|{t}|{name}', {}).get('all', np.nan) for t in POS]
        print(f'{str(rp):>6}: ' + '  '.join(f'{v:6.3f}' for v in row))
    best_layer = max(range(n_layers), key=lambda l: res.get(f'{l}|127|{name}', {}).get('all', -9))
    r = res.get(f'{best_layer}|127|{name}', {})
    print(f'   by K (layer {best_layer}, t=127): ' + ', '.join(f'{k}: {v:.3f}' for k, v in r.items() if k != 'all'))
