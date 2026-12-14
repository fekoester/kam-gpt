"""Train a (parameter-aware) reservoir computer on standard-map orbits, same distribution as the transformers
(K ~ U[0.4, 1.6], uniform ICs, T = 128). Hyperparameters by a small grid on a validation split, then refit.

Usage: python scripts/train_rc.py --name rc_Kgiven            (K fed in, Kong/Lai/Zhang style)
       python scripts/train_rc.py --name rc_hiddenK --hidden_K
"""
import sys, os, json, time, argparse, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from kamgpt.rc import Reservoir
from kamgpt.stdmap import orbits, TWO_PI
from kamgpt.data import sample_ics

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--hidden_K', action='store_true')
ap.add_argument('--N', type=int, default=1000)
ap.add_argument('--N_final', type=int, default=2000)
ap.add_argument('--n_search', type=int, default=1200)
ap.add_argument('--n_train', type=int, default=4000)
ap.add_argument('--T', type=int, default=128)
ap.add_argument('--hp', default=None, help='JSON of rho/sigma_in/leak/sigma_K: skip the grid search')
args = ap.parse_args()
root = os.path.join(os.path.dirname(__file__), '..')
out = os.path.join(root, 'runs', args.name); os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
t0 = time.time()


def batches(n, seed, B=200):
    r = np.random.default_rng(seed)
    for s in range(0, n, B):
        q0, p0, K = sample_ics(min(B, n - s), (0.4, 1.6), r)
        yield np.mod(orbits(q0, p0, K, args.T + 1), TWO_PI), K


ev = dict(np.load(os.path.join(root, 'data', 'eval_grid.npz')))
ev_z = np.mod(orbits(ev['q0'], ev['p0'], ev['K'], args.T + 1), TWO_PI)
vsel = np.concatenate([np.where(ev['K'] == k)[0][:100] for k in np.unique(ev['K'])])   # search split
val = (ev_z[vsel], ev['K'][vsel])

grid = dict(rho=[0.3, 0.6, 0.9], sigma_in=[0.3, 1.0], leak=[1.0, 0.5], sigma_K=[0.5, 1.5] if not args.hidden_K else [0.0])
res = []
for rho, si, lk, sk in ([] if args.hp else itertools.product(grid['rho'], grid['sigma_in'], grid['leak'], grid['sigma_K'])):
    rc = Reservoir(N=args.N, rho=rho, sigma_in=si, sigma_K=sk, leak=lk, use_K=not args.hidden_K, seed=0)
    err = rc.fit(batches(args.n_search, 1), val=val)
    res.append(dict(rho=rho, sigma_in=si, leak=lk, sigma_K=sk, val=err, ridge=rc.ridge))
    print(res[-1], f'{time.time() - t0:.0f}s', flush=True)
best = json.loads(args.hp) if args.hp else min(res, key=lambda r: r['val'])
print('best', best, flush=True)

final = {}
for N in sorted({args.N, args.N_final}):
    rc = Reservoir(N=N, rho=best['rho'], sigma_in=best['sigma_in'], sigma_K=best['sigma_K'], leak=best['leak'],
                   use_K=not args.hidden_K, seed=0)
    rc.fit(batches(args.n_train, 2), val=val)
    # full eval grid, same metric/classes as the transformer log
    g = np.concatenate([rc.predict_increment(ev_z[s:s + 300], ev['K'][s:s + 300])
                        for s in range(0, len(ev_z), 300)])   # batched: N=2000 states for all orbits ~ 9 GB
    se = (((g - ((ev_z[:, 1:] - ev_z[:, :-1] + np.pi) % TWO_PI - np.pi)) + np.pi) % TWO_PI - np.pi) ** 2
    se = se.sum(-1)
    ev_res = dict(N=N, mean=float(se.mean()), ridge=rc.ridge,
                  **{nm + '_last32': float(se[ev['kind'] == k, -32:].mean())
                     for k, nm in enumerate(['rot', 'isl', 'chaos'])})
    print('EVAL', ev_res, f'{time.time() - t0:.0f}s', flush=True)
    final[N] = (ev_res, rc)
Nb = min(final, key=lambda n: final[n][0]['mean'])
np.savez(os.path.join(out, 'rc.npz'), **final[Nb][1].state_dict())
json.dump(dict(search=res, best=best, eval={str(n): final[n][0] for n in final}, chosen_N=Nb,
               hidden_K=args.hidden_K), open(os.path.join(out, 'log.json'), 'w'), indent=1)
print('done', time.time() - t0)
