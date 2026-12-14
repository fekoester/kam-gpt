"""Greene's criterion on a reservoir computer's closed-loop dynamics (see kamgpt/rc_closed.py).

For each K (fed to the parameter-aware RC) and each chaotic context, Newton-Krylov finds the golden-approximant
orbits of the autonomous RC, seeded from the true elliptic orbit; residues come from the two physical Floquet
multipliers. K_n^theta from a local log-linear fit of R_sym vs K around R = 1/4.

Usage: THREADS=1 python scripts/analyze_greene_rc_closed.py runs/rc_Kgiven [n_ctx]
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.rc import Reservoir
from kamgpt.rc_closed import RCClosedLoop
from kamgpt.stdmap import orbits, label_orbits, TWO_PI, K_C
from kamgpt.upo import continue_orbit, greene_Kc

torch.set_num_threads(int(os.environ.get('THREADS', 1)))
run = sys.argv[1]; name = os.path.basename(run.rstrip('/'))
n_ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 3
root = os.path.join(os.path.dirname(__file__), '..')
rc = Reservoir.from_state(dict(np.load(os.path.join(run, 'rc.npz'), allow_pickle=True)))
assert rc.use_K, 'closed-loop Greene needs K fed in (hidden-K RC: K is inferred and drifts in closed loop)'
gk = greene_Kc(kmax=9)
fams = [(m, n, q0, Kn) for (m, n, q0, Kn) in gk if 5 <= n <= 34]
Ks = np.round(np.concatenate([np.arange(0.6, 0.9, 0.1), np.arange(0.90, 1.05 + 1e-9, 0.01), [1.1, 1.2]]), 3)
L = 64
t0 = time.time()
jpath = os.path.join(run, 'greene_closed.json')
rows = json.load(open(jpath))['rows'] if os.path.exists(jpath) else []
done = {(round(r['K'], 3), r['ctx']) for r in rows}
for K in Ks:
    rng = np.random.default_rng(int(K * 1000))
    q0s = rng.uniform(0, TWO_PI, 600); p0s = rng.uniform(0, TWO_PI, 600)
    lab = label_orbits(q0s, p0s, np.full(600, K), N=5000)
    idx = np.where(lab['kind'] == 2)[0][:n_ctx]
    cl = RCClosedLoop(rc, K)
    for ci, i in enumerate(idx):
        if (round(float(K), 3), ci) in done:
            continue
        ctx = orbits(q0s[i:i + 1], p0s[i:i + 1], np.array([K]), L)[0]
        for (m, n, q0, Kn) in fams:
            P, R, E = continue_orbit(q0, m, n, np.array([K]), dk_max=0.0025)
            row = dict(K=float(K), ctx=ci, m=m, n=n, R_true=float(R[0]), ok=False)
            if np.isfinite(P[0]):
                cyc = orbits(np.array([q0]), np.array([P[0]]), np.array([K]), n)[0]
                x, g = cl.newton(cl.initial_state(ctx, cyc), n)
                wn = cl.winding(x, n)
                ok = g < 1e-7 and abs(wn - round(wn)) < 1e-3 and (round(wn) - m) % n == 0
                row.update(G=g, winding=wn, ok=bool(ok))
                if ok:
                    Rl, Rs, det, gap, mu = cl.residue(x, n)
                    zc = x[rc.N:].numpy() % TWO_PI
                    row.update(R_raw=float(Rl), R_learned=float(Rs), det=det, gap=gap,
                               dz=float(np.linalg.norm((zc - cyc[0] % TWO_PI + np.pi) % TWO_PI - np.pi)))
            rows.append(row)
        json.dump(dict(rows=rows), open(jpath, 'w'))
        print(f'K={K} ctx={ci} ok={sum(r["ok"] for r in rows if r["K"] == K and r["ctx"] == ci)}/{len(fams)} '
              f'{time.time() - t0:.0f}s', flush=True)

summary = []
for (m, n, q0, Kn) in fams:
    rr = [r for r in rows if r['n'] == n and r['ok'] and r['R_learned'] > 0]
    x = np.array([r['K'] for r in rr]); Rv = np.array([r['R_learned'] for r in rr])
    lr = np.array([np.log(r['R_learned'] / r['R_true']) for r in rr if r['R_true'] > 0])
    w = np.abs(x - Kn) < 0.03
    Kx, e = np.nan, np.nan
    if w.sum() >= 4:
        co = np.linalg.lstsq(np.stack([x[w], np.ones(w.sum())], 1), np.log(Rv[w]), rcond=None)[0]
        if co[0] > 0:
            Kx = float((np.log(0.25) - co[1]) / co[0])
            rg = np.random.default_rng(0); iw = np.where(w)[0]; bs = []
            for _ in range(200):
                j = rg.choice(iw, len(iw))
                cb = np.linalg.lstsq(np.stack([x[j], np.ones(len(j))], 1), np.log(Rv[j]), rcond=None)[0]
                if cb[0] > 0:
                    bs.append((np.log(0.25) - cb[1]) / cb[0])
            e = float(np.std(bs))
    dets = [r['det'] for r in rr]
    summary.append(dict(m=m, n=n, K_n_true=Kn, K_n_theta=Kx, err=e, n_ok=len(rr),
                        n_tot=sum(r['n'] == n for r in rows),
                        log_ratio_median=float(np.median(lr)) if len(lr) else np.nan,
                        det_median=float(np.median(dets)) if dets else np.nan,
                        det_spread=float(np.percentile(np.abs(np.log(np.abs(dets))), 90)) if dets else np.nan))
    print(summary[-1], flush=True)
json.dump(dict(rows=rows, summary=summary), open(jpath, 'w'), indent=1)

Kfine = np.arange(0.55, 1.25, 0.0025)
cols = plt.cm.viridis(np.linspace(0, 0.9, len(fams)))
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for (m, n, q0, Kn), col, d in zip(fams, cols, summary):
    P, R, E = continue_orbit(q0, m, n, Kfine, dk_max=0.0025)
    ax[0].semilogy(Kfine, np.abs(R), color=col, lw=1)
    rr = [r for r in rows if r['n'] == n and r['ok']]
    ax[0].semilogy([r['K'] for r in rr], np.abs([r['R_learned'] for r in rr]), 'o', ms=3.5, color=col,
                   label=f'{m}/{n}: K_n^θ = {d["K_n_theta"]:.4f} (true {Kn:.4f})')
    ax[1].loglog(np.abs([r['R_true'] for r in rr]), np.abs([r['R_learned'] for r in rr]), 'o', ms=3.5, color=col)
ax[0].axhline(0.25, color='k', ls=':', lw=0.8); ax[0].axvline(K_C, color='r', ls='--', lw=0.8)
ax[0].set_xlabel('K (fed to the RC)'); ax[0].set_ylabel('|residue|'); ax[0].legend(fontsize=7)
ax[0].set_title('closed-loop RC: golden residues (lines: true map)')
lim = [1e-4, 1e2]; ax[1].plot(lim, lim, 'k-', lw=0.8); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel('true residue R_n(K)'); ax[1].set_ylabel('RC residue (physical Floquet pair)')
fig.suptitle(f'{name}: Greene criterion on the closed-loop reservoir computer', y=1.0)
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', f'greene_closed_{name}.png'), dpi=130, bbox_inches='tight')
print('done', time.time() - t0)
