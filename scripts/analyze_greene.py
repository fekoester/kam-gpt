"""Greene's residue criterion on a learned map: K_c^theta.

For a hidden-K continuous run, each context c (first L points of a chaotic orbit at K) defines a 2D
map F_c. For every golden approximant m/n we Newton-solve F_c^n(z) = z + (2 pi m, 0) starting from the
true symmetric orbit at K, check the rotation number, and record the residue R = (2 - Tr M)/4.

Because the model infers K from the context, F_c implements K_eff(c) != K. We therefore report the
residue both against the true context K and against K_eff(c), and compare with the true residue
R_n(K_eff): the difference isolates the error of the learned dynamics from the error of K inference.

K_n^theta := where log R_n^theta crosses log(1/4) (local linear fit), K_c^theta := its n -> inf limit.

Usage: THREADS=2 python scripts/analyze_greene.py runs/cont_symp_hiddenK [n_ctx]
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.model import OrbitGPT
from kamgpt.learned_map import LearnedMap
from kamgpt.stdmap import orbits, label_orbits, TWO_PI, K_C
from kamgpt.upo import continue_orbit, greene_Kc

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
run = sys.argv[1]; name = os.path.basename(run.rstrip('/'))
n_ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 3
root = os.path.join(os.path.dirname(__file__), '..')
ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
cfg = ck['cfg']
assert not cfg['use_K'], 'hidden-K runs only'
L = 64
t0 = time.time()

# ---- true golden residues: K_n, and R_n(K) on a fine grid for interpolation
gk = greene_Kc(kmax=9)                       # (m, n, q0, K_n) for 1/1 ... 34/55
fams = [(m, n, q0, Kn) for (m, n, q0, Kn) in gk if 5 <= n <= 34]
Kfine = np.round(np.arange(0.0, 1.25 + 1e-9, 0.0025), 4)
Rtrue, Ptrue = {}, {}
for (m, n, q0, Kn) in fams:
    P, R, E = continue_orbit(q0, m, n, Kfine, dk_max=0.0025)
    Rtrue[n], Ptrue[n] = R, P
print('true residues', [(m, n, round(Kn, 6)) for (m, n, q0, Kn) in gk], time.time() - t0, flush=True)


def R_true(n, K):
    return float(np.interp(K, Kfine, Rtrue[n]))


def P_true(n, K):
    return float(np.interp(K, Kfine, Ptrue[n]))


def load():
    m = OrbitGPT(**cfg); m.load_state_dict(ck['model']); return m


def chaotic_contexts(K, k, seed):
    rng = np.random.default_rng(seed)
    q0 = rng.uniform(0, TWO_PI, 600); p0 = rng.uniform(0, TWO_PI, 600)
    lab = label_orbits(q0, p0, np.full(600, K), N=5000)
    idx = np.where(lab['kind'] == 2)[0][:k]
    return [orbits(q0[i:i + 1], p0[i:i + 1], np.array([K]), L)[0] for i in idx]


def K_eff(lm, n=48):
    g = (np.arange(n) + 0.5) * TWO_PI / n
    Q, P = np.meshgrid(g, g, indexing='ij')
    z = torch.tensor(np.stack([Q.ravel(), P.ravel()], 1))
    with torch.no_grad():
        dp = (lm.F(z) - z)[:, 1].numpy()
    s = np.sin(Q.ravel())
    return float((dp * s).sum() / (s * s).sum())


def winding(lm, z, n):
    w = torch.as_tensor(z, dtype=torch.float64).view(1, 2)
    with torch.no_grad():
        for _ in range(n):
            w = lm.F(w)
    return float((w[0, 0] - z[0]) / TWO_PI)


Ks = np.round(np.arange(0.86, 1.10 + 1e-9, 0.02), 3)
rows = []
model = load()
for K in Ks:
    for ci, c in enumerate(chaotic_contexts(K, n_ctx, seed=int(K * 1000))):
        lm = LearnedMap(model, c)
        Ke = K_eff(lm)
        for (m, n, q0, Kn) in fams:
            # seeds: points along the true elliptic orbit at K_eff (fallback K). The learned map is not
            # reversible, so its m/n orbits are displaced; several seeds catch both the elliptic (R > 0) and
            # the hyperbolic (R < 0) member of the Birkhoff pair.
            Ks_ = min(max(Ke, 0.0), 1.25)
            p_s = P_true(n, Ks_)
            if not np.isfinite(p_s):
                Ks_, p_s = K, P_true(n, K)
            seeds = orbits(np.array([q0]), np.array([p_s]), np.array([Ks_]), n)[0][:: max(1, n // 6)][:6]
            sols = []
            for zs in seeds:
                z, Rl, G, M, ok = lm.periodic_orbit(np.mod(zs, TWO_PI), n, iters=60)
                if not ok:
                    continue
                # increments are wrapped to [-pi, pi), so the lifted winding of an m/n orbit is m mod n
                wn = winding(lm, z, n)
                if abs(wn - round(wn)) < 1e-3 and (round(wn) - m) % n == 0:
                    sols.append((Rl, z, np.linalg.det(M), zs))
            ell = [x for x in sols if x[0] > 0]; hyp = [x for x in sols if x[0] < 0]
            for kind, lst in (('ell', ell), ('hyp', hyp)):
                if not lst:
                    rows.append(dict(K=float(K), ctx=ci, K_eff=Ke, m=m, n=n, kind=kind, ok_rot=False,
                                     R_learned=np.nan, R_true_K=R_true(n, K), R_true_Keff=R_true(n, Ke)))
                    continue
                Rl, z, dM, zs = lst[0]
                # the n points of one orbit all give the same residue: report the spread as a check
                rows.append(dict(K=float(K), ctx=ci, K_eff=Ke, m=m, n=n, kind=kind, ok_rot=True,
                                 R_learned=float(Rl), R_spread=float(np.ptp([x[0] for x in lst])),
                                 n_found=len(lst), detM=float(dM), R_true_K=R_true(n, K),
                                 R_true_Keff=R_true(n, Ke),
                                 dz=float(np.linalg.norm((z - zs + np.pi) % TWO_PI - np.pi))))
        print(f'K={K} ctx={ci} K_eff={Ke:.4f} ell={sum(r["ok_rot"] for r in rows if r["K"] == K and r["ctx"] == ci and r["kind"] == "ell")}/{len(fams)} hyp={sum(r["ok_rot"] for r in rows if r["K"] == K and r["ctx"] == ci and r["kind"] == "hyp")}/{len(fams)}'
              f'  {time.time() - t0:.0f}s', flush=True)


def crossing(x, R, target=0.25, lo=0.02, hi=3.0):
    """K where log R crosses log target: local weighted linear fit of log R vs x."""
    x, R = np.asarray(x), np.asarray(R)
    s = (R > lo) & (R < hi) & np.isfinite(R)
    if s.sum() < 3:
        return np.nan, np.nan
    A = np.stack([x[s], np.ones(s.sum())], 1)
    coef, res, *_ = np.linalg.lstsq(A, np.log(R[s]), rcond=None)
    if coef[0] <= 0:
        return np.nan, np.nan
    Kx = (np.log(target) - coef[1]) / coef[0]
    # bootstrap error
    rng = np.random.default_rng(0); bs = []
    idx = np.where(s)[0]
    for _ in range(200):
        j = rng.choice(idx, len(idx))
        if len(np.unique(x[j])) < 2:
            continue
        cb = np.linalg.lstsq(np.stack([x[j], np.ones(len(j))], 1), np.log(R[j]), rcond=None)[0]
        if cb[0] > 0:
            bs.append((np.log(target) - cb[1]) / cb[0])
    return float(Kx), float(np.std(bs)) if bs else np.nan


summary = []
for (m, n, q0, Kn) in fams:
    rr = [r for r in rows if r['n'] == n and r['ok_rot'] and r['kind'] == 'ell']
    Kx_K, eK = crossing([r['K'] for r in rr], [r['R_learned'] for r in rr])
    Kx_E, eE = crossing([r['K_eff'] for r in rr], [r['R_learned'] for r in rr])
    lr = np.array([np.log(r['R_learned'] / r['R_true_Keff']) for r in rr
                   if r['R_learned'] > 0 and r['R_true_Keff'] > 0])
    summary.append(dict(m=m, n=n, K_n_true=Kn, K_n_theta_vsK=Kx_K, err_vsK=eK, K_n_theta_vsKeff=Kx_E,
                        err_vsKeff=eE, n_ok=len(rr), n_tot=sum(r['n'] == n and r['kind'] == 'ell' for r in rows),
                        log_ratio_mean=float(lr.mean()) if len(lr) else np.nan,
                        log_ratio_std=float(lr.std()) if len(lr) else np.nan))
    print(summary[-1], flush=True)

json.dump(dict(rows=rows, summary=summary, greene_true=[list(map(float, g)) for g in gk]),
          open(os.path.join(run, 'greene.json'), 'w'), indent=1)

# ---------------- figure
cols = plt.cm.viridis(np.linspace(0, 0.9, len(fams)))
fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
for (m, n, q0, Kn), col in zip(fams, cols):
    s = (Kfine > 0.8) & (Kfine < 1.12)
    ax[0].semilogy(Kfine[s], np.abs(Rtrue[n][s]), color=col, lw=1)
    rr = [r for r in rows if r['n'] == n and r['ok_rot'] and r['kind'] == 'ell']
    ax[0].semilogy([r['K_eff'] for r in rr], np.abs([r['R_learned'] for r in rr]), 'o', ms=3.5, color=col,
                   label=f'{m}/{n}')
    ax[1].loglog(np.abs([r['R_true_Keff'] for r in rr]), np.abs([r['R_learned'] for r in rr]), 'o', ms=3.5,
                 color=col, label=f'{m}/{n}')
for a in ax[:2]:
    a.axhline(0.25, color='k', ls=':', lw=0.8)
ax[0].axvline(K_C, color='r', ls='--', lw=0.8)
ax[0].set_xlabel('K_eff of the learned map'); ax[0].set_ylabel('|residue|')
ax[0].set_title('golden residues: true map (lines) vs learned map (dots)'); ax[0].legend(fontsize=8, ncol=2)
lim = [1e-3, 1e2]
ax[1].plot(lim, lim, 'k-', lw=0.8); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel('true residue R_n(K_eff)'); ax[1].set_ylabel('learned residue R_n^θ')
ax[1].set_title('residue error after correcting for K inference')
nn = np.array([d['n'] for d in summary])
ax[2].plot(nn, [d['K_n_true'] for d in summary], 'k-o', ms=4, label='true K_n')
ax[2].errorbar(nn, [d['K_n_theta_vsKeff'] for d in summary], [d['err_vsKeff'] for d in summary], fmt='s',
               color='C1', capsize=3, label='learned K_n^θ (vs K_eff)')
ax[2].errorbar(nn * 1.04, [d['K_n_theta_vsK'] for d in summary], [d['err_vsK'] for d in summary], fmt='^',
               color='C0', capsize=3, label='learned K_n^θ (vs context K)')
ax[2].axhline(K_C, color='r', ls='--', lw=0.8, label='K_c')
ax[2].set_xscale('log'); ax[2].set_xlabel('period n'); ax[2].set_ylabel('K where R_n = 1/4')
ax[2].set_title('Greene critical K: true vs learned'); ax[2].legend(fontsize=8)
fig.suptitle(f'{name}: Greene residue criterion on the learned map', y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(root, 'figs', f'greene_{name}.png'), dpi=130, bbox_inches='tight')
print('done', time.time() - t0)
