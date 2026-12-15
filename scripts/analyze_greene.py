"""Greene's residue criterion on a learned map: K_c^theta.

For a continuous run (transformer or reservoir computer; K hidden or given), each context c (first L points of a chaotic orbit at K) defines a 2D
map F_c. For every golden approximant m/n we Newton-solve F_c^n(z) = z + (2 pi m, 0) starting from the
true symmetric orbit at K, check the rotation number, and record the residue R = (2 - Tr M)/4.

Because the model infers K from the context, F_c implements K_eff(c) != K. We therefore report the
residue both against the true context K and against K_eff(c). For non-symplectic maps R_learned is the
symmetric residue (2 sqrt(det M) - tr M)/4, which removes uniform contraction (R_raw keeps (2 - tr M)/4),, and compare with the true residue
R_n(K_eff): the difference isolates the error of the learned dynamics from the error of K inference.

K_n^theta := 50% point of a logistic fit of the indicator [R_n^theta < 1/4] vs K_eff over contexts.

Usage: THREADS=2 [GREENE_KS=lo,hi,step] [GREENE_APPEND=1] python scripts/analyze_greene.py runs/<run> [n_ctx]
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
from kamgpt.maps import map_factory
from kamgpt.stdmap import orbits, label_orbits, TWO_PI, K_C
from kamgpt.upo import continue_orbit, greene_Kc

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
run = sys.argv[1]; name = os.path.basename(run.rstrip('/'))
n_ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 3
root = os.path.join(os.path.dirname(__file__), '..')
make_map, use_K, desc = map_factory(run)
L = 64
t0 = time.time()

# ---- true golden residues: K_n, and R_n(K) on a fine grid for interpolation
NMAX = int(os.environ.get('GREENE_NMAX', 34))   # 34 -> up to 21/34; 55 -> also 34/55
gk = greene_Kc(kmax=9 if NMAX <= 55 else 10)  # (m, n, q0, K_n) for 1/1 ... 34/55 (55/89)
fams = [(m, n, q0, Kn) for (m, n, q0, Kn) in gk if 5 <= n <= NMAX]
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


Ks = np.round(np.arange(*map(float, os.environ.get('GREENE_KS', '0.50,1.10,0.05').split(','))) , 3)
Ks = np.round(np.append(Ks, float(os.environ.get('GREENE_KS', '0.50,1.10,0.05').split(',')[1])), 3)
Ks = np.unique(Ks)
rows = []
TAG = os.environ.get('GREENE_TAG', '')   # e.g. '_trueK' for the K-given readout of a bottleneck model
jpath = os.path.join(run, f'greene{TAG}.json')
if os.environ.get('GREENE_APPEND') and os.path.exists(jpath):   # reuse K values already computed
    rows = json.load(open(jpath))['rows']
done_K = {round(r['K'], 3) for r in rows}
for K in Ks:
    if round(float(K), 3) in done_K:
        continue
    for ci, c in enumerate(chaotic_contexts(K, n_ctx, seed=int(K * 1000))):
        lm = make_map(c, K)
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
            Zs, Rs, Gs, Ms, oks = lm.periodic_orbits(np.mod(seeds, TWO_PI), n, iters=60)
            for z, Rl, M, ok, zs in zip(Zs, Rs, Ms, oks, seeds):
                if not ok:
                    continue
                # increments are wrapped to [-pi, pi), so the lifted winding of an m/n orbit is m mod n
                wn = winding(lm, z, n)
                if abs(wn - round(wn)) < 1e-3 and (round(wn) - m) % n == 0:
                    # symmetric residue: removes uniform contraction of a non-symplectic map,
                    # R_sym = (2 sqrt(det M) - tr M)/4 = R + (sqrt(det M) - 1)/2  (= R when det M = 1)
                    dM = float(np.linalg.det(M))
                    sols.append((float(Rl) + (np.sqrt(abs(dM)) - 1) / 2, z, dM, zs, float(Rl)))
            ell = [x for x in sols if x[0] > 0]; hyp = [x for x in sols if x[0] < 0]
            for kind, lst in (('ell', ell), ('hyp', hyp)):
                if not lst:
                    rows.append(dict(K=float(K), ctx=ci, K_eff=Ke, m=m, n=n, kind=kind, ok_rot=False,
                                     R_learned=np.nan, R_true_K=R_true(n, K), R_true_Keff=R_true(n, Ke)))
                    continue
                Rs_, z, dM, zs, Rl = lst[0]
                # the n points of one orbit all give the same residue: report the spread as a check
                rows.append(dict(K=float(K), ctx=ci, K_eff=Ke, m=m, n=n, kind=kind, ok_rot=True,
                                 R_learned=float(Rs_), R_raw=float(Rl), R_spread=float(np.ptp([x[0] for x in lst])),
                                 n_found=len(lst), detM=float(dM), R_true_K=R_true(n, K),
                                 R_true_Keff=R_true(n, Ke),
                                 dz=float(np.linalg.norm((z - zs + np.pi) % TWO_PI - np.pi))))
        print(f'K={K} ctx={ci} K_eff={Ke:.4f} ell={sum(r["ok_rot"] for r in rows if r["K"] == K and r["ctx"] == ci and r["kind"] == "ell")}/{len(fams)} hyp={sum(r["ok_rot"] for r in rows if r["K"] == K and r["ctx"] == ci and r["kind"] == "hyp")}/{len(fams)}'
              f'  {time.time() - t0:.0f}s', flush=True)


from scipy.optimize import minimize


def logistic_Kc(x, y, n_boot=200):
    """MLE of P(R_n < 1/4 | K) = 1 / (1 + exp((K - Kc) / w)); returns Kc, w, bootstrap std of Kc."""
    x, y = np.asarray(x, float), np.asarray(y, float)

    def nll(th, x, y):
        Kc, lw = th
        z = np.clip((x - Kc) / np.exp(lw), -50, 50)
        pr = np.clip(1 / (1 + np.exp(z)), 1e-9, 1 - 1e-9)
        return -(y * np.log(pr) + (1 - y) * np.log(1 - pr)).sum()

    if len(y) < 3 or y.min() == y.max():
        return np.nan, np.nan, np.nan
    fit = lambda xx, yy: minimize(nll, [np.median(xx), np.log(0.05)], args=(xx, yy), method='Nelder-Mead').x
    th = fit(x, y)
    rng = np.random.default_rng(0); bs = []
    for _ in range(n_boot):
        j = rng.integers(0, len(x), len(x))
        if y[j].min() != y[j].max():
            bs.append(fit(x[j], y[j])[0])
    return float(th[0]), float(np.exp(th[1])), float(np.std(bs))


summary = []
for (m, n, q0, Kn) in fams:
    rr = [r for r in rows if r['n'] == n and r['ok_rot'] and r['kind'] == 'ell']
    xe = np.array([r['K_eff'] for r in rr]); xk = np.array([r['K'] for r in rr])
    y = np.array([r['R_learned'] < 0.25 for r in rr], float)
    Kc_e, w_e, e_e = logistic_Kc(xe, y)
    Kc_k, w_k, e_k = logistic_Kc(xk, y)
    lr = np.array([np.log(r['R_learned'] / r['R_true_Keff']) for r in rr
                   if r['R_learned'] > 0 and r['R_true_Keff'] > 0])
    # second estimator: local log-linear fit of R vs K_eff in a window around the logistic crossing
    Kll, ell_err = np.nan, np.nan
    if np.isfinite(Kc_e):
        Rv = np.array([r['R_learned'] for r in rr])
        w = (np.abs(xe - Kc_e) < 0.02) & (Rv > 0)
        if w.sum() >= 4 and np.ptp(xe[w]) > 1e-3:
            A = np.stack([xe[w], np.ones(w.sum())], 1)
            co, *_ = np.linalg.lstsq(A, np.log(Rv[w]), rcond=None)
            if co[0] > 0:
                Kll = float((np.log(0.25) - co[1]) / co[0])
                bs = []
                rg = np.random.default_rng(1); iw = np.where(w)[0]
                for _ in range(200):
                    j = rg.choice(iw, len(iw))
                    cb = np.linalg.lstsq(np.stack([xe[j], np.ones(len(j))], 1), np.log(Rv[j]), rcond=None)[0]
                    if cb[0] > 0:
                        bs.append((np.log(0.25) - cb[1]) / cb[0])
                ell_err = float(np.std(bs)) if bs else np.nan
    summary.append(dict(m=m, n=n, K_n_true=Kn, K_n_theta_loglin=Kll, err_loglin=ell_err, K_n_theta_vsKeff=Kc_e, width_vsKeff=w_e, err_vsKeff=e_e,
                        K_n_theta_vsK=Kc_k, width_vsK=w_k, err_vsK=e_k,
                        n_ok=len(rr), n_tot=sum(r['n'] == n and r['kind'] == 'ell' for r in rows),
                        log_ratio_mean=float(lr.mean()) if len(lr) else np.nan,
                        log_ratio_median=float(np.median(lr)) if len(lr) else np.nan,
                        log_ratio_std=float(lr.std()) if len(lr) else np.nan))
    print(summary[-1], flush=True)

json.dump(dict(rows=rows, summary=summary, greene_true=[list(map(float, g)) for g in gk]),
          open(os.path.join(run, 'greene.json'), 'w'), indent=1)

# ---------------- figure
cols = plt.cm.viridis(np.linspace(0, 0.9, len(fams)))
fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
for (m, n, q0, Kn), col in zip(fams, cols):
    s = (Kfine > 0.45) & (Kfine < 1.2)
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
bins = np.arange(0.45, 1.20, 0.05)
for (m, n, q0, Kn), col, d in zip(fams, cols, summary):
    rr = [r for r in rows if r['n'] == n and r['ok_rot'] and r['kind'] == 'ell']
    xe = np.array([r['K_eff'] for r in rr]); y = np.array([r['R_learned'] < 0.25 for r in rr], float)
    ib = np.digitize(xe, bins); bc, fr = [], []
    for b in np.unique(ib):
        if (ib == b).sum() >= 3:
            bc.append(xe[ib == b].mean()); fr.append(y[ib == b].mean())
    ax[2].plot(bc, fr, 'o-', color=col, ms=4, lw=1, label=f'{m}/{n}: K_n^θ = {d["K_n_theta_loglin"]:.4f} (true {Kn:.4f})')
    ax[2].axvline(Kn, color=col, ls=':', lw=0.8)
ax[2].axvline(K_C, color='r', ls='--', lw=0.8, label=f'true K_c = {K_C:.4f}')
ax[2].set_xlabel('K_eff of the learned map'); ax[2].set_ylabel('fraction of contexts with R_n^θ < 1/4')
ax[2].set_title('Greene: learned torus survives (dotted: true K_n)'); ax[2].legend(fontsize=7)
ax[0].set_xlim(0.45, 1.2)
fig.suptitle(f'{name}{TAG}: Greene residue criterion on the learned map', y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(root, 'figs', f'greene_{name}{TAG}.png'), dpi=130, bbox_inches='tight')
print('done', time.time() - t0)
