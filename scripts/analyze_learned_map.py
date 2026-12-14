"""Experiments 2-4 on a continuous hidden-K run (head='reg').

For a context c (first L points of a true orbit at K), the learned map F_c(z) is defined in
kamgpt/learned_map.py. We compute
  (a) log|det J| over the torus (symplecticity defect) and its mean along orbits
  (b) closed-loop phase portraits of F_c vs the true map T_K
  (c) Lyapunov exponents of F_c on chaotic ICs vs true FTLE
  (d) residues of golden-approximant periodic orbits of F_c vs K  ->  K_c^theta
  (e) K_eff(c) = <dp sin q> / <sin^2 q> over a grid: the K the learned map implements, per context type

Usage: python scripts/analyze_learned_map.py runs/cont_hiddenK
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
from kamgpt.upo import continue_orbit, fibonacci_approximants

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
run = sys.argv[1]; name = os.path.basename(run.rstrip('/'))
root = os.path.join(os.path.dirname(__file__), '..')
ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
cfg = ck['cfg']
L = 64
rng = np.random.default_rng(0)
out = {}


def load():
    m = OrbitGPT(**cfg); m.load_state_dict(ck['model']); return m


def context(K, kind, n_try=4000):
    """First L points of a true orbit at K of the requested class (0 rot, 1 island, 2 chaotic)."""
    q0 = rng.uniform(0, TWO_PI, n_try); p0 = rng.uniform(0, TWO_PI, n_try)
    lab = label_orbits(q0[:400], p0[:400], np.full(400, K), N=5000)
    idx = np.where(lab['kind'] == kind)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    return orbits(q0[i:i + 1], p0[i:i + 1], np.array([K]), L)[0]


def K_eff(lm, n=48):
    g = (np.arange(n) + 0.5) * TWO_PI / n
    Q, P = np.meshgrid(g, g, indexing='ij')
    z = torch.tensor(np.stack([Q.ravel(), P.ravel()], 1))
    with torch.no_grad():
        dp = (lm.F(z) - z)[:, 1].numpy()
    s = np.sin(Q.ravel())
    Ke = (dp * s).sum() / (s * s).sum()
    resid = np.sqrt(np.mean((dp - Ke * s) ** 2))
    return float(Ke), float(resid)


t0 = time.time()
# ---------------- (e) in-context K_eff per context type, and (a) log det
Kgrid = [0.5, 0.7, 0.9, 0.97, 1.05, 1.2, 1.4]
rows = []
ld_fields = {}
for K in Kgrid:
    for kind in (0, 1, 2):
        c = context(K, kind)
        if c is None:
            continue
        lm = LearnedMap(load(), c)
        Ke, res = K_eff(lm)
        ld = lm.logdet_field(48)
        rows.append(dict(K=K, kind=kind, K_eff=Ke, resid=res, logdet_mean=float(ld.mean()),
                         logdet_absmean=float(np.abs(ld).mean())))
        if kind == 2 and K in (0.97, 1.4):
            ld_fields[K] = lm.logdet_field(96)
out['K_eff'] = rows
print('(e)/(a) done', time.time() - t0, flush=True)

# ---------------- (b) phase portraits + (c) Lyapunov, chaotic-context maps
port = {}
lyap = []
for K in (0.7, 0.97, 1.4):
    c = context(K, 2) if context(K, 2) is not None else context(K, 1)
    lm = LearnedMap(load(), c)
    n_ic = 120
    z0 = np.stack([rng.uniform(0, TWO_PI, n_ic), rng.uniform(0, TWO_PI, n_ic)], 1)
    lam, traj = lm.lyapunov(torch.tensor(z0), n_steps=400, n_transient=0)
    true = np.mod(orbits(z0[:, 0].copy(), z0[:, 1].copy(), np.full(n_ic, K), 400), TWO_PI)
    labs = label_orbits(z0[:, 0].copy(), z0[:, 1].copy(), np.full(n_ic, K), N=5000)
    port[K] = (traj, true)
    for i in range(n_ic):
        lyap.append(dict(K=K, lam1=float(lam[i, 0]), lam2=float(lam[i, 1]), ftle=float(labs['ftle'][i]),
                         kind=int(labs['kind'][i])))
out['lyapunov'] = lyap
print('(b)/(c) done', time.time() - t0, flush=True)

# ---------------- (d) residues of golden approximants vs K
Kres = np.round(np.arange(0.80, 1.161, 0.04), 3)
fams = fibonacci_approximants(7)[2:]  # 3/5 ... 13/21
res_rows = []
for K in Kres:
    c = context(K, 2) if context(K, 2) is not None else context(K, 1)
    lm = LearnedMap(load(), c)
    for (m, n) in fams:
        P, R, E = continue_orbit(np.pi, m, n, np.array([K]))
        if not np.isfinite(P[0]):
            continue
        z, Rl, G, M, ok = lm.periodic_orbit([np.pi, P[0] % TWO_PI], n)
        res_rows.append(dict(K=float(K), m=m, n=n, R_true=float(R[0]), R_learned=float(Rl), ok=ok,
                             dz=float(np.linalg.norm((z - np.array([np.pi, P[0] % TWO_PI]) + np.pi) % TWO_PI - np.pi))))
out['residues'] = res_rows
print('(d) done', time.time() - t0, flush=True)
json.dump(out, open(os.path.join(run, 'learned_map.json'), 'w'), indent=1)

# ---------------- figures
cols = ['#2b6cb0', '#38a169', '#c53030']
fig, ax = plt.subplots(3, 3, figsize=(16, 15))
for r, K in enumerate((0.7, 0.97, 1.4)):
    traj, true = port[K]
    ax[r, 0].plot(true[:, :, 0].ravel(), true[:, :, 1].ravel(), ',', c='k', alpha=0.5)
    ax[r, 0].set_title(f'true map, K = {K}')
    ax[r, 1].plot(traj[:, :, 0].ravel(), traj[:, :, 1].ravel(), ',', c='tab:purple', alpha=0.5)
    ax[r, 1].set_title(f'learned map F(· | chaotic context at K = {K})')
    for a in ax[r, :2]:
        a.set_xlim(0, TWO_PI); a.set_ylim(0, TWO_PI); a.set_xlabel('q'); a.set_ylabel('p')
    d = [x for x in lyap if x['K'] == K]
    for k in range(3):
        s = [x for x in d if x['kind'] == k]
        ax[r, 2].scatter([max(x['ftle'], 1e-4) for x in s], [max(x['lam1'], 1e-4) for x in s], s=8,
                         c=cols[k], label=['rotational', 'island', 'chaotic'][k])
    ax[r, 2].plot([1e-4, 1], [1e-4, 1], 'k:', lw=0.8)
    ax[r, 2].set_xscale('log'); ax[r, 2].set_yscale('log')
    ax[r, 2].set_xlabel('true FTLE (5000-step label)'); ax[r, 2].set_ylabel('learned-map λ1 (400 steps)')
    ax[r, 2].set_title(f'Lyapunov, K = {K}; mean λ1+λ2 = {np.mean([x["lam1"] + x["lam2"] for x in d]):.2e}')
    ax[r, 2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', f'learned_portraits_{name}.png'), dpi=95)

fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
for j, K in enumerate((0.97, 1.4)):
    f = ld_fields[K]; v = np.abs(f).max()
    im = ax[j].imshow(f.T, origin='lower', extent=[0, TWO_PI, 0, TWO_PI], cmap='RdBu_r', vmin=-v, vmax=v)
    plt.colorbar(im, ax=ax[j]); ax[j].set_title(f'log|det J| of learned map, K = {K}\n(0 = area preserving)')
    ax[j].set_xlabel('q'); ax[j].set_ylabel('p')
for k in range(3):
    s = [x for x in rows if x['kind'] == k]
    ax[2].plot([x['K'] for x in s], [x['K_eff'] for x in s], 'o-', c=cols[k],
               label=['rotational', 'island', 'chaotic'][k] + ' context')
ax[2].plot([0.4, 1.5], [0.4, 1.5], 'k:'); ax[2].axvline(K_C, c='0.6', ls=':')
ax[2].set_xlabel('true K of the context orbit'); ax[2].set_ylabel('K_eff implemented by learned map')
ax[2].set_title('in-context K inference (read off the learned map)'); ax[2].legend(fontsize=8)
for (m, n), col in zip(fams, plt.cm.viridis(np.linspace(0, 0.9, len(fams)))):
    s = [x for x in res_rows if x['n'] == n]
    ax[3].semilogy([x['K'] for x in s], [abs(x['R_true']) for x in s], '-', c=col, lw=1)
    s2 = [x for x in s if x['ok']]
    ax[3].semilogy([x['K'] for x in s2], [abs(x['R_learned']) for x in s2], 'o', c=col, ms=5, label=f'{m}/{n}')
ax[3].axhline(0.25, c='k', ls='--', lw=0.8); ax[3].axvline(K_C, c='0.6', ls=':')
ax[3].set_xlabel('K'); ax[3].set_ylabel('|residue|')
ax[3].set_title('Greene residues: true (lines) vs learned map (dots)'); ax[3].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', f'learned_map_{name}.png'), dpi=105)
print('saved', time.time() - t0)
