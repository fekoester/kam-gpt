"""Contraction tracking for continuous runs: on-support area defect over training and vs context length.

For a fixed set of true orbits (seeded), and for every checkpoint ckpt_step*.pt of each run given:
  J_t = dF_t/dz_t along the true orbit (full autograd Jacobian of the sequence),
  s_t = log|det J_t|, relative Jacobian error vs the true tangent map, lambda_1 on t = 32..126,
  history ratio  sum_{s<t}||dF_t/dz_s|| / ||dF_t/dz_t||.
For the final checkpoint, s_t vs t is fitted with a power law |s_t| ~ A t^-alpha (t >= 8).

Hypothesis (hidden K): z_t is both the state and evidence about K, so
    det J_t = 1 + sin(q_t) * dK_hat/dp_t,   dK_hat/dp_t = O(1/t)
predicting |s_t| ~ 1/t, and no systematic contraction when K is given.

Usage: python scripts/analyze_contraction.py runs/A runs/B ...
"""
import sys, os, json, glob, re, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.model import OrbitGPT
from kamgpt.stdmap import orbits, label_orbits, TWO_PI

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
runs = sys.argv[1:]
root = os.path.join(os.path.dirname(__file__), '..')
T = 128

# fixed orbit set
rng = np.random.default_rng(7)
orb = []
for K in (0.7, 0.97, 1.4):
    q0 = rng.uniform(0, TWO_PI, 600); p0 = rng.uniform(0, TWO_PI, 600)
    lab = label_orbits(q0, p0, np.full(600, K), N=5000)
    for kind in (0, 1, 2):
        idx = np.where(lab['kind'] == kind)[0][:5]
        for i in idx:
            orb.append((K, kind, orbits(q0[i:i + 1], p0[i:i + 1], np.array([K]), T)[0]))
print(f'{len(orb)} orbits', flush=True)


def true_J(Z, K):
    c = K * np.cos(Z[:, 0])
    return np.stack([np.stack([1 + c, np.ones(len(c))], -1), np.stack([c, np.ones(len(c))], -1)], 1)


def qr_lyap(Js):
    Qm = np.eye(2); acc = np.zeros(2)
    for J in Js:
        Qm, R = np.linalg.qr(J @ Qm)
        d = np.diag(R); acc += np.log(np.abs(d)); Qm = Qm * np.sign(d)
    return acc / len(Js)


def analyze(model):
    model = model.double().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    use_K = model.use_K
    out = []
    for (K, kind, Z) in orb:
        zs = torch.tensor(np.mod(Z, TWO_PI))
        Kt = torch.tensor([K], dtype=torch.float64)
        f = lambda x: x + model(x[None], Kt if use_K else None)[0]
        Jf = torch.func.jacrev(f, chunk_size=32)(zs).numpy()
        Jd = np.stack([Jf[t, :, t, :] for t in range(T)])
        Jt = true_J(Z, K)
        s = np.log(np.abs(np.linalg.det(Jd)))
        rel = np.linalg.norm(Jd - Jt, axis=(1, 2)) / np.linalg.norm(Jt, axis=(1, 2))
        hist = np.array([np.linalg.norm(Jf[t, :, :t, :]) / np.linalg.norm(Jd[t]) if t else 0. for t in range(T)])
        lm, lt = qr_lyap(Jd[32:T - 1]), qr_lyap(Jt[32:T - 1])
        out.append(dict(K=K, kind=kind, s=s, rel=rel, hist=hist, lam1=lm[0], lam1_true=lt[0], lamsum=lm.sum()))
    return out


summary = {}
curves = {}
t0 = time.time()
for run in runs:
    name = os.path.basename(run.rstrip('/'))
    cks = sorted(glob.glob(os.path.join(run, 'ckpt_step*.pt')), key=lambda p: int(re.findall(r'step(\d+)', p)[0]))
    if not cks:
        cks = [os.path.join(run, 'ckpt.pt')]
    rows = []
    for ckp in cks:
        ck = torch.load(ckp, weights_only=False)
        m = OrbitGPT(**ck['cfg']); m.load_state_dict(ck['model'])
        step = ck.get('step', ck.get('args', {}).get('steps', 0))
        res = analyze(m)
        row = dict(step=int(step))
        for kind, nm in ((0, 'rot'), (1, 'isl'), (2, 'chaos')):
            r = [x for x in res if x['kind'] == kind]
            row[f's_{nm}'] = float(np.mean([x['s'][32:].mean() for x in r]))
            row[f'rel_{nm}'] = float(np.median([np.median(x['rel'][32:]) for x in r]))
            row[f'lam1_{nm}'] = float(np.mean([x['lam1'] for x in r]))
            row[f'lam1true_{nm}'] = float(np.mean([x['lam1_true'] for x in r]))
            row[f'hist_{nm}'] = float(np.median([np.median(x['hist'][32:]) for x in r]))
        rows.append(row)
        print(name, row['step'], {k: round(v, 4) for k, v in row.items() if k.startswith('s_')}, f'{time.time()-t0:.0f}s', flush=True)
    summary[name] = rows
    # curves vs t for the last checkpoint
    S = np.array([x['s'] for x in res]); H = np.array([x['hist'] for x in res])
    kinds = np.array([x['kind'] for x in res])
    tt = np.arange(T)
    cur = {}
    for kind in (0, 1, 2):
        sm = S[kinds == kind].mean(0)
        sel = (tt >= 8) & (np.abs(sm) > 0)
        alpha, logA = np.polyfit(np.log(tt[sel]), np.log(np.abs(sm[sel]) + 1e-12), 1)
        cur[kind] = dict(s=sm.tolist(), hist=H[kinds == kind].mean(0).tolist(), alpha=float(-alpha), A=float(np.exp(logA)))
    curves[name] = cur
json.dump(dict(summary=summary, curves=curves), open(os.path.join(root, 'runs', 'contraction.json'), 'w'), indent=1)

# figure
cols = ['#2b6cb0', '#38a169', '#c53030']; kn = ['rotational', 'island', 'chaotic']
fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))
styles = ['-', '--', ':', '-.']
for ri, name in enumerate(summary):
    rows = summary[name]; st = [r['step'] for r in rows]
    for k, nm in enumerate(['rot', 'isl', 'chaos']):
        ax[0, 0].plot(st, [r[f's_{nm}'] for r in rows], styles[ri % 4], marker='o', c=cols[k], ms=3,
                      label=f'{name}, {kn[k]}')
        ax[0, 1].plot(st, [r[f'rel_{nm}'] for r in rows], styles[ri % 4], marker='o', c=cols[k], ms=3)
        ax[0, 2].plot(st, [r[f'lam1_{nm}'] - r[f'lam1true_{nm}'] for r in rows], styles[ri % 4], marker='o', c=cols[k], ms=3)
    for k in range(3):
        c = curves[name][k]; s = np.array(c['s'])
        ax[1, 0].plot(np.arange(1, T), s[1:], styles[ri % 4], c=cols[k], lw=1,
                      label=f'{name}, {kn[k]} (|s|~t^-{c["alpha"]:.2f})')
        ax[1, 1].loglog(np.arange(1, T), np.abs(s[1:]) + 1e-8, styles[ri % 4], c=cols[k], lw=1)
        ax[1, 2].loglog(np.arange(1, T), np.array(c['hist'])[1:], styles[ri % 4], c=cols[k], lw=1)
t = np.arange(8, T)
ax[1, 1].loglog(t, 1.0 / t, 'k:', lw=1, label='1/t')
ax[0, 0].axhline(0, c='k', lw=0.5); ax[0, 0].set_xlabel('training step'); ax[0, 0].set_ylabel('⟨log|det J_t|⟩, t ≥ 32 (on support)')
ax[0, 0].set_title('area defect over training'); ax[0, 0].legend(fontsize=6)
ax[0, 1].set_yscale('log'); ax[0, 1].set_xlabel('training step'); ax[0, 1].set_ylabel('median ||J − J_true|| / ||J_true||')
ax[0, 1].set_title('Jacobian error over training')
ax[0, 2].axhline(0, c='k', lw=0.5); ax[0, 2].set_xlabel('training step'); ax[0, 2].set_ylabel('λ1(model) − λ1(true), same segments')
ax[0, 2].set_title('Lyapunov bias over training')
ax[1, 0].axhline(0, c='k', lw=0.5); ax[1, 0].set_xlabel('position t (context length)'); ax[1, 0].set_ylabel('⟨log|det J_t|⟩')
ax[1, 0].set_title('area defect vs context length (final ckpt)'); ax[1, 0].legend(fontsize=6)
ax[1, 1].set_xlabel('t'); ax[1, 1].set_ylabel('|⟨log|det J_t|⟩|'); ax[1, 1].set_title('scaling with t'); ax[1, 1].legend(fontsize=7)
ax[1, 2].set_xlabel('t'); ax[1, 2].set_ylabel('history ratio'); ax[1, 2].set_title('dependence on earlier inputs')
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', 'contraction_tracking.png'), dpi=100)
print('saved')
