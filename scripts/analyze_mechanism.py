"""Mechanism tests for a continuous hidden-K run (model C):

Test 1, context parroting.
  * Parrot baseline F_kr (kamgpt/parrot.py, bandwidth by leave-one-out on the context) vs the transformer's
    learned map F_theta vs the true map T_K, on a grid, binned by distance to the context's support.
  * Closed-loop portraits and log|det J| fields of the parrot vs the transformer.
  * Attention at the free (query) position: mass on the k nearest context points in phase space, and on
    their *successors* i+1 (copying "what happened next", the induction-head analogue), vs chance.

Test 2, on-support Jacobians.
  Along true orbits (history = true orbit), J_t = dF_t/dz_t from the full autograd Jacobian of the
  sequence. Compared with the true tangent map along the same points: relative Jacobian error, log|det J_t|,
  finite-segment Lyapunov exponent (QR, t = 32..126), and the history dependence
  sum_{s<t} ||dF_t/dz_s|| / ||dF_t/dz_t|| (exactly 0 for the true Markov map).

Usage: python scripts/analyze_mechanism.py runs/cont_circ_hiddenK
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import math
import numpy as np
import torch
import torch.nn.functional as Fnn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.model import OrbitGPT
from kamgpt.learned_map import LearnedMap, wrap
from kamgpt.parrot import ParrotMap, loo_tau, torus_d2
from kamgpt.stdmap import orbits, label_orbits, TWO_PI

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
run = sys.argv[1]; name = os.path.basename(run.rstrip('/'))
root = os.path.join(os.path.dirname(__file__), '..')
ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
model = OrbitGPT(**ck['cfg']); model.load_state_dict(ck['model']); model = model.double().eval()
for p in model.parameters():
    p.requires_grad_(False)
L = 64
rng = np.random.default_rng(1)
res = {}
t0 = time.time()


def pick_orbits(K, kind, n, N=5000, n_try=600):
    q0 = rng.uniform(0, TWO_PI, n_try); p0 = rng.uniform(0, TWO_PI, n_try)
    lab = label_orbits(q0, p0, np.full(n_try, K), N=N)
    idx = np.where(lab['kind'] == kind)[0][:n]
    return q0[idx], p0[idx], lab['ftle'][idx]


def true_F(z, K):
    p = z[:, 1] + K * torch.sin(z[:, 0])
    return torch.stack([z[:, 0] + p, p], 1)


def grid(n=48):
    g = (torch.arange(n, dtype=torch.float64) + 0.5) * TWO_PI / n
    Q, P = torch.meshgrid(g, g, indexing='ij')
    return torch.stack([Q.ravel(), P.ravel()], 1)


def attention_rows(seq):
    """Attention weights of the last position, per layer and head: (n_layer, n_head, T)."""
    x = model.embed(seq)
    rows = []
    for blk in model.blocks:
        B, T, D = x.shape
        q, k, v = blk.qkv(blk.ln1(x)).split(D, -1)
        h = blk.h; dh = D // h
        q = q.view(B, T, h, dh).transpose(1, 2); k = k.view(B, T, h, dh).transpose(1, 2)
        att = (q[:, :, -1:] @ k.transpose(-1, -2)) / math.sqrt(dh)  # last query attends to all (causal ok)
        rows.append(torch.softmax(att, -1)[:, :, 0])  # (B, h, T)
        x = blk(x)
    return torch.stack(rows, 1)  # (B, n_layer, h, T)


# ======================= Test 1: parroting =======================
contexts = [(0.7, 2), (0.97, 2), (1.4, 2), (0.7, 1), (1.4, 1)]
t1 = []
portraits = {}
attn_all = {}
for (K, kind) in contexts:
    q0, p0, _ = pick_orbits(K, kind, 1)
    if len(q0) == 0:
        continue
    ctx = orbits(q0, p0, np.array([K]), L)[0]
    lm = LearnedMap(model, ctx)
    tau, _ = loo_tau(ctx)
    pm = ParrotMap(ctx, tau)
    z = grid(48)
    with torch.no_grad():
        Fm, Fp, Ft = lm.F(z), pm.F(z), true_F(z, K)
    dsup = torch.sqrt(torus_d2(z, torch.remainder(torch.as_tensor(ctx), TWO_PI)).min(-1).values).numpy()
    e = lambda a, b: torch.linalg.norm(wrap(a - b), dim=-1).numpy()
    e_mt, e_mp, e_pt = e(Fm, Ft), e(Fm, Fp), e(Fp, Ft)
    bins = np.quantile(dsup, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    binned = []
    for a, b in zip(bins[:-1], bins[1:]):
        s = (dsup >= a) & (dsup <= b)
        binned.append(dict(d_lo=float(a), d_hi=float(b), model_true=float(np.median(e_mt[s])),
                           model_parrot=float(np.median(e_mp[s])), parrot_true=float(np.median(e_pt[s]))))
    ld_m = lm.logdet_field(48).ravel(); ld_p = pm.logdet_field(48).ravel()
    # attention at the query position for grid points (subsample)
    sel = torch.as_tensor(rng.choice(len(z), 300, replace=False))
    seq = torch.cat([lm.ctx.expand(len(sel), -1, -1), z[sel][:, None]], 1)
    with torch.no_grad():
        A = attention_rows(seq)[..., :L].numpy()  # (B, nl, h, L) over context positions
    c_t = torch.remainder(torch.as_tensor(ctx), TWO_PI)
    D = torus_d2(z[sel], c_t).numpy()  # (B, L)
    kk = 5
    nn_idx = np.argsort(D, 1)[:, :kk]
    succ = np.clip(nn_idx + 1, 0, L - 1)
    m_nn = np.take_along_axis(A, nn_idx[:, None, None, :].repeat(A.shape[1], 1).repeat(A.shape[2], 2), -1).sum(-1).mean(0)
    m_su = np.take_along_axis(A, succ[:, None, None, :].repeat(A.shape[1], 1).repeat(A.shape[2], 2), -1).sum(-1).mean(0)
    attn_all[f'{K}_{kind}'] = dict(nn=m_nn.tolist(), succ=m_su.tolist(), chance=kk / L)
    # closed loop: parrot vs model, Lyapunov sums
    n_ic = 100
    z0 = torch.tensor(np.stack([rng.uniform(0, TWO_PI, n_ic), rng.uniform(0, TWO_PI, n_ic)], 1))
    lam_m, tr_m = lm.lyapunov(z0, n_steps=300, n_transient=0)
    lam_p, tr_p = pm.lyapunov(z0, n_steps=300, n_transient=0)
    portraits[(K, kind)] = (np.mod(ctx, TWO_PI), tr_m, tr_p)
    t1.append(dict(K=K, kind=kind, tau=tau, binned=binned,
                   logdet_corr=float(np.corrcoef(ld_m, ld_p)[0, 1]),
                   logdet_model_mean=float(ld_m.mean()), logdet_parrot_mean=float(ld_p.mean()),
                   lam_sum_model=float((lam_m[:, 0] + lam_m[:, 1]).mean()),
                   lam_sum_parrot=float((lam_p[:, 0] + lam_p[:, 1]).mean()),
                   lam1_model=float(lam_m[:, 0].mean()), lam1_parrot=float(lam_p[:, 0].mean()),
                   err_model_true_med=float(np.median(e_mt)), err_model_parrot_med=float(np.median(e_mp)),
                   err_parrot_true_med=float(np.median(e_pt))))
    print(f'T1 K={K} kind={kind} tau={tau:.3f} done {time.time()-t0:.0f}s', flush=True)
res['parrot'] = t1; res['attention'] = attn_all

# ======================= Test 2: on-support Jacobians =======================
T = 128
t2 = []
hist_curves = []


def seqF(zs):
    return zs + model(zs[None])[0]


jac_fn = torch.func.jacrev(seqF, chunk_size=32)
for K in (0.7, 0.97, 1.2, 1.4):
    for kind in (0, 1, 2):
        q0, p0, ftle = pick_orbits(K, kind, 8)
        for j in range(len(q0)):
            Z = orbits(q0[j:j + 1], p0[j:j + 1], np.array([K]), T)[0]
            zs = torch.tensor(np.mod(Z, TWO_PI))
            Jf = jac_fn(zs)  # (T, 2, T, 2)
            Jd = torch.stack([Jf[t, :, t, :] for t in range(T)]).numpy()
            c = K * np.cos(Z[:, 0])
            Jt = np.stack([np.stack([1 + c, np.ones(T)], -1), np.stack([c, np.ones(T)], -1)], 1)
            rel = np.linalg.norm(Jd - Jt, axis=(1, 2)) / np.linalg.norm(Jt, axis=(1, 2))
            ld = np.log(np.abs(np.linalg.det(Jd)))
            hist = np.array([np.linalg.norm(Jf[t, :, :t, :].numpy()) / np.linalg.norm(Jd[t]) if t > 0 else 0
                             for t in range(T)])
            hist_curves.append(hist)

            def qr_lyap(Js):
                Qm = np.eye(2); acc = np.zeros(2)
                for J in Js:
                    Qm, R = np.linalg.qr(J @ Qm)
                    d = np.diag(R); acc += np.log(np.abs(d)); Qm = Qm * np.sign(d)
                return acc / len(Js)
            s = slice(32, T - 1)
            lm_, lt_ = qr_lyap(Jd[s]), qr_lyap(Jt[s])
            t2.append(dict(K=K, kind=kind, ftle_label=float(ftle[j]), rel_err_med=float(np.median(rel[32:])),
                           logdet_mean=float(ld[32:].mean()), logdet_absmean=float(np.abs(ld[32:]).mean()),
                           lam1_model=float(lm_[0]), lam1_true=float(lt_[0]),
                           lam_sum_model=float(lm_.sum()), hist_ratio_med=float(np.median(hist[32:]))))
        print(f'T2 K={K} kind={kind} n={len(q0)} {time.time()-t0:.0f}s', flush=True)
res['onsupport'] = t2
res['hist_curve_mean'] = np.mean(hist_curves, 0).tolist()
json.dump(res, open(os.path.join(run, 'mechanism.json'), 'w'), indent=1)

# ======================= figures =======================
chaotic = [c for c in contexts if c[1] == 2 and c in portraits]
fig, ax = plt.subplots(len(chaotic), 4, figsize=(20, 4.8 * len(chaotic)))
for r, key in enumerate(chaotic):
    ctx, trm, trp = portraits[key]
    for a, tr, ttl, col in ((ax[r, 0], trm, 'transformer', 'tab:purple'), (ax[r, 1], trp, 'parrot (kernel copy of context)', 'tab:green')):
        a.plot(tr[:, 50:, 0].ravel(), tr[:, 50:, 1].ravel(), ',', c=col, alpha=0.6)
        a.plot(ctx[:, 0], ctx[:, 1], 'k.', ms=3, label='context (64 pts)')
        a.set_xlim(0, TWO_PI); a.set_ylim(0, TWO_PI); a.set_title(f'{ttl}: closed loop, K={key[0]}')
        a.set_xlabel('q'); a.set_ylabel('p')
    ax[r, 0].legend(fontsize=7, loc='upper right')
    d = [x for x in t1 if (x['K'], x['kind']) == key][0]
    mids = [0.5 * (b['d_lo'] + b['d_hi']) for b in d['binned']]
    a = ax[r, 2]
    a.plot(mids, [b['model_true'] for b in d['binned']], 'o-', label='|transformer − true|')
    a.plot(mids, [b['model_parrot'] for b in d['binned']], 's-', label='|transformer − parrot|')
    a.plot(mids, [b['parrot_true'] for b in d['binned']], '^--', label='|parrot − true|')
    a.set_xlabel('distance of query to context support'); a.set_ylabel('median one-step discrepancy')
    a.set_yscale('log'); a.legend(fontsize=7); a.set_title(f'whose map is it? (τ = {d["tau"]:.2f})')
    a = ax[r, 3]
    lab = ['transformer', 'parrot']
    a.bar([0, 1], [d['lam_sum_model'], d['lam_sum_parrot']], color=['tab:purple', 'tab:green'])
    a.set_xticks([0, 1]); a.set_xticklabels(lab); a.axhline(0, c='k', lw=0.6)
    a.set_title(f'closed-loop λ1+λ2   (log det corr = {d["logdet_corr"]:.2f})')
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', f'mech_parrot_{name}.png'), dpi=95)

# attention figure
keys = list(attn_all)
nl = len(attn_all[keys[0]]['nn']); nh = len(attn_all[keys[0]]['nn'][0])
fig, ax = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4), sharey=True)
for a, k in zip(np.atleast_1d(ax), keys):
    nn = np.array(attn_all[k]['nn']); su = np.array(attn_all[k]['succ'])
    xs = np.arange(nl * nh)
    a.bar(xs - 0.2, nn.ravel(), 0.4, label='5 nearest context pts')
    a.bar(xs + 0.2, su.ravel(), 0.4, label='their successors (i+1)')
    a.axhline(attn_all[k]['chance'], c='k', ls=':', label='chance (5/64)')
    a.set_xticks(xs); a.set_xticklabels([f'L{l}h{h}' for l in range(nl) for h in range(nh)], rotation=90, fontsize=7)
    K, kind = k.split('_'); a.set_title(f'K={K}, {["rot", "island", "chaotic"][int(kind)]} context')
np.atleast_1d(ax)[0].set_ylabel('attention mass of query position'); np.atleast_1d(ax)[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', f'mech_attention_{name}.png'), dpi=100)

# on-support figure
fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
cols = ['#2b6cb0', '#38a169', '#c53030']
for k in range(3):
    s = [x for x in t2 if x['kind'] == k]
    ax[0].scatter([x['lam1_true'] for x in s], [x['lam1_model'] for x in s], s=14, c=cols[k],
                  label=['rotational', 'island', 'chaotic'][k])
lim = [min(x['lam1_true'] for x in t2) - 0.02, max(x['lam1_true'] for x in t2) + 0.05]
ax[0].plot(lim, lim, 'k:'); ax[0].set_xlabel('true λ1 on the same 95-step segment')
ax[0].set_ylabel('λ1 from transformer Jacobians'); ax[0].set_title('on-support Lyapunov'); ax[0].legend(fontsize=7)
Ks = sorted({x['K'] for x in t2})
for k in range(3):
    ax[1].plot(Ks, [np.median([x['rel_err_med'] for x in t2 if x['K'] == K and x['kind'] == k] or [np.nan]) for K in Ks],
               'o-', c=cols[k])
    ax[2].plot(Ks, [np.median([x['logdet_absmean'] for x in t2 if x['K'] == K and x['kind'] == k] or [np.nan]) for K in Ks],
               'o-', c=cols[k], label=['rotational', 'island', 'chaotic'][k])
offsup = [x['logdet_model_mean'] for x in t1]
ax[1].set_yscale('log'); ax[1].set_xlabel('K'); ax[1].set_ylabel('median ||J_model − J_true|| / ||J_true||')
ax[1].set_title('on-support Jacobian error')
ax[2].set_xlabel('K'); ax[2].set_ylabel('⟨|log|det J_t||⟩ along orbit'); ax[2].set_yscale('log')
ax[2].set_title('on-support area defect (grid mean for comparison in text)'); ax[2].legend(fontsize=7)
hc = np.array(res['hist_curve_mean'])
ax[3].plot(np.arange(1, T), hc[1:]); ax[3].set_xlabel('position t')
ax[3].set_ylabel('Σ_{s<t}||∂F_t/∂z_s|| / ||∂F_t/∂z_t||'); ax[3].set_yscale('log')
ax[3].set_title('dependence on history (0 for the true Markov map)')
fig.tight_layout(); fig.savefig(os.path.join(root, 'figs', f'mech_onsupport_{name}.png'), dpi=100)
print('saved', time.time() - t0)
