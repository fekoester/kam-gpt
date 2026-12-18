"""Per-token anatomy of the ratio K head: a_s, b_s vs the ideal LS statistics dp*sin q, sin^2 q."""
import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from kamgpt.model import OrbitGPT
from kamgpt.stdmap import orbits
torch.set_num_threads(3)
run = sys.argv[1]
ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
m = OrbitGPT(**ck['cfg']); m.load_state_dict(ck['model']); m.eval()
rng = np.random.default_rng(0)
B = 512
Ks = rng.uniform(0.5, 1.4, B)
z = orbits(rng.uniform(0, 2*np.pi, B), rng.uniform(0, 2*np.pi, B), Ks, 128)
with torch.no_grad():
    zt = torch.tensor(z, dtype=torch.float32)
    Kh, _ = m.encode(zt)
    if m.khead == 'local':
        import math
        from kamgpt.model import fourier_features
        prev = torch.cat([zt[:, :1], zt[:, :-1]], 1)
        dz = torch.remainder(zt - prev + math.pi, 2 * math.pi) - math.pi
        o = m.loc(torch.cat([fourier_features(prev, m.n_freq), fourier_features(zt, m.n_freq), dz], -1)).double().numpy()
    else:
        x = m.embed(zt)
        for blk in m.blocks: x = blk(x)
        o = m.Khead(m.lnf(x)).double().numpy()
b = np.log1p(np.exp(o[..., 1])); a = b + o[..., 0]
K = Ks[:, None]
s2 = np.sin(z[:, :-1, 0])**2                      # sin^2 q_{s-1}, aligned with token s=1..127
dp = z[:, 1:, 1] - z[:, :-1, 1]                   # = K sin q_{s-1} exactly
bb, aa = b[:, 1:], a[:, 1:]
u = aa - K * bb                                   # per-token residual; Khat-K = (lam0(K0-K)+sum u)/(lam0+sum b)
print(run)
r2=np.corrcoef(bb.ravel(), s2.ravel())[0,1]; ratio=bb/np.maximum(s2,1e-3); print(f'  b/sin^2 q: median {np.median(ratio):.3f}, IQR {np.percentile(ratio,25):.3f}-{np.percentile(ratio,75):.3f}'); print(f'  b vs sin^2 q_(s-1): corr {np.corrcoef(bb.ravel(), s2.ravel())[0,1]:.3f}; b at token 0: {b[:,0].mean():.3f}, mean b {bb.mean():.3f}')
print(f'  per-token Khat_s=a/b: median |a/b - K| {np.median(abs(aa/bb - K)):.2e}  (weighted rms u/b: {np.sqrt((u**2).sum()/ (bb**2).sum()):.2e})')
print(f'  u: mean {u.mean():+.2e} std {u.std():.2e}; mean b {bb.mean():.2e}')
# noise vs bias: per-orbit mean of u (systematic) vs fluctuation about it
um = u.mean(1, keepdims=True)
print(f'  per-orbit mean u: std {um.std():.2e};  within-orbit std {(u-um).std():.2e}')
# lag autocorrelation of within-orbit fluctuations
du = u - um
ac = [np.mean(du[:, :-l]*du[:, l:])/np.mean(du**2) for l in (1, 2, 4, 8)]
print('  autocorr lag1,2,4,8:', ' '.join(f'{c:+.2f}' for c in ac))
err = Kh.double().numpy()[:, -1] - Ks
pred_noise = np.sqrt((du**2).sum(1)) / (bb.sum(1))   # what iid-like noise alone would give
pred_bias = um[:, 0]*127 / bb.sum(1)
print(f'  K_hat(L=127)-K: median|.| {np.median(abs(err)):.2e}; noise-only scale {np.median(pred_noise):.2e}; per-orbit-bias scale {np.median(abs(pred_bias)):.2e}')
# does the bias depend on K (calibration) ?
c = np.polyfit(Ks, err, 2); print(f'  err vs K quadratic fit residual std {np.std(err-np.polyval(c,Ks)):.2e}, fit explains {1-np.var(err-np.polyval(c,Ks))/np.var(err):.2f} of var')
cu = np.cumsum(u, 1)
Ls = [1, 3, 7, 15, 31, 63, 126]
print('  rms sum_{s<=L} u_s :', ' '.join(f'L{L+1}:{np.sqrt((cu[:, L-1]**2).mean()):.3f}' for L in Ls))
print('  iid prediction     :', ' '.join(f'L{L+1}:{u.std()*np.sqrt(L):.3f}' for L in Ls))
eK = Kh.double().numpy() - K
print('  median|Khat_L-K|   :', ' '.join(f'L{L+1}:{np.median(abs(eK[:, L])):.1e}' for L in Ls))
# does sum u telescope? compare to h(z_L)-h(z_0) structure: correlation of cu at L with cu at L+k
print('  corr(cumsum u at L=63, at L=127):', f'{np.corrcoef(cu[:,62], cu[:,126])[0,1]:.2f}')
