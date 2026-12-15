"""Per-token anatomy of a ratio/local K head: statistics (a_s, b_s) against the ideal LS statistics.

anatomy(run) -> dict with b-sin^2 correlation, per-token error, and rms of sum_{s<=L} u_s (u_s = a_s - K b_s)
against the iid prediction. Used by scripts/fig_encoder.py and scripts/diag/diag_ratio.py.
"""
import os, sys, math
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from kamgpt.model import OrbitGPT, fourier_features
from kamgpt.stdmap import orbits


def head_stats(m, zt):
    """Raw (a, b) per token and K_hat (B, T)."""
    with torch.no_grad():
        Kh, _ = m.encode(zt)
        if m.khead == 'local':
            prev = torch.cat([zt[:, :1], zt[:, :-1]], 1)
            dz = torch.remainder(zt - prev + math.pi, 2 * math.pi) - math.pi
            o = m.loc(torch.cat([fourier_features(prev, m.n_freq), fourier_features(zt, m.n_freq), dz], -1))
        else:
            x = m.embed(zt)
            for blk in m.blocks:
                x = blk(x)
            o = m.Khead(m.lnf(x))
    o = o.double().numpy()
    b = np.log1p(np.exp(o[..., 1]))
    return b + o[..., 0], b, Kh.double().numpy()


def anatomy(run, B=512, seed=0):
    ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
    m = OrbitGPT(**ck['cfg']); m.load_state_dict(ck['model']); m.eval()
    rng = np.random.default_rng(seed)
    Ks = rng.uniform(0.5, 1.4, B)
    z = orbits(rng.uniform(0, 2 * np.pi, B), rng.uniform(0, 2 * np.pi, B), Ks, 128)
    a, b, Kh = head_stats(m, torch.tensor(z, dtype=torch.float32))
    K = Ks[:, None]
    s2 = np.sin(z[:, :-1, 0]) ** 2
    aa, bb = a[:, 1:], b[:, 1:]
    u = aa - K * bb
    cu = np.cumsum(u, 1)
    du = u - u.mean(1, keepdims=True)
    return dict(
        corr_b_sin2=float(np.corrcoef(bb.ravel(), s2.ravel())[0, 1]),
        b_over_sin2_median=float(np.median(bb / np.maximum(s2, 1e-3))),
        tok_err_median=float(np.median(abs(aa / bb - K))),
        u_mean=float(u.mean()), u_std=float(u.std()), b_mean=float(bb.mean()),
        orbit_mean_u_std=float(u.mean(1).std()), within_std=float(du.std()),
        autocorr=[float(np.mean(du[:, :-l] * du[:, l:]) / np.mean(du ** 2)) for l in (1, 2, 4, 8)],
        L=list(range(1, 128)),
        rms_cum_u=np.sqrt((cu ** 2).mean(0)).tolist(),
        iid_cum_u=(u.std() * np.sqrt(np.arange(1, 128))).tolist(),
        med_err=np.median(abs(Kh - K), 0).tolist())


if __name__ == '__main__':
    for run in sys.argv[1:]:
        r = anatomy(run)
        print(run)
        for k in ('corr_b_sin2', 'b_over_sin2_median', 'tok_err_median', 'u_std', 'b_mean', 'orbit_mean_u_std',
                  'within_std', 'autocorr'):
            print(f'  {k}: {r[k]}')
        for L in (2, 8, 32, 64, 127):
            print(f'  L={L}: rms sum u {r["rms_cum_u"][L - 1]:.3f}  iid {r["iid_cum_u"][L - 1]:.3f}')
