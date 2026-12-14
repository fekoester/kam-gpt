"""Parameter-aware reservoir computer (Kong, Fan, Grebogi & Lai 2021; Zhang, Fan, Wang & Wang, PRE 104, 024205)
for standard-map orbits, and its learned map.

State update (discrete time, leak a):
    r_t = (1 - a) r_{t-1} + a tanh(A r_{t-1} + W_in u(z_t) + (K - K0) w_K + b),   u(z) = (cos q, sin q, cos p, sin p)
Readout (ridge regression):  y_t = W_out [r_t, u(z_t), 1]  ~  u(z_{t+1}),   next angles = atan2 pairs.
use_K = False drops the K channel (hidden-K: K must be inferred from the driven reservoir state).

Learned map with a context c = (z_0..z_{L-1}): drive the reservoir to r_{L-1}, then for a free point z
    r'(z) = (1 - a) r_{L-1} + a tanh(A r_{L-1} + W_in u(z) + (K - K0) w_K + b),   F_c(z) = z + wrap(angles(W_out [r', u, 1]) - z),
exactly the analogue of the transformer's free point at position L.
"""
import numpy as np
import torch

from .learned_map import LearnedMap

TWO_PI = 2.0 * np.pi
K0 = 1.0


def feats(z):
    q, p = z[..., 0], z[..., 1]
    return np.stack([np.cos(q), np.sin(q), np.cos(p), np.sin(p)], -1)


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


class Reservoir:
    def __init__(self, N=1000, rho=0.6, sigma_in=0.5, sigma_K=0.5, leak=1.0, bias=0.2, use_K=True, seed=0):
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((N, N)) / np.sqrt(N)
        A *= rho / np.max(np.abs(np.linalg.eigvals(A)))
        self.A, self.N, self.leak, self.use_K = A, N, leak, use_K
        self.W_in = rng.uniform(-sigma_in, sigma_in, (N, 4))
        self.w_K = rng.uniform(-sigma_K, sigma_K, N) if use_K else np.zeros(N)
        self.b = rng.uniform(-bias, bias, N)
        self.W_out = None
        self.hp = dict(N=N, rho=rho, sigma_in=sigma_in, sigma_K=sigma_K, leak=leak, bias=bias, use_K=use_K, seed=seed)

    def drive(self, z, K, r0=None):
        """z: (B, T, 2) on the torus, K: (B,) -> states (B, T, N) (state after consuming z_t)."""
        B, T, _ = z.shape
        u = feats(z)
        r = np.zeros((B, self.N)) if r0 is None else r0
        drive_K = (K - K0)[:, None] * self.w_K[None]
        out = np.empty((B, T, self.N))
        for t in range(T):
            pre = r @ self.A.T + u[:, t] @ self.W_in.T + drive_K + self.b
            r = (1 - self.leak) * r + self.leak * np.tanh(pre)
            out[:, t] = r
        return out

    def design(self, states, z):
        B, T, N = states.shape
        return np.concatenate([states, feats(z), np.ones((B, T, 1))], -1)

    def fit(self, batches, washout=16, ridges=(1e-12, 1e-10, 1e-8, 1e-6, 1e-4), val=None):
        """batches: iterable of (z (B,T+1,2) torus, K (B,)). Accumulate normal equations, pick the ridge on val."""
        D = self.N + 5
        XtX = np.zeros((D, D)); XtY = np.zeros((D, 4))
        for z, K in batches:
            X = self.design(self.drive(z[:, :-1], K), z[:, :-1])[:, washout:].reshape(-1, D)
            Y = feats(z[:, 1:])[:, washout:].reshape(-1, 4)
            XtX += X.T @ X; XtY += X.T @ Y
        scale = np.trace(XtX) / D
        best = None
        for lam in ridges:
            W = np.linalg.solve(XtX + lam * scale * np.eye(D), XtY).T
            self.W_out = W
            if val is None:
                best = (0.0, lam, W); break
            err = self.val_mse(*val)
            if best is None or err < best[0]:
                best = (err, lam, W)
        self.W_out, self.ridge = best[2], best[1]
        return best[0]

    def predict_increment(self, z, K):
        """z: (B, T+1, 2) torus. Returns wrapped predicted increments for positions 0..T-1 (B, T, 2)."""
        s = self.drive(z[:, :-1], K)
        y = self.design(s, z[:, :-1]) @ self.W_out.T
        ang = np.stack([np.arctan2(y[..., 1], y[..., 0]), np.arctan2(y[..., 3], y[..., 2])], -1)
        return wrap(ang - z[:, :-1])

    def val_mse(self, z, K, last=32):
        g = self.predict_increment(z, K)
        tgt = wrap(z[:, 1:] - z[:, :-1])
        return float(np.mean((wrap(g - tgt)[:, -last:] ** 2).sum(-1)))  # same metric as scripts/train.py

    def state_dict(self):
        return dict(A=self.A, W_in=self.W_in, w_K=self.w_K, b=self.b, W_out=self.W_out, hp=self.hp,
                    ridge=getattr(self, 'ridge', np.nan))

    @classmethod
    def from_state(cls, d):
        hp = d['hp'].item() if hasattr(d['hp'], 'item') else d['hp']
        rc = cls.__new__(cls)
        rc.A, rc.W_in, rc.w_K, rc.b, rc.W_out = d['A'], d['W_in'], d['w_K'], d['b'], d['W_out']
        rc.N, rc.leak, rc.use_K, rc.hp = rc.A.shape[0], hp['leak'], hp['use_K'], hp
        return rc


class RCMap(LearnedMap):
    """Learned map F_c of a reservoir computer; inherits Jacobians, Lyapunov, Newton from LearnedMap."""

    def __init__(self, rc, ctx, K=None):
        self.rc = rc
        ctx = np.mod(np.asarray(ctx, float), TWO_PI)
        self.L = ctx.shape[0]
        Kv = 0.0 if (K is None or not rc.use_K) else float(K)
        if rc.use_K and K is None:
            raise ValueError('parameter-aware RC needs K')
        r = rc.drive(ctx[None], np.array([Kv]))[0, -1]
        t = lambda a: torch.as_tensor(a, dtype=torch.float64)
        self.r_prev = t(r)
        self.A, self.W_in, self.b, self.W_out = t(rc.A), t(rc.W_in), t(rc.b), t(rc.W_out)
        self.drive_K = t((Kv - K0) * rc.w_K)
        self.pre0 = self.A @ self.r_prev + self.drive_K + self.b      # context part of the pre-activation
        self.coef = None
        self.K = None

    def F(self, z):
        zt = torch.remainder(z, TWO_PI)
        u = torch.stack([torch.cos(zt[:, 0]), torch.sin(zt[:, 0]), torch.cos(zt[:, 1]), torch.sin(zt[:, 1])], -1)
        r = (1 - self.rc.leak) * self.r_prev + self.rc.leak * torch.tanh(self.pre0 + u @ self.W_in.T)
        y = torch.cat([r, u, torch.ones(len(z), 1, dtype=z.dtype)], -1) @ self.W_out.T
        ang = torch.stack([torch.atan2(y[:, 1], y[:, 0]), torch.atan2(y[:, 3], y[:, 2])], -1)
        return z + torch.remainder(ang - zt + np.pi, TWO_PI) - np.pi
