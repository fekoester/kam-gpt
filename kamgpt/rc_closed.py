"""Periodic orbits and Greene residues of a reservoir computer's CLOSED-LOOP dynamics.

The autonomous RC is a map on x = (r, z) in R^N x T^2:
    r' = (1 - a) r + a tanh(A r + W_in u(z) + (K - K0) w_K + b),     z' = angles(W_out [r', u(z), 1]).
With the echo-state property, the dynamics collapse onto an (approximately) invariant 2D "physical" manifold,
so a period-n orbit has two physical Floquet multipliers (mu1, mu2) and N strongly contracting reservoir ones.
The residue is R = (2 - mu1 - mu2)/4; R_sym = (2 sqrt(mu1 mu2) - mu1 - mu2)/4 removes uniform contraction.

Newton-Krylov on G(x) = (r_n - r_0, wrap(z_n - z_0)) with Jacobian-vector products by forward-mode AD,
GMRES for the linear solves and ARPACK for the leading Floquet multipliers. The initial guess drives the
reservoir with the context, then with the true m/n orbit repeated, so it starts on the physical manifold.
"""
import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, gmres, eigs

TWO_PI = 2.0 * np.pi
K0 = 1.0


class RCClosedLoop:
    def __init__(self, rc, K):
        t = lambda a: torch.as_tensor(a, dtype=torch.float64)
        self.rc, self.N, self.a = rc, rc.N, rc.leak
        self.A, self.W_in, self.b, self.W_out = t(rc.A), t(rc.W_in), t(rc.b), t(rc.W_out)
        self.Kd = t((float(K) - K0) * rc.w_K) if rc.use_K else torch.zeros(rc.N, dtype=torch.float64)
        self.K = float(K)

    @staticmethod
    def u(z):
        return torch.stack([torch.cos(z[0]), torch.sin(z[0]), torch.cos(z[1]), torch.sin(z[1])])

    def step(self, x):
        """x = (r, z) flattened (N+2,), z lifted. Returns the next state with z' lifted (q advances by a wrapped increment)."""
        r, z = x[:self.N], x[self.N:]
        u = self.u(z)
        r2 = (1 - self.a) * r + self.a * torch.tanh(self.A @ r + self.W_in @ u + self.Kd + self.b)
        y = self.W_out @ torch.cat([r2, u, torch.ones(1, dtype=x.dtype)])
        ang = torch.stack([torch.atan2(y[1], y[0]), torch.atan2(y[3], y[2])])
        z2 = z + torch.remainder(ang - z + np.pi, TWO_PI) - np.pi
        return torch.cat([r2, z2])

    def flow(self, x, n):
        for _ in range(n):
            x = self.step(x)
        return x

    def G(self, x, n):
        y = self.flow(x, n)
        d = y - x
        return torch.cat([d[:self.N], torch.remainder(d[self.N:] + np.pi, TWO_PI) - np.pi])

    def jvp(self, x, v, n):
        return torch.func.jvp(lambda xx: self.flow(xx, n), (x,), (v,))[1]

    def initial_state(self, ctx, cycle, reps=6):
        """Drive with the context (z_0..z_{L-1}) then the cycle repeated; return x = (r, z) at a cycle point."""
        rc = self.rc
        seq = np.concatenate([np.mod(ctx, TWO_PI), np.tile(np.mod(cycle, TWO_PI), (reps, 1))])
        r = torch.zeros(self.N, dtype=torch.float64)
        for zt in seq[:-1]:
            u = self.u(torch.as_tensor(zt))
            r = (1 - self.a) * r + self.a * torch.tanh(self.A @ r + self.W_in @ u + self.Kd + self.b)
        # state convention: x = (r_{t-1}, z_t) -> we return (r after consuming seq[-2], z = seq[-1])
        return torch.cat([r, torch.as_tensor(seq[-1])])

    def newton(self, x0, n, iters=25, tol=1e-9, gmres_tol=1e-10, max_step=0.2):
        x = x0.clone()
        for it in range(iters):
            g = self.G(x, n)
            ng = float(torch.linalg.norm(g))
            if ng < tol:
                break
            xc = x.clone()
            op = LinearOperator((self.N + 2,) * 2, dtype=np.float64,
                                matvec=lambda v: (self.jvp(xc, torch.as_tensor(v), n) - torch.as_tensor(v)).numpy())
            dx, info = gmres(op, -g.numpy(), rtol=gmres_tol, restart=80, maxiter=4)
            dx = torch.as_tensor(dx)
            s = float(torch.linalg.norm(dx[self.N:]))
            if s > max_step:
                dx = dx * (max_step / s)
            x = x + dx
        g = self.G(x, n)
        return x, float(torch.linalg.norm(g))

    def floquet(self, x, n, k=6):
        op = LinearOperator((self.N + 2,) * 2, dtype=np.float64,
                            matvec=lambda v: self.jvp(x, torch.as_tensor(v), n).numpy())
        mu = eigs(op, k=k, which='LM', return_eigenvectors=False, tol=1e-10, maxiter=2000)
        mu = mu[np.argsort(-np.abs(mu))]
        return mu

    def residue(self, x, n):
        mu = self.floquet(x, n)
        m1, m2 = mu[0], mu[1]
        tr = float(np.real(m1 + m2)); det = float(np.real(m1 * m2))
        R = (2 - tr) / 4
        R_sym = (2 * np.sqrt(abs(det)) - tr) / 4
        gap = float(np.abs(mu[2]) / np.abs(mu[1])) if len(mu) > 2 else np.nan   # physical vs reservoir separation
        return R, R_sym, det, gap, mu

    def winding(self, x, n):
        y = self.flow(x, n)
        return float((y[self.N] - x[self.N]) / TWO_PI)
