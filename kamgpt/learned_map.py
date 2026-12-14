"""The learned map of a continuous-variant OrbitGPT (head='reg').

Fix a context c = (z_0, ..., z_{L-1}) (e.g. L points of a true orbit at some K; K itself hidden from the
model). Placing a free point z at position L defines an autonomous map of the torus
    F_c(z) = z + g_theta(c, z),        g = predicted wrapped increment at position L.
Causal attention means z does not change the context, so F_c is a genuine 2D map. All quantities below
are for F_c:
  * J(z) = dF_c/dz via autograd (batched)
  * symplecticity defect  s(z) = log|det J(z)|   (in 2D:  J^T Omega J = Omega  <=>  det J = 1)
  * Lyapunov exponents of the closed loop z_{n+1} = F_c(z_n) via QR; lambda1 + lambda2 = <s>
  * periodic orbits by Newton on  wrap(F_c^n(z) - z) = 0, Floquet matrix M = prod J, residue (2 - tr M)/4
Computation is in float64 (the model is cast to double).
"""
import numpy as np
import torch

TWO_PI = 2.0 * np.pi


def wrap(x):
    return torch.remainder(x + np.pi, TWO_PI) - np.pi


class LearnedMap:
    def __init__(self, model, ctx, K=None):
        self.m = model.double().eval()
        self.ctx = torch.as_tensor(np.mod(ctx, TWO_PI), dtype=torch.float64)[None]  # (1, L, 2)
        self.L = self.ctx.shape[1]
        self.K = None if K is None else torch.tensor([float(K)], dtype=torch.float64)
        for p in self.m.parameters():
            p.requires_grad_(False)
        # 'symp' head: the shear coefficients at position L come from the residual stream at L-1, i.e. from
        # the context alone, so F_c is an explicit composition of shears; precompute them once (exact).
        self.coef = None
        if getattr(self.m, 'head_type', None) == 'symp':
            with torch.no_grad():
                x = self.m.embed(self.ctx, self.K)
                for blk in self.m.blocks:
                    x = blk(x)
                self.coef = self.m.head(self.m.lnf(x[:, -1])).view(1, self.m.n_shear, 2, 2, self.m.n_mode)
        # other heads: cache the context's keys/values per layer; the free point at position L then costs one
        # token's worth of compute (exactly equal to the full causal pass, see tests/test_learned_map.py).
        self.kv = None
        if self.coef is None and hasattr(self.m, 'blocks'):
            with torch.no_grad():
                x = self.m.embed(self.ctx, self.K)
                self.kv = []
                for blk in self.m.blocks:
                    D = x.shape[-1]
                    _, k, v = blk.qkv(blk.ln1(x)).split(D, -1)
                    self.kv.append((k, v))
                    x = blk(x)

    def _seq(self, z):
        B = z.shape[0]
        return torch.cat([self.ctx.expand(B, -1, -1), torch.remainder(z, TWO_PI)[:, None]], 1)

    def F(self, z):
        """z: (B, 2) tensor (lifted ok) -> (B, 2) lifted image (q advanced by the wrapped increment)."""
        if self.coef is not None:
            return z + self.m._shears(z, self.coef.expand(z.shape[0], -1, -1, -1, -1))
        if self.kv is not None:
            return z + self._cached_increment(z)
        K = None if self.K is None else self.K.expand(z.shape[0])
        g = self.m(self._seq(z), K)[:, -1]
        return z + g

    def _cached_increment(self, z):
        import math
        from .model import fourier_features
        m, B = self.m, z.shape[0]
        zt = torch.remainder(z, TWO_PI)
        x = m.inp(fourier_features(zt, m.n_freq)) + m.pos[self.L]
        if m.use_K:
            x = x + m.Kemb(self.K.view(1, 1).to(x.dtype))[0]
        for blk, (kc, vc) in zip(m.blocks, self.kv):
            D = x.shape[-1]; H = blk.h; dh = D // H
            q, k, v = blk.qkv(blk.ln1(x)).split(D, -1)
            kk = torch.cat([kc.expand(B, -1, -1), k[:, None]], 1).view(B, -1, H, dh)     # (B, L+1, H, dh)
            vv = torch.cat([vc.expand(B, -1, -1), v[:, None]], 1).view(B, -1, H, dh)
            att = torch.softmax(torch.einsum('bhd,bthd->bht', q.view(B, H, dh), kk) / math.sqrt(dh), -1)
            y = torch.einsum('bht,bthd->bhd', att, vv).reshape(B, D)
            x = x + blk.proj(y)
            x = x + blk.mlp(blk.ln2(x))
        out = m.head(m.lnf(x))
        if m.head_type == 'circ':
            ang = torch.stack([torch.atan2(out[:, 1], out[:, 0]), torch.atan2(out[:, 3], out[:, 2])], -1)
            out = torch.remainder(ang - zt + math.pi, 2 * math.pi) - math.pi
        return out

    def F_and_J(self, z):
        z = z.detach().clone().requires_grad_(True)
        Fz = self.F(z)
        rows = [torch.autograd.grad(Fz[:, i].sum(), z, retain_graph=(i == 0))[0] for i in range(2)]
        return Fz.detach(), torch.stack(rows, 1)  # J[b, i, j] = dF_i / dz_j

    def logdet_field(self, n=128):
        g = (torch.arange(n, dtype=torch.float64) + 0.5) * TWO_PI / n
        Q, P = torch.meshgrid(g, g, indexing='ij')
        z = torch.stack([Q.ravel(), P.ravel()], 1)
        out = []
        for s in range(0, len(z), 256):
            _, J = self.F_and_J(z[s:s + 256])
            out.append(torch.log(torch.abs(torch.linalg.det(J))))
        return torch.cat(out).view(n, n).numpy()

    def lyapunov(self, z0, n_steps=2000, n_transient=100):
        """Closed-loop Lyapunov exponents for a batch of initial points z0 (B, 2)."""
        z = torch.as_tensor(z0, dtype=torch.float64)
        B = z.shape[0]
        Qm = torch.eye(2, dtype=torch.float64).expand(B, 2, 2).clone()
        acc = torch.zeros(B, 2, dtype=torch.float64)
        traj = []
        for t in range(n_transient + n_steps):
            Fz, J = self.F_and_J(z)
            if t >= n_transient:
                Qm, R = torch.linalg.qr(J @ Qm)
                d = torch.diagonal(R, dim1=1, dim2=2)
                acc += torch.log(torch.abs(d))
                sgn = torch.sign(d)
                Qm = Qm * sgn[:, None, :]
            z = torch.remainder(Fz, TWO_PI)
            traj.append(z.numpy().copy())
        return (acc / n_steps).numpy(), np.stack(traj, 1)

    def periodic_orbit(self, z0, n, iters=40, tol=1e-10):
        """Newton on G(z) = wrap(F^n(z) - z). Returns z*, residue, |G|, monodromy, converged flag."""
        z = torch.as_tensor(z0, dtype=torch.float64).view(1, 2).clone()
        I = torch.eye(2, dtype=torch.float64)
        for it in range(iters):
            M = I.clone(); w = z.clone()
            for _ in range(n):
                w, J = self.F_and_J(w)
                M = J[0] @ M
            G = wrap(w - z)[0]
            if torch.linalg.norm(G) < tol:
                break
            dz = torch.linalg.solve(M - I, -G)
            step = torch.linalg.norm(dz)
            if step > 0.2:
                dz = dz * (0.2 / step)
            z = z + dz[None]
        R = float((2 - torch.trace(M)) / 4)
        return z[0].numpy(), R, float(torch.linalg.norm(G)), M.numpy(), bool(torch.linalg.norm(G) < 1e-6)

    def periodic_orbits(self, Z0, n, iters=60, tol=1e-10):
        """Batched Newton for several seeds at once. Z0: (B, 2). Returns z* (B,2), residues (B,), |G| (B,),
        monodromies (B,2,2), converged flags (B,). Same iteration as periodic_orbit, applied per seed."""
        z = torch.as_tensor(np.asarray(Z0), dtype=torch.float64).clone()
        B = z.shape[0]
        I = torch.eye(2, dtype=torch.float64).expand(B, 2, 2)
        done = torch.zeros(B, dtype=torch.bool)
        for it in range(iters):
            M = I.clone(); w = z.clone()
            for _ in range(n):
                w, J = self.F_and_J(w)
                M = J @ M
            G = wrap(w - z)
            nG = torch.linalg.norm(G, dim=1)
            done = nG < tol
            if done.all():
                break
            dz = torch.linalg.solve(M - I, -G[:, :, None])[:, :, 0]
            step = torch.linalg.norm(dz, dim=1, keepdim=True)
            dz = torch.where(step > 0.2, dz * 0.2 / step, dz)
            dz[done] = 0.0
            z = z + dz
        R = (2 - M.diagonal(dim1=1, dim2=2).sum(-1)) / 4
        return z.numpy(), R.numpy(), nG.numpy(), M.numpy(), (nG < 1e-6).numpy()

