"""Bayes-optimal next-cell predictor for coarse-grained standard-map orbits (K known).

Prior: z_0 ~ Uniform(torus). Observations x_t = cell(z_t) (exact, noiseless). The posterior over z_t is
uniform on the cylinder set C_t = {z : cell(T^{-s} z) = x_{t-s}, s = 0..t} (T preserves area), and the
optimal predictive is P(x_{t+1} = c | x_{0..t}) = |T(C_t) cap cell_c| / |C_t|.

Particle approximation: particles uniform in the first cell, pushed through T, killed when they leave the
observed cell. When the effective number falls below P/4, survivors are resampled and jittered by a
Gaussian of width `jitter` (in units of the cell size) and re-projected into the current cell. For a
hyperbolic orbit the cylinder width shrinks like exp(-lambda t), so the jitter sets a resolution floor;
the predictive then approaches the entropy rate from above. If all particles die, the filter restarts
uniformly in the current cell (counted in `restarts`).

Returns per-step cross-entropy  -log P_hat(x_{t+1} | x_{0..t})  with predictive floor eps.
"""
import numpy as np
from numba import njit, prange

TWO_PI = 2.0 * np.pi


@njit(cache=True)
def _cell(q, p, nb):
    qi = int(np.floor((q % TWO_PI) / TWO_PI * nb))
    pi = int(np.floor((p % TWO_PI) / TWO_PI * nb))
    if qi >= nb:
        qi = nb - 1
    if pi >= nb:
        pi = nb - 1
    return qi * nb + pi


@njit(cache=True)
def _filter_one(tok, K, nb, P, jitter, eps, seed):
    np.random.seed(seed)
    T = tok.shape[0]
    h = TWO_PI / nb
    ce = np.empty(T - 1)
    qs = np.empty(P)
    ps = np.empty(P)
    alive = np.ones(P, dtype=np.bool_)
    counts = np.zeros(nb * nb)
    restarts = 0

    def _fill(c, qs, ps, alive):
        qi, pi = c // nb, c % nb
        for i in range(P):
            qs[i] = (qi + np.random.random()) * h
            ps[i] = (pi + np.random.random()) * h
            alive[i] = True

    _fill(tok[0], qs, ps, alive)
    for t in range(T - 1):
        # push forward and form the predictive
        counts[:] = 0.0
        n_alive = 0
        for i in range(P):
            if alive[i]:
                ps[i] = ps[i] + K * np.sin(qs[i])
                qs[i] = qs[i] + ps[i]
                counts[_cell(qs[i], ps[i], nb)] += 1.0
                n_alive += 1
        c = tok[t + 1]
        prob = (1.0 - eps) * counts[c] / max(n_alive, 1) + eps / (nb * nb)
        ce[t] = -np.log(prob)
        # condition on the observation
        n_alive = 0
        for i in range(P):
            if alive[i]:
                if _cell(qs[i], ps[i], nb) != c:
                    alive[i] = False
                else:
                    n_alive += 1
        if n_alive == 0:
            restarts += 1
            _fill(c, qs, ps, alive)
        elif n_alive < P // 4:
            idx = np.empty(n_alive, dtype=np.int64)
            j = 0
            for i in range(P):
                if alive[i]:
                    idx[j] = i
                    j += 1
            qi, pi = c // nb, c % nb
            nq = np.empty(P)
            npp = np.empty(P)
            for i in range(P):
                k = idx[np.random.randint(n_alive)]
                # jitter, then reflect into the observed cell
                a = qs[k] + jitter * h * np.random.randn()
                b = ps[k] + jitter * h * np.random.randn()
                lo_q = np.floor(qs[k] / TWO_PI) * TWO_PI + qi * h
                lo_p = np.floor(ps[k] / TWO_PI) * TWO_PI + pi * h
                a = min(max(a, lo_q), lo_q + h * (1 - 1e-12))
                b = min(max(b, lo_p), lo_p + h * (1 - 1e-12))
                nq[i] = a
                npp[i] = b
            qs[:] = nq
            ps[:] = npp
            alive[:] = True
    return ce, restarts


@njit(parallel=True, cache=True)
def oracle_ce(tok, K, nb, P=20000, jitter=1e-3, eps=1e-6, seed=0):
    """tok: (B, T) int cells, K: (B,). Returns (B, T-1) cross-entropies and restart counts."""
    B, T = tok.shape
    ce = np.empty((B, T - 1))
    rs = np.empty(B, dtype=np.int64)
    for b in prange(B):
        ce[b], rs[b] = _filter_one(tok[b], K[b], nb, P, jitter, eps, seed + b)
    return ce, rs
