"""Datasets: initial conditions + K + ground-truth labels are stored; orbits are regenerated on the fly
(numba, ~1e8 steps/s), so the training set is effectively a deterministic function of the stored ICs.

Observation model (v0): the state is coarse-grained on an nb x nb grid of the torus,
token = qbin * nb + pbin. Inputs to the model can be the bin centres (tokenized variant) or the exact
continuous state (continuous variant); the output is always a categorical over the nb^2 cells, so the
cross-entropy has the entropy rate of the partition process as its floor:
    h(L) = H(x_{t+1} | x_{t-L+1..t})  ->  h_mu(partition) <= h_KS = lambda_+  (Pesin; chaotic component)
and -> 0 on regular orbits (quasi-periodic rotation has zero entropy).
"""
import numpy as np
from .stdmap import label_orbits, orbits, TWO_PI


def sample_ics(n, K_range, rng):
    q0 = rng.uniform(0, TWO_PI, n)
    p0 = rng.uniform(0, TWO_PI, n)
    K = rng.uniform(K_range[0], K_range[1], n)
    return q0, p0, K


def make_split(n, K_range=(0.4, 1.6), seed=0, K_values=None, N_label=10000, chunk=20000):
    rng = np.random.default_rng(seed)
    q0, p0, K = sample_ics(n, K_range, rng)
    if K_values is not None:  # evaluation grid: equal counts per K
        K = np.repeat(np.asarray(K_values, float), int(np.ceil(n / len(K_values))))[:n]
    labs = {}
    for s in range(0, n, chunk):
        L = label_orbits(q0[s:s + chunk], p0[s:s + chunk], K[s:s + chunk], N=N_label)
        for k, v in L.items():
            labs.setdefault(k, []).append(v)
    labs = {k: np.concatenate(v) for k, v in labs.items()}
    return dict(q0=q0, p0=p0, K=K, **labs)


def torus(z):
    return np.mod(z, TWO_PI)


def tokenize(z, nb):
    """z: (..., 2) lifted or torus coordinates -> int tokens in [0, nb^2)."""
    zt = torus(z)
    idx = np.minimum((zt / TWO_PI * nb).astype(np.int64), nb - 1)
    return idx[..., 0] * nb + idx[..., 1]


def bin_centres(tok, nb):
    qb, pb = np.divmod(tok, nb)
    return np.stack([(qb + 0.5) * TWO_PI / nb, (pb + 0.5) * TWO_PI / nb], -1)


def batch_orbits(ds, idx, T):
    """(B, T, 2) lifted orbits for dataset rows idx."""
    return orbits(ds['q0'][idx], ds['p0'][idx], ds['K'][idx], T)
