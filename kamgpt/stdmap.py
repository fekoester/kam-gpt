"""Chirikov standard map: orbits, tangent dynamics, ground-truth labels.

Convention (lifted coordinates, both q and p in R):
    p' = p + K sin q
    q' = q + p'
Torus coordinates are (q mod 2pi, p mod 2pi). Tangent map (in (q, p) order):
    J(q) = [[1 + K cos q, 1],
            [    K cos q, 1]],   det J = 1.

Labels per orbit (computed from a long run, 2N iterations):
  omega   : winding number  <Delta q>/2pi, via the Das-Yorke weighted Birkhoff average
  digits  : -log10 |WB_[0,N) - WB_[N,2N)|; super-convergent (large) on regular
            orbits, O(1)-ish on chaotic ones (Sander & Meiss 2020)
  ftle    : finite-time Lyapunov exponent over 2N steps
  kind    : 0 = rotational invariant circle, 1 = island (rational omega = r/m), 2 = chaotic,
            3 = ambiguous (5 <= digits < 8; sticky orbits, thin chaotic layers)
  period  : m for islands, 0 otherwise
  action  : (1/2pi) * oint p dq for rotational circles; (island area)/2pi for islands;
            NaN for chaotic or when the curve reconstruction fails a quality check
"""
import numpy as np
from numba import njit, prange

TWO_PI = 2.0 * np.pi
K_C = 0.971635406  # Greene's critical K for the golden-mean circle


@njit(cache=True)
def step(q, p, K):
    p = p + K * np.sin(q)
    q = q + p
    return q, p


@njit(cache=True)
def orbit(q0, p0, K, n):
    """Lifted orbit of length n (including the initial point)."""
    out = np.empty((n, 2))
    q, p = q0, p0
    for t in range(n):
        out[t, 0] = q
        out[t, 1] = p
        q, p = step(q, p, K)
    return out


@njit(parallel=True, cache=True)
def orbits(q0, p0, K, n):
    """Batch of lifted orbits; q0, p0, K arrays of length B -> (B, n, 2)."""
    B = q0.shape[0]
    out = np.empty((B, n, 2))
    for b in prange(B):
        q, p = q0[b], p0[b]
        k = K[b]
        for t in range(n):
            out[b, t, 0] = q
            out[b, t, 1] = p
            q, p = step(q, p, k)
    return out


@njit(cache=True)
def _db_weights(N):
    w = np.empty(N)
    s = 0.0
    for n in range(N):
        t = (n + 1.0) / (N + 1.0)
        w[n] = np.exp(-1.0 / (t * (1.0 - t)))
        s += w[n]
    return w / s


@njit(cache=True)
def _label_one(q0, p0, K, N, w):
    """Returns omega, digits, ftle for one orbit using 2N iterations."""
    q, p = q0, p0
    vq, vp = 1.0, 0.0
    logsum = 0.0
    wb1 = 0.0
    wb2 = 0.0
    for n in range(2 * N):
        c = K * np.cos(q)
        # tangent vector update (Jacobian at the pre-image point)
        nq = (1.0 + c) * vq + vp
        npp = c * vq + vp
        nrm = np.sqrt(nq * nq + npp * npp)
        logsum += np.log(nrm)
        vq, vp = nq / nrm, npp / nrm
        q, p = step(q, p, K)
        f = p / TWO_PI  # = (q_{n+1} - q_n) / 2pi
        if n < N:
            wb1 += w[n] * f
        else:
            wb2 += w[n - N] * f
    diff = abs(wb1 - wb2)
    digits = -np.log10(diff + 1e-17)
    return wb2, digits, logsum / (2 * N)


@njit(parallel=True, cache=True)
def label_batch(q0, p0, K, N):
    B = q0.shape[0]
    w = _db_weights(N)
    omega = np.empty(B)
    digits = np.empty(B)
    ftle = np.empty(B)
    for b in prange(B):
        omega[b], digits[b], ftle[b] = _label_one(q0[b], p0[b], K[b], N, w)
    return omega, digits, ftle


def rational_approx(x, max_den, tol):
    """Smallest-denominator r/m with |x - r/m| < tol and m <= max_den, else (0, 0)."""
    for m in range(1, max_den + 1):
        r = np.round(x * m)
        if abs(x - r / m) < tol:
            return int(r), m
    return 0, 0


@njit(cache=True)
def _shoelace(x, y):
    s = 0.0
    n = x.shape[0]
    for i in range(n):
        j = (i + 1) % n
        s += x[i] * y[j] - x[j] * y[i]
    return 0.5 * abs(s)


@njit(cache=True)
def _action_rotational(q0, p0, K, n):
    z = orbit(q0, p0, K, n)
    qm = np.mod(z[:, 0], TWO_PI)
    pl = z[:, 1]
    pl = pl - TWO_PI * np.floor(np.mean(pl) / TWO_PI)
    idx = np.argsort(qm)
    qs = qm[idx]
    ps = pl[idx]
    # periodic trapezoid of p dq over [0, 2pi)
    s = 0.0
    maxgap = 0.0
    for i in range(n):
        j = (i + 1) % n
        dq = qs[j] - qs[i]
        if j == 0:
            dq += TWO_PI
        s += 0.5 * (ps[i] + ps[j]) * dq
        jump = abs(ps[j] - ps[i])
        if jump > maxgap:
            maxgap = jump
    return s / TWO_PI, maxgap


@njit(cache=True)
def _action_island(q0, p0, K, r, m, n):
    """Area/2pi of one island of a period-m chain, from the m-step subsequence."""
    z = orbit(q0, p0, K, n * m)
    x = np.empty(n)
    y = np.empty(n)
    for k in range(n):
        x[k] = z[k * m, 0] - TWO_PI * r * k
        y[k] = z[k * m, 1]
    cx = np.mean(x)
    cy = np.mean(y)
    ang = np.arctan2(y - cy, x - cx)
    idx = np.argsort(ang)
    xs = x[idx]
    ys = y[idx]
    A = _shoelace(xs, ys)
    # quality: max consecutive gap relative to mean gap (star-shapedness check)
    per = 0.0
    maxgap = 0.0
    for i in range(n):
        j = (i + 1) % n
        d = np.sqrt((xs[j] - xs[i]) ** 2 + (ys[j] - ys[i]) ** 2)
        per += d
        if d > maxgap:
            maxgap = d
    return A / TWO_PI, maxgap / (per / n)


def label_orbits(q0, p0, K, N=10000, digits_reg=8.0, digits_chaos=5.0, max_den=60, n_action=4000):
    """Full ground-truth labels. Arrays of length B. Returns dict of arrays."""
    q0 = np.ascontiguousarray(q0, dtype=np.float64)
    p0 = np.ascontiguousarray(p0, dtype=np.float64)
    K = np.ascontiguousarray(K, dtype=np.float64)
    omega, digits, ftle = label_batch(q0, p0, K, N)
    B = q0.shape[0]
    kind = np.full(B, 2, dtype=np.int8)
    period = np.zeros(B, dtype=np.int32)
    action = np.full(B, np.nan)
    for b in range(B):
        if digits[b] < digits_chaos:
            continue
        if digits[b] < digits_reg:
            kind[b] = 3  # ambiguous (sticky / thin layer)
            continue
        r, m = rational_approx(omega[b], max_den, 1e-8)
        if m == 0:
            kind[b] = 0
            I, gap = _action_rotational(q0[b], p0[b], K[b], n_action)
            if gap < 0.5:  # a graph p(q) should have small consecutive jumps
                action[b] = I
        else:
            kind[b] = 1
            period[b] = m
            nn = max(200, n_action // m)
            J, qual = _action_island(q0[b], p0[b], K[b], r, m, nn)
            if qual < 20.0:
                action[b] = J
    return dict(omega=omega, digits=digits, ftle=ftle, kind=kind, period=period, action=action)
