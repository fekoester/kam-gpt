"""Symmetric periodic orbits of the standard map and Greene residues.

Reversibility: T = I1 o I0 with involutions
    I0(q, p) = (-q, p + K sin q),   Fix(I0) = {q = 0 or pi (mod 2pi)}
    I1(q, p) = (p - q, p),          Fix(I1) = {2q - p = 0 (mod 2pi)}
A point z0 in Fix(I0) lies on a period-n orbit iff
    n even:  z_{n/2} in Fix(I0)         (then period = 2*(n/2))
    n odd :  z_{(n+1)/2} in Fix(I1)     (then period = 2*(n+1)/2 - 1)
With winding m (q advances by 2 pi m per period), in lifted coordinates the scalar conditions are
    n even:  h(p0) = q_{n/2} - q0 - pi m = 0
    n odd :  h(p0) = 2 q_j - p_j - 2 q0 - 2 pi m = 0,  j = (n+1)/2
At K = 0 the root is p0 = 2 pi m / n with h'(p0) = n/2 or n (well conditioned), so we continue in K
from 0 with Newton. Restricting to the symmetry line removes the K=0 degeneracy of the 2D problem.

Greene residue R = (2 - Tr M)/4 with M the monodromy matrix over one period.
"""
import numpy as np
from numba import njit

TWO_PI = 2.0 * np.pi


@njit(cache=True)
def _h_and_dh(p0, q0, K, m, n):
    q, p = q0, p0
    dq, dp = 0.0, 1.0  # derivative w.r.t. p0
    j = n // 2 if n % 2 == 0 else (n + 1) // 2
    for _ in range(j):
        c = K * np.cos(q)
        dp = dp + c * dq
        dq = dq + dp
        p = p + K * np.sin(q)
        q = q + p
    if n % 2 == 0:
        return q - q0 - np.pi * m, dq
    return 2 * q - p - 2 * q0 - TWO_PI * m, 2 * dq - dp


@njit(cache=True)
def monodromy(q0, p0, K, n):
    M00, M01, M10, M11 = 1.0, 0.0, 0.0, 1.0
    q, p = q0, p0
    for _ in range(n):
        c = K * np.cos(q)
        a, b, cc, d = 1.0 + c, 1.0, c, 1.0
        M00, M01, M10, M11 = (a * M00 + b * M10, a * M01 + b * M11,
                              cc * M00 + d * M10, cc * M01 + d * M11)
        p = p + K * np.sin(q)
        q = q + p
    return M00, M01, M10, M11, q, p


@njit(cache=True)
def _newton(p0, q0, K, m, n):
    for it in range(50):
        h, dh = _h_and_dh(p0, q0, K, m, n)
        if dh == 0.0 or not np.isfinite(h):
            return p0, False
        step = h / dh
        p0 -= step
        if abs(step) < 1e-13 * max(1.0, abs(p0)):
            h, dh = _h_and_dh(p0, q0, K, m, n)
            return p0, abs(h) < 1e-8
    return p0, False


@njit(cache=True)
def continue_orbit(q0, m, n, Ks, dk_max=0.01):
    """Continue the symmetric (m/n) orbit through q0 along increasing Ks (from K=0), with
    adaptive step size. Returns p0(K), residue(K), closure error(K)."""
    L = Ks.shape[0]
    P = np.full(L, np.nan)
    R = np.full(L, np.nan)
    E = np.full(L, np.nan)
    p_cur = TWO_PI * m / n
    K_cur = 0.0
    dk = dk_max
    for i in range(L):
        Kt = Ks[i]
        while K_cur < Kt:
            Kn = min(K_cur + dk, Kt)
            # secant predictor would be nicer; Newton from previous p is enough with small dk
            p_new, ok = _newton(p_cur, q0, Kn, m, n)
            if ok and abs(p_new - p_cur) < 0.05:
                p_cur, K_cur = p_new, Kn
                dk = min(dk * 1.5, dk_max)
            else:
                dk *= 0.5
                if dk < 1e-9:
                    return P, R, E
        if K_cur == Kt:
            p_cur, ok = _newton(p_cur, q0, Kt, m, n)
        M00, M01, M10, M11, qn, pn = monodromy(q0, p_cur, Kt, n)
        P[i] = p_cur
        R[i] = (2.0 - (M00 + M11)) / 4.0
        E[i] = abs(qn - q0 - TWO_PI * m) + abs(pn - p_cur)
    return P, R, E


def fibonacci_approximants(kmax):
    """(m, n) = (F_k, F_{k+1}) -> golden mean (sqrt5-1)/2."""
    F = [1, 1]
    while len(F) < kmax + 2:
        F.append(F[-1] + F[-2])
    return [(F[k], F[k + 1]) for k in range(1, kmax + 1)]


def residue_at(q0, m, n, K, dK=0.01):
    P, R, E = continue_orbit(q0, m, n, np.array([K]), dK)
    return R[-1], P[-1], E[-1]


def greene_Kc(kmax=12, target=0.25, Klo=0.9, Khi=1.02, dK=0.005):
    """For each golden approximant, the K where the elliptic (positive) residue equals `target`.
    Uses continuation from K=0 then bisection. Returns list of (m, n, q0, K_n)."""
    out = []
    for (m, n) in fibonacci_approximants(kmax):
        Ks = np.arange(0.0, Khi + 1e-12, dK)
        best = None
        for q0 in (0.0, np.pi):
            P, R, E = continue_orbit(q0, m, n, Ks)
            if np.nanmax(R[Ks >= Klo]) > 0:
                best = q0
        if best is None:
            continue
        lo, hi = Klo, Khi

        def f(K):
            r = residue_at(best, m, n, K, dK)[0]
            return np.inf if np.isnan(r) else r - target
        flo, fhi = f(lo), f(hi)
        if not (flo < 0 < fhi):
            out.append((m, n, best, np.nan))
            continue
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if f(mid) < 0:
                lo = mid
            else:
                hi = mid
        out.append((m, n, best, 0.5 * (lo + hi)))
    return out
