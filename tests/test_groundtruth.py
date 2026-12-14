"""Ground truth for the standard map: labels, Greene's K_c, Bayes oracle vs Pesin."""
import numpy as np

from kamgpt.stdmap import label_orbits, orbits, K_C
from kamgpt.upo import greene_Kc, residue_at
from kamgpt.data import tokenize
from kamgpt.oracle import oracle_ce


def test_action_reduces_to_p0_as_K_to_0():
    p0 = np.array([0.5, 1.7, 3.3, 5.1])
    L = label_orbits(np.zeros(4), p0, np.full(4, 1e-5))
    assert (L['kind'] == 0).all()
    assert np.allclose(L['action'], p0, atol=1e-4)


def test_no_rotational_circles_above_Kc():
    rng = np.random.default_rng(0)
    B = 1500
    L = label_orbits(rng.uniform(0, 2 * np.pi, B), rng.uniform(0, 2 * np.pi, B), np.full(B, 1.3))
    assert (L['kind'] == 0).sum() == 0


def test_period1_residue():
    R, _, _ = residue_at(np.pi, 0, 1, 0.8)
    assert abs(R - 0.8 / 4) < 1e-12


def test_greene_Kc():
    rows = greene_Kc(kmax=13)
    assert abs(rows[-1][3] - K_C) < 1e-6


def test_oracle_plateau_close_to_lyapunov_above_Kc():
    rng = np.random.default_rng(1)
    B, K = 300, 1.4
    q0, p0 = rng.uniform(0, 2 * np.pi, B), rng.uniform(0, 2 * np.pi, B)
    L = label_orbits(q0, p0, np.full(B, K))
    ch = L['kind'] == 2
    Z = orbits(q0[ch], p0[ch], np.full(ch.sum(), K), 97)
    ce, _ = oracle_ce(tokenize(Z, 32), np.full(ch.sum(), K), 32, 5000)
    plateau, lam = ce[:, -32:].mean(), L['ftle'][ch].mean()
    assert abs(plateau - lam) / lam < 0.2
