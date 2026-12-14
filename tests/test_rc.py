"""Reservoir computer: the learned map must agree with the driven reservoir's own prediction."""
import numpy as np
import torch

from kamgpt.rc import Reservoir, RCMap, wrap
from kamgpt.stdmap import orbits, TWO_PI


def test_rcmap_matches_driven_prediction():
    rng = np.random.default_rng(0)
    rc = Reservoir(N=200, seed=0)
    z = np.mod(orbits(rng.uniform(0, TWO_PI, 20), rng.uniform(0, TWO_PI, 20), np.full(20, 1.0), 41), TWO_PI)
    rc.fit([(z, np.full(20, 1.0))])
    g = rc.predict_increment(z, np.full(20, 1.0))          # (20, 40, 2)
    lm = RCMap(rc, z[3, :40], K=1.0)                         # free point at position 40
    F = lm.F(torch.tensor(z[3, 40:41])).numpy()[0]
    # F(z_40) - z_40 is the increment predicted at position 40; compare with the driven prediction there
    g2 = rc.predict_increment(np.concatenate([z[3:4, :41], z[3:4, 40:41]], 1), np.array([1.0]))[0, 40]
    assert np.allclose(wrap(F - z[3, 40]), g2, atol=1e-10)


def test_rc_learns_standard_map_roughly():
    rng = np.random.default_rng(1)
    rc = Reservoir(N=400, seed=1)
    Ks = rng.uniform(0.4, 1.6, 300)
    z = np.mod(orbits(rng.uniform(0, TWO_PI, 300), rng.uniform(0, TWO_PI, 300), Ks, 65), TWO_PI)
    err = rc.fit([(z, Ks)], val=(z, Ks))
    assert err < 1e-2, err
