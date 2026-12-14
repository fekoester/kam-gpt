"""Validation figure for the ground truth: phase portraits coloured by orbit class / action / FTLE,
Greene residues of golden approximants vs K, and the class composition vs K."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kamgpt.stdmap import label_orbits, orbits, K_C, TWO_PI
from kamgpt.upo import continue_orbit, fibonacci_approximants

rng = np.random.default_rng(0)
Ks = [0.6, 0.97, 1.3]
fig, ax = plt.subplots(3, 4, figsize=(17, 12.5))
cls_col = np.array(['#2b6cb0', '#38a169', '#c53030', '#a0aec0'])
names = ['rotational circle', 'island', 'chaotic', 'ambiguous']
for r, K in enumerate(Ks):
    B = 1500
    q0 = rng.uniform(0, TWO_PI, B); p0 = rng.uniform(0, TWO_PI, B)
    L = label_orbits(q0, p0, np.full(B, K))
    Z = np.mod(orbits(q0, p0, np.full(B, K), 300), TWO_PI)
    a = ax[r, 0]
    for k in (2, 3, 1, 0):
        sel = L['kind'] == k
        a.scatter(Z[sel, :, 0].ravel(), Z[sel, :, 1].ravel(), s=0.05, c=cls_col[k], rasterized=True)
    a.set_title(f'K = {K}: orbit class'); a.set_xlim(0, TWO_PI); a.set_ylim(0, TWO_PI)
    a = ax[r, 1]
    reg = (L['kind'] < 2) & np.isfinite(L['action'])
    a.scatter(Z[~reg, :, 0].ravel(), Z[~reg, :, 1].ravel(), s=0.05, c='0.85', rasterized=True)
    sc = a.scatter(Z[reg, :, 0].ravel(), Z[reg, :, 1].ravel(), s=0.05,
                   c=np.repeat(L['action'][reg], 300), cmap='viridis', rasterized=True)
    plt.colorbar(sc, ax=a, label='action I (or island area / 2π)')
    a.set_title('action'); a.set_xlim(0, TWO_PI); a.set_ylim(0, TWO_PI)
    a = ax[r, 2]
    sc = a.scatter(Z[:, :, 0].ravel(), Z[:, :, 1].ravel(), s=0.05,
                   c=np.repeat(np.log10(np.maximum(L['ftle'], 1e-5)), 300), cmap='magma', rasterized=True)
    plt.colorbar(sc, ax=a, label='log10 FTLE (2e4 steps)')
    a.set_title('finite-time Lyapunov exponent'); a.set_xlim(0, TWO_PI); a.set_ylim(0, TWO_PI)
    a = ax[r, 3]
    a.hist(L['digits'], bins=60, color='0.4')
    a.axvline(5, c='r', ls='--'); a.axvline(8, c='b', ls='--')
    a.set_title('weighted-Birkhoff digits (chaos < 5 < ambiguous < 8 < regular)')
    a.set_xlabel('digits')
for k in range(4):
    ax[0, 0].scatter([], [], c=cls_col[k], label=names[k])
ax[0, 0].legend(loc='upper right', fontsize=7, markerscale=3)
for a in ax[:, :3].ravel():
    a.set_xlabel('q'); a.set_ylabel('p')
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), '../figs/groundtruth_phase.png'), dpi=110)

# Residues and class composition vs K
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
Kg = np.linspace(0.0, 1.2, 241)
for (m, n) in fibonacci_approximants(10)[2:]:
    P, R, E = continue_orbit(np.pi, m, n, Kg, 0.01)
    if np.nanmax(R) < 0:  # pick elliptic family
        P, R, E = continue_orbit(0.0, m, n, Kg, 0.01)
        R = -R if np.nanmax(R) < 0 else R
    ax[0].semilogy(Kg, np.abs(R), label=f'{m}/{n}')
ax[0].axvline(K_C, c='k', ls=':'); ax[0].axhline(0.25, c='k', ls='--', lw=0.8)
ax[0].set_ylim(1e-6, 1e3); ax[0].set_xlabel('K'); ax[0].set_ylabel('|residue| (elliptic family)')
ax[0].set_title("Greene: residues of golden approximants\ncollapse at R*≈0.25 at K_c"); ax[0].legend(fontsize=7)

Kgrid = np.linspace(0.3, 2.0, 35)
frac = []; lam = []
for K in Kgrid:
    B = 2000
    L = label_orbits(rng.uniform(0, TWO_PI, B), rng.uniform(0, TWO_PI, B), np.full(B, K))
    frac.append([(L['kind'] == k).mean() for k in range(4)])
    ch = L['kind'] == 2
    lam.append(L['ftle'][ch].mean() if ch.any() else np.nan)
frac = np.array(frac)
ax[1].stackplot(Kgrid, frac.T, colors=cls_col, labels=names)
ax[1].axvline(K_C, c='k', ls=':'); ax[1].set_xlabel('K'); ax[1].set_ylabel('fraction of uniform ICs')
ax[1].legend(fontsize=7, loc='lower right'); ax[1].set_title('phase-space composition')
ax[2].plot(Kgrid, lam, 'o-', label='mean FTLE on chaotic orbits')
ax[2].plot(Kgrid, np.log(Kgrid / 2), '--', label='ln(K/2) (large-K asymptote)')
ax[2].axvline(K_C, c='k', ls=':'); ax[2].set_xlabel('K'); ax[2].set_ylabel('λ+ (nats / step)')
ax[2].set_ylim(0, None); ax[2].legend(fontsize=8)
ax[2].set_title('Lyapunov exponent = KS-entropy target (Pesin)')
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), '../figs/groundtruth_vsK.png'), dpi=110)
np.savez(os.path.join(os.path.dirname(__file__), '../data/composition_vsK.npz'), K=Kgrid, frac=frac, lam=lam)
print('done')
