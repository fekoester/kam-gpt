"""Headline figure for the README: the learned map's own critical point K_c^θ (Greene) vs the true K_c.

Numbers are the final estimates recorded in docs/results.md (morning summary and the entries it cites).
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KC = 0.971635
rows = [  # label, K_c^θ, error bar, colour
    ('hidden K, clean orbits', 0.77, 0.0, '#f47230'),
    ('hidden K, 2% kicked states', 0.9645, 0.006, '#257de0'),
    ('hidden K, 10% kicked states', 0.9718, 0.002, '#257de0'),
    ('hidden K, K bottleneck + decoder fit', 0.97167, 1e-5, '#ee7fac'),
    ('K given, no kicks', 0.9716, 2e-4, '#7a7a7a'),
    ('K given, 10% kicks', 0.97153, 1e-4, '#7a7a7a'),
    ('reservoir computer, K given (closed loop)', 0.980, 0.0, '#f2a600'),
]
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False})
fig, ax = plt.subplots(figsize=(8.6, 3.6))
y = np.arange(len(rows))[::-1]
lt = 1e-4
for yi, (lab, k, e, c) in zip(y, rows):
    d = k - KC
    if d < -0.05:  # far off-scale: draw an arrow at the left edge
        ax.annotate('', xy=(-0.03, yi), xytext=(-0.012, yi),
                    arrowprops=dict(arrowstyle='->', color=c, lw=2))
        ax.text(-0.0105, yi, rf'  $K_c^\theta \approx {k:.2f}$ (off scale)',
                color=c, fontsize=8.5, ha='left', va='center')
        continue
    ax.errorbar(d, yi, xerr=e if e > 0 else None, fmt='o', color=c, ms=7, capsize=3, lw=1.6)
ax.axvline(0, color='#333333', lw=1)
ax.set_xscale('symlog', linthresh=lt, linscale=1.0)
ax.set_xlim(-0.03, 0.03)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
ax.tick_params(axis='y', length=0)
ax.grid(axis='x', color='#e6e6e6', lw=0.6)
ax.set_xlabel(r'$K_c^\theta - K_c$   (learned-map critical point minus true $K_c = 0.971635$; symlog axis)')
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_title('Where does the learned map lose its last golden KAM torus?', fontsize=11, pad=12)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), '..', 'figs', 'summary_kc.png')
fig.savefig(out, dpi=160, bbox_inches='tight')
print('saved figs/summary_kc.png')
