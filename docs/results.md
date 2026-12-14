# Results log

Newest first. Numbers come from the scripts named; figures are in `figs/`.

## 2026-12-14: Bayes oracle vs Pesin; pilot T at step 3000

Eval set: 7 K values × 600 orbits, 32×32 partition, T = 128 (`data/eval_grid.npz`, seed 12345).
Oracle: particle filter, 2×10⁴ particles, jitter 10⁻³ cell; restarts about 1e-3 per orbit.

**Oracle plateau (mean CE over the last 32 positions, chaotic orbits) vs mean FTLE:**

| K | oracle | FTLE | model (step 3000) |
|---|---|---|---|
| 0.5 | 0.170 | 0.069 | 0.682 |
| 0.7 | 0.135 | 0.078 | 0.780 |
| 0.9 | 0.122 | 0.088 | 0.707 |
| 0.97 | 0.118 | 0.095 | 0.715 |
| 1.05 | 0.134 | 0.125 | 0.710 |
| 1.2 | 0.200 | 0.185 | 0.792 |
| 1.4 | 0.271 | 0.261 | 0.840 |

- Above K_c the oracle is within 5–8% of λ+ (Pesin, approached from above at finite context).
- Below K_c it sits well above: chaos is confined to thin separatrix layers the 32² partition cannot
  resolve, so the partition is far from generating there, and stickiness slows convergence.
- Regular orbits: oracle CE falls to about 0.03 nats/step by t ≈ 100 and is still falling (zero-entropy rotation).

**Pilot T (0.96M params, K given), step 3000:** the CE curve flattens at t ≈ 10, at about 0.57
(regular) and 0.76 (chaotic) nats/step. It is far from the filter optimum on both. The model uses
about 10 steps of context.

![entropy](../figs/entropy_pilot_Kgiven.png)

## 2026-12-14: Ground truth validated

- Greene: K_n for golden approximants 1/2 … 377/610 converge alternately to 0.9716353 (|ΔK| ≈ 1e-7).
- Rotational-circle fraction of uniform ICs → 0 exactly at K_c; mean λ+ on chaotic orbits has a plateau of about
  0.09 below K_c and rises above it.
- Learned-map toolkit reproduces the exact map: log|det J| = 0 to 1e-16, Lyapunov = FTLE, residues to 1e-8.

![phase](../figs/groundtruth_phase.png)
![vsK](../figs/groundtruth_vsK.png)
