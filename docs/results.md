# Results log

Newest first. Numbers come from the scripts named; figures are in `figs/`.

## 2026-12-14: Pilot T final (10k steps): entropy and probes

**Entropy.** CE over the last 32 positions: 0.38 rotational / 0.35 island / 0.53 chaotic, against the oracle's
0.04 / 0.03 / 0.18. The model now uses about 20 steps of context (about 10 at step 3000). Its excess over the
oracle is about 0.3 nats/step, roughly independent of class and FTLE, which points to a resolution limit: the
model never localizes the state within a cell. Example predictions (`figs/examples_pilot_Kgiven_K*.png`) put
the mass on the right 2–4 cells. Training curves are still falling. **Compute-limited.**

**Probes** (20k held-out-split orbits, t = 127; controls = Fourier features of the last k cells + K, K², K³):

| target | best layer | window-8 + K | window-32 + K |
|---|---|---|---|
| class (balanced acc.) | 0.893 (L1) | 0.897 | 0.902 |
| log FTLE (R²) | 0.689 (L1) | 0.646 | 0.656 |
| winding (R², regular) | 0.877 (L1) | 0.984 | 0.990 |
| action (R², rotational) | 0.971 (L1) | 0.999 | 0.999 |

Sanity check: layer 0 = window-1 + K exactly (0.778 vs 0.779). Information peaks at layer 1 and decays toward
the output (layer 4: winding R² 0.22), as the late layers specialize to the next-cell readout.
**Reading:** the pilot's residual stream carries no more about the KAM labels than a linear readout of the last
8 raw observations. No evidence of a learned invariant. This is a null result at this scale, consistent with
the entropy picture: the model has not learned the filter.

![training](../figs/training_pilot_Kgiven.png)
![examples](../figs/examples_pilot_Kgiven_K0.97.png)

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
