# Results log

The project's lab notebook: every experiment with its numbers, newest first. For the overview, start with the
[README](../README.md). Numbers come from the scripts named; figures are in `figs/`.

## Summary (2026-12-15): what the main runs established

**Question.** Does a small transformer, trained on standard-map orbits, learn a map whose own KAM structure
(Greene residues, last golden torus) matches the true one?

**Answer: yes, to 1e-4, but only once two specific failure modes are removed.**

| model (0.8M-param GPT, 10k steps) | K_c^θ (true 0.971635) | limiting factor |
|---|---|---|
| hidden K, clean orbits (circ or symp head) | ≈ 0.77 | the learned map is a *local chart*, accurate only near the actual next state |
| hidden K, symp head, 2% kicked states | 0.9645 ± 0.006 | residual off-orbit shape error (4–6e-3) |
| hidden K, symp head, 10% kicked states (2 seeds) | 0.9718 ± 0.002 | in-context K inference scatter, 1.5e-3 |
| **hidden K, K bottleneck + decoder fit of K** (2 runs, with/without kicks) | **0.97167** (34/55 within 4e-5) | decoder error 2–5e-5 |
| **K given, symp head** (with or without kicks) | **0.97153 ± 1e-4** (kicks), 0.9716 ± 2e-4 (none) | 1e-4 map error |
| K given or kicked, circ head (not area-preserving) | 3/5 is right; orbits of period ≥ 13 mostly not found | dissipation / non-symplectic error |
| reservoir computer, K given, closed loop | 0.980 | biased toward regularity |

**Key findings**
1. **The local-chart pathology is caused by in-context inference of K, not by the architecture.**
   - A K-given model trained on clean orbits generalises off-orbit to 1e-4.
   - A hidden-K model must read K from the history, and on clean data it learns a map that is correct only for
     states consistent with that history.
   - Training on 2–10% *kicked* states (the next input is perturbed, the target is still T(x)) forces the
     factorisation "infer K, then apply T_K". With it the off-orbit error drops 30× and the spurious area
     contraction disappears.
   - This is a clean dose-response result, replicated across seeds and heads.
2. **With K given and an exactly area-preserving head, the learned map reproduces the golden-approximant
   thresholds 3/5 … 34/55 to within 1e-4.** That includes their alternation and geometric convergence, with
   ratios of successive differences 2.47, 2.54, 2.62, 2.57 against the true 2.46, 2.55, 2.55, 2.70. The residues
   track the true ones over 10 decades. Figure: `figs/greene_cont_symp_kick_Kgiven.png`.
3. **In-context inference.**
   - The kicked hidden-K model identifies K from a single transition: the median error drops from 0.36 to 0.02
     between L = 1 and L = 2.
   - The error saturates at 1.5e-3 by L ≈ 16.
   - The rest of the map keeps sharpening, roughly as L^(−0.35). Figure: `figs/kinference.png`.
4. **Exact symplecticity matters for high-period structure.** Unconstrained heads give the right 3/5
   threshold but lose most period-13+ orbits. The kicked circ map has zero *mean* area defect but a ±2%
   *pointwise* one (⟨|log det J|⟩ = 0.022). This turns elliptic points into sinks and breaks the tori under
   iteration.
5. **Closed-loop metrics are blind to all this.** Valid-prediction time and twin Lyapunov exponents barely
   distinguish the models. The Greene residue of the learned map is a far sharper probe of whether "the physics"
   was learned. The reservoir computer gets the dynamics right only in its closed loop, not as an input-output
   map.

**Open threads / suggested next steps**
- **Hidden-K precision: solved by the K bottleneck** (see the 2026-12-15 entry). The transformer is limited
  by its amortised K estimate, which stays at 1e-3 whatever the size, steps or supervision. Fitting the
  model's own learned decoder to the context transitions gives K to ~1e-6 and the K-given-level Greene
  thresholds, with or without kicks. Encoder improvements (2026-12-15 evening entry): transition inputs and an
  exact least-squares readout do not help the transformer, because its attention-based estimate bypasses them.
  A per-transition statistic with no attention learns the LS weighting: 6e-4 at 10k steps, 1.1e-4 at 100k,
  6.8e-5 at 300k (16× the transformer). The gain per decade of steps is shrinking. The remaining floor is the invariant-measure average of the statistic's
  approximation error.
- **Critical scaling.** Done out to 144/233 (see the 2026-12-15 entry): each context has a constant offset
  δK(c), with spread 1.4e-4, and K_c^θ = 0.97170 ± 0.00014. Next would be the self-similar orbit scaling.
- **Penalty instead of architecture.** Can a symplecticity penalty, ‖JᵀΩJ − Ω‖ on kicked points, substitute
  for the symp head?
- **Write-up.** The kick result plus the Greene-as-probe framing is the paper-shaped contribution, relative to
  the parameter-aware reservoir-computing literature (Kong, Patel & Ott, Zhang et al.).

---

## 2026-12-15 (evening): Improving the encoder. Attention-based K readouts plateau at 1e-3; a per-transition statistic halves it

**Question.** The K bottleneck reaches K-given precision only through the decoder fit (`BN_REFINE`, ~1e-6).
The amortised encoder K̂ stays at ~1e-3. Can a better encoder close that gap?

**Variants** (all: d128, 4 layers, bottleneck, `--dec_detach`, no kicks, 10k steps, same data and schedule).
- `--enc_trans`: each token also receives z_{t−1} (Fourier features) and the wrapped increment Δz_t, so one token
  sees a whole transition without an attention hop.
- `--khead ratio`: K̂_t = (λ₀K₀ + Σ_{s≤t} a_s)/(λ₀ + Σ_{s≤t} b_s), with b_s ≥ 0, read from the residual stream.
  This is the posterior mean of a Bayesian linear regression. It is exact least squares if a = Δp sin q_{s−1}
  and b = sin² q_{s−1}, since Δp = K sin q_{s−1} exactly. σ_t ∝ (λ₀ + Σb)^(−1/2) comes for free.
- `--khead local`: the same ratio readout, but a_s and b_s come from a per-token MLP (2×128, GELU) of the single
  transition (z_{s−1}, z_s). There is no attention, and the transformer is not used at all.

| encoder | median abs(K̂−K), L = 2 / 8 / 32 / 127 | K_eff − K at Greene contexts: std (median abs) | late-orbit MSE rot / isl / chaos |
|---|---|---|---|
| transformer, direct head (baseline) | 0.17 / 6.2e-3 / 1.6e-3 / 1.1e-3 | 2.6e-3 (1.3e-3) | 1.6 / 4.8 / 14 e-6 |
| + transition inputs | 0.15 / 8.8e-3 / 1.5e-3 / 1.1e-3 | 1.6e-3 (1.2e-3) | 1.2 / 2.2 / 7.0 e-6 |
| ratio head | 0.08 / 1.3e-2 / 3.0e-3 / 1.8e-3 | 2.6e-3 (1.8e-3) | 2.2 / 4.1 / 15 e-6 |
| transition inputs + ratio head | 0.08 / 1.4e-2 / 2.8e-3 / 1.6e-3 | 2.7e-3 (1.5e-3) | 2.5 / 3.2 / 8.9 e-6 |
| **local per-transition statistic** | **0.034 / 3.7e-3 / 1.2e-3 / 6.4e-4** | **1.3e-3 (7.6e-4)** | **0.66 / 2.1 / 0.74 e-6** |
| local + decoder fit of K (`BN_REFINE`) | 6.5e-6 / 1.9e-6 / 1.4e-6 / 1.3e-6 | — | — |
| **local, 100k steps** | **4.8e-3 / 7.9e-4 / 1.8e-4 / 1.5e-4** | **3.5e-4 (1.4e-4)** | **0.05 / 0.35 / 0.03 e-6** |
| local 100k + decoder fit of K | 5.4e-7 / 1.6e-7 / 1.4e-7 / 1.3e-7 | 2.8e-5 (3.8e-5) at the true K | — |

Greene thresholds in K_eff coordinates are the same for every variant: K_n^θ − K_n = +3 to +10 (×1e-5), as
expected for a one-parameter decoder family. The encoder only decides *which* member of the family a context
selects.

**Neither change to the transformer helps.** All four transformer encoders follow nearly the same learning
curve, and their drops track the cosine LR decay. The anatomy of the ratio head (`scripts/diag/diag_ratio.py`, on 512 random
orbits) shows why:
- b_s does not track sin² q_{s−1} (correlation 0.14). The weights are roughly uniform.
- The per-token estimates a_s/b_s are off by about 7%, but their errors are strongly anticorrelated
  (lag-1 autocorrelation −0.35). As a result Σ_{s≤L} u_s, with u_s = a_s − K b_s, grows from 0.5 to 1 between
  L = 4 and 64, against 1.0 to 4.4 for iid errors.
- So the network computes a running K̂ with attention and writes a_s = K̂_s·den_s − K̂_{s−1}·den_{s−1}. The sum
  telescopes and the ratio head turns back into a direct head. The exact readout is bypassed, not used.

**Removing attention from the statistics forces the regression.** With the local head the sums cannot
telescope through a running estimate.
- The network learns the least-squares weighting: b_s ≈ 6.4·sin² q_{s−1}, correlation 0.87.
- K̂ halves at large L and is 2–5× better at small L. It was still improving when the LR decayed.
- The late-orbit map error is the best of any hidden-K model, 1e-6.
- It also trains 20× faster (0.04 s/step), since no transformer pass is needed.
The local head is not specific to the standard map. For any Markov system the log-likelihood factorises over
transitions, log p(z_{1:L} | K) = Σ_s log p(z_s | z_{s−1}, K), so per-transition sufficient statistics summed over
the context are the general structure. Their ratio is exact when K enters linearly. The transformer does not
discover this factorisation on its own.

**What sets the remaining floor: ergodic averaging of approximation error.** Control (`scripts/diag/sup_stat.py`): the same
MLP is trained *directly* on the ideal statistics (Δp sin q_{s−1}, sin² q_{s−1}).
- Per token it is far more precise: K from one transition to 2.6e-3, against 2.4e-2 end to end.
- But at L = 127 it is worse, 1.2e-3 against 6e-4, and flat in L: 1.3e-3 at L = 8, 1.2e-3 at L = 127.
- The approximation error ε(z) is a smooth field on the torus. Along a quasi-periodic orbit,
  (1/L) Σ_s ε(z_s) → ⟨ε⟩_μ, the average over that orbit's invariant measure. This is a nonzero bias per torus,
  not noise, so it does not average away.
- The K floor is therefore ⟨ε_a − K ε_b⟩_μ / ⟨b⟩_μ. End-to-end training optimises exactly this orbit-averaged
  quantity, which is why it wins at large L despite noisier tokens.
- The decoder fit avoids the problem, because its only learned function is the 1-D map K ↦ shear coefficients,
  fitted to 1e-5.

**Longer training: 100k steps (local head, d_loc 128).**
- The encoder reaches median abs(K̂−K) = 1.1e-4 at L = 127 (EVAL), 10× better than any transformer encoder.
  At the Greene contexts K_eff − K has median 1.4e-4 and std 3.5e-4, against 1.3e-3 and 2.6e-3 for the
  transformer. The amortised encoder alone is now close to K-given precision.
- The precision scales roughly as steps^(−0.75): 6.4e-4 at 10k steps, 1.1e-4 at 100k.
- Anatomy: corr(b, sin² q) = 0.93 and b ≈ 7.1·sin² q. The per-token error is 0.4%, down from 2.5%. The
  L = 127 error (1.09e-4) equals the per-orbit-bias scale exactly, as the invariant-measure argument predicts.
- The decoder sharpens too. The decoder fit of K now gives 1.3e-7, and the late-orbit map MSE is 3–35e-8.
- Width does not matter. A d_loc 512 run tracks d_loc 128 at matched steps: median abs(K̂−K) at L = 127 is
  1.5e-3 against 1.6e-3 at step 40k, on the same one-cycle schedule. The run was stopped by the session's 2 h
  job limit at step 49.6k; resume it from runs/cont_symp_bnd_local512_100k_hiddenK/ckpt.pt (step 45k). The
  precision is limited by optimisation steps, not by the capacity of the statistic network.
- **300k steps (d_loc 128; resumed once from the step-180k checkpoint).**

  | steps | median abs(K̂−K) at L = 127 (EVAL) | K-inference sweep, L = 2 / 8 / 32 / 127 | K_eff − K at Greene contexts: std (median abs) |
  |---|---|---|---|
  | 10k | 5.1e-4 | 3.4e-2 / 3.7e-3 / 1.2e-3 / 6.4e-4 | 1.3e-3 (7.6e-4) |
  | 100k | 1.1e-4 | 4.8e-3 / 7.9e-4 / 1.9e-4 / 1.5e-4 | 3.5e-4 (1.4e-4) |
  | 300k | 6.8e-5 | 4.3e-3 / 4.0e-4 / 1.3e-4 / 8.5e-5 | 2.1e-4 (8.3e-5) |

  - The precision keeps improving, but the exponent flattens from ~0.65 (10k → 100k) to ~0.45–0.5
    (100k → 300k). The steps^(−0.75) prediction (~5e-5) was too optimistic.
  - The rms error (6.8e-4 at L = 127) is ~8× the median. It is dominated by a few outlier contexts.
  - Anatomy: corr(b, sin² q) = 0.93; per-token error 0.23%. The per-orbit mean of u has std 2.9e-4, giving a
    bias scale of 2.9e-4/⟨b⟩ ≈ 1.2e-4. This is still the ergodic-averaging floor, now 10× lower.
  - The decoder fit of K reaches 1.0e-7 at L ≥ 8. With the true K, the decoder's K_eff − K is −1e-5 ± 8e-6.
  - Late-orbit map MSE: rot 2e-8, isl 2e-7, chaos 1e-8.
  - The Greene thresholds in K_eff coordinates are unchanged: +4 to +7e-5 for 3/5 … 34/55.

Figure: `figs/encoder.png` (`scripts/fig_encoder.py`):
- (a) K inference vs L;
- (b) encoder precision during training;
- (c) the summed statistic Σu against the iid prediction. It telescopes for the transformer and partly
  averages for the local head.

Code: `kamgpt/model.py` (`OrbitGPT.encode`, `--enc_trans`, `--khead ratio|local`, `--d_loc`). Runs:
`runs/cont_symp_bnd_{trans,ratio,transratio,local}_hiddenK`. Tests: `test_encoder_variants`,
`test_local_head_is_least_squares`.

---

## 2026-12-15: K bottleneck: the learned map becomes a one-parameter family, and hidden K reaches K-given precision

**Architecture** (`--bottleneck`, symp head, hidden K; `kamgpt/model.py`). The context can reach the map only
through one scalar.
- **Encoder.** The transformer reads z_0…z_t and outputs K̂_t and log σ_t. It is trained with the Gaussian NLL
  ½(K̂_t − K)²/σ_t² + log σ_t.
- **Decoder.** A 2-layer MLP of one scalar gives the shear coefficients, c = dec(K̂_{t−1}). The map at position
  t is therefore exactly symplectic, and it depends on the history only through K̂.
- **Loss.** MSE[F(·; K̂)] + MSE[F(·; K_true)] + NLL.
- With `--dec_detach` (v2), the K̂ path does not update the decoder.
- All runs: 0.8M params, 10k steps, lr 1e-3. `BN_TRUE_K=1` evaluates the decoder at the true K.
  `BN_REFINE=1` replaces K̂ by K* = argmin_K Σ_t |dec_K(z_t) − z_{t+1}|² over the context: Gauss–Newton from
  K̂, using only the learned decoder, never the true map.

**v1 (decoder trained end to end through K̂).**
- Every threshold is offset by about ±2e-3: +2.2e-3 without kicks, −1.9e-3 with kicks, constant from 5/8 to
  34/55.
- The decoder's grid error rms|dec(K) − T_K| is 3–9e-4.
- Cause: early positions, where the median |K̂_1 − K| is 0.09, dominate the decoder gradient. The decoder then
  learns a blurred E[T_K | K̂] instead of T_K.

**v2 (`--dec_detach`).**

| | hidden K, kicks (10k) | bottleneck, no kicks | bottleneck, kicks |
|---|---|---|---|
| late MSE rot / isl / chaos | 3.6 / 9.8 / 3.1e-6 | 1.6 / 4.8 / 13.8e-6 | 2.5 / 39 / 1.4e-6 |
| decoder rms\|dec(K) − T_K\| (grid, K = 0.5–1.4) | — | 1.0–3.4e-5 | 2.4–8.3e-5 |
| encoder: median \|K̂ − K\| at L = 8 / 64 / 127 | 3.8 / 1.2 / 1.3e-3 (K_eff) | 6.2 / 1.5 / 1.1e-3 | 2.8 / 1.0 / 1.2e-3 |
| decoder fit: median \|K* − K\| at L = 2 / 8 / 127 | — | 7e-6 / 2.5e-6 / 1.8e-6 | 7e-6 / 1.5e-6 / 1.2e-6 |
| K_eff − K across Greene contexts, encoder | 0.000 ± 0.0015 | +0.0001 ± 0.0026 | −0.0001 ± 0.0013 |
| K_eff − K across Greene contexts, decoder fit | — | 0.0000 ± 0.000002 | 0.0000 ± 0.000001 |
| off-orbit error at K = 0.97, r = 0 → 1.8 | 1.5 → 1.9e-3 | 1.2 → 1.0e-3 (flat) | 0.4 → 0.3e-3 (flat) |

**Greene thresholds with K fitted by the decoder.** Both models give, for 3/5 through 34/55:

K_n^θ − K_n = +6, +6, +6, +6, +5, +4 (×1e-5), each ± 1e-5.

- Extrapolating 21/34 → 34/55 with ratio 2.6 gives **K_c^θ = 0.97167 (no kicks) and 0.97167 (kicks)**, against
  the true 0.971635.
- That is better than the K-given transformer (0.97153) and about 60× more precise than the best earlier
  hidden-K model (0.9721 ± 0.0019 at 30k steps).
- Periodic orbits are found for 120–130 of 130 (K, context) pairs at every period.

**Reading.**
1. **The local-chart pathology disappears without kicks.**
   - The old no-kick hidden-K model's error grows from 1e-3 at the orbit to 6e-2 one unit away. Its K_c^θ was
     ≈ 0.77.
   - The bottleneck model's error is *flat* in r. It is a pure K offset, because the map cannot depend on the
     history except through K̂.
   - Kicks were needed only because an unconstrained transformer can use the history as a shortcut. Removing the
     shortcut architecturally does the same job.
2. **Map and inference separate exactly.**
   - Expressed in K_eff, the Greene thresholds of the encoder path, the true-K readout and the refined path are
     identical. The learned maps form a one-parameter family dec(·), exactly like T_K. Context only selects a
     point on it.
   - The decoder alone gets every golden threshold to ≤ 6e-5.
3. **The amortised encoder is the bottleneck, at about 1e-3, and supervision did not fix it.**
   - Direct NLL supervision of K̂ leaves the scatter where kicks, 3× steps or 6× parameters left it.
   - Yet the data identify K exactly from one transition. The decoder fit achieves this: |K* − K| < 1e-5 already
     at L = 2.
   - The encoder learns a smooth statistical estimate, not the algebraic inversion K = Δp / sin q. Island orbits
     with sin q ≈ const are its worst cases, where errors of 0.03–0.4 persist to L = 127.
   - The learned model nevertheless *contains* everything needed. One scalar optimisation of its own decoder over
     the context, which is in-context system identification, recovers K to 1e-6.
4. **Bottom line for the project question.** A transformer trained on raw orbits, with K hidden, yields a map
   whose last-KAM-torus threshold matches the true K_c to 4e-5, provided:
   - the architecture is exactly symplectic;
   - the context is forced through a parameter bottleneck;
   - K is read out by fitting the learned map rather than by the amortised guess.

Figure: `figs/bottleneck.png`:
- (a) K inference versus L;
- (b) off-orbit error versus distance from the actual next state;
- (c) Greene thresholds: old hidden-K (30k), bottleneck plus decoder fit, K-given.

---

## 2026-12-15: 6× larger model (d256, 4.8M params) at equal steps: capacity is not the bottleneck

`cont_symp_kick_hiddenK_d256` uses the recipe of `cont_symp_kick_hiddenK`: symp head, hidden K, 10% kicks of
size 0.3, 10k OneCycle steps, lr 1e-3. The only change is d = 256 with 6 layers (4.8M params, against 0.8M).
Training was resumed once, from step 7500.

| | d128, 10k | **d256, 10k** | d128, 30k |
|---|---|---|---|
| params | 0.8M | 4.8M | 0.8M |
| late MSE rot / isl / chaos | 3.6 / 9.8 / 3.1e-6 | 2.9 / 5.2 / 2.1e-6 | 1.3 / 1.6 / 0.8e-6 |
| K_eff − K (Greene contexts) | −0.0002 ± 0.0015 | −0.0005 ± 0.0014 | −0.0003 ± 0.0010 |
| median \|K_eff − K\|, L = 8 / 16 / 64 | 3.8 / 1.7 / 1.2e-3 | 2.9 / 1.4 / 1.1e-3 | 1.6 / 1.2 / 0.9e-3 |
| shape error, L = 64 / 127 | 2.7 / 2.3e-3 | 2.2 / 1.8e-3 | 1.6 / 1.3e-3 |
| off-orbit (local-chart) error | 1.3–2.6e-3 | 0.8–2.3e-3 | 0.4–1.5e-3 |

**Greene thresholds**, loglin estimator, 5 contexts per K:

| m/n | true K_n | d256 K_n^θ |
|---|---|---|
| 3/5 | 0.9779 | 0.9787 ± 0.0020 |
| 5/8 | 0.9690 | 0.9725 (fit degenerate, ±0.04) |
| 8/13 | 0.9726 | 0.9741 ± 0.0044 |
| 13/21 | 0.9712 | 0.9722 ± 0.0062 |
| 21/34 | 0.9718 | 0.9727 ± 0.0071 |
| 34/55 | 0.9716 | 0.9716 ± 0.0037 |

- **K_c^θ ≈ 0.9719 ± 0.004**, extrapolating 21/34 → 34/55 with ratio 2.6.
- Periodic orbits are found for 95–100% of (K, context) pairs, up to 34/55.
- The thresholds are biased high by about +1e-3. This matches the K_eff bias of −5e-4: the learned map is
  slightly "less nonlinear" than the K it is fed.

**Reading.**
- 6× the parameters at fixed steps buys about 1.3–1.8× on every metric.
- 3× the steps at fixed size buys 2–4×, at half the compute of the d256 run.
- The K-inference curve of d256 (`figs/kinference.png`, olive) lies on top of the 10k d128 curve. The 30k curve
  (grey) is clearly lower.
- So the hidden-K precision is limited by optimisation and data (how many distinct K's and contexts the model
  sees), not by capacity.
- Caveat: lr and warmup were not retuned for the wider model. With 10k steps it may simply be undertrained.
- Next candidates:
  - an explicit K bottleneck: predict K̂ from the context, then condition the map on K̂, with an auxiliary loss
    on K̂;
  - more K values per batch;
  - a longer d256 run, to see whether the two axes combine.

Figures: `figs/greene_cont_symp_kick_hiddenK_d256.png`, `figs/kinference.png`, `figs/local_chart.png`.

---

## 2026-12-15: 3× longer training (30k steps) helps hidden-K modestly; the K-inference floor scales slowly

`cont_symp_kick_hiddenK_30k` uses the recipe of `cont_symp_kick_hiddenK` (symp head, hidden K, 10% kicks of
size 0.3) with 30k instead of 10k OneCycle steps. It was resumed three times after container restarts, from the
full optimizer/schedule checkpoint.

| | 10k steps (seed 0) | 30k steps |
|---|---|---|
| late MSE rot / isl / chaos | 3.6e-6 / 9.8e-6 / 3.1e-6 | 1.3e-6 / 1.6e-6 / 0.8e-6 |
| K_eff − K (Greene contexts) | 0.000 ± 0.0015 | −0.0003 ± 0.0010 |
| median \|K_eff − K\|, L = 8 / 64 | 0.0038 / 0.0012 | 0.0016 / 0.0009 |
| shape error, L = 127 | 2.3e-3 | 1.3e-3 |
| off-orbit (local-chart) error | 1.3–2.6e-3 | 0.4–1.5e-3 |

**Greene thresholds** (coarse plus fine grid, 5 contexts per K):

| m/n | true K_n | 30k K_n^θ | 10k K_n^θ |
|---|---|---|---|
| 3/5 | 0.9779 | 0.9792 ± 0.0011 | 0.9770 ± 0.0014 |
| 5/8 | 0.9690 | 0.9691 ± 0.0017 | 0.9695 ± 0.0021 |
| 8/13 | 0.9726 | 0.9734 ± 0.0018 | 0.9729 ± 0.0018 |
| 13/21 | 0.9712 | 0.9717 ± 0.0019 | 0.9714 ± 0.0020 |
| 21/34 | 0.9718 | 0.9722 ± 0.0019 | 0.9718 ± 0.0020 |
| 34/55 | 0.9716 | 0.9720 ± 0.0019 | — |

- **K_c^θ = 0.9721 ± 0.0019**, extrapolating 21/34 → 34/55 with ratio 2.6. All thresholds are within 1σ of the
  true ones.
- **The bootstrap errors hardly shrink.** They are dominated by the per-context spread of K_eff over only 5
  contexts per K.
- **Reading:**
  - 3× the training gives a 3× lower on-orbit MSE and a 2× lower map-shape error.
  - The in-context K-inference scatter improves only 1.5× (1.5e-3 → 1.0e-3), roughly ∝ steps^(−0.37).
  - Inference also converges faster in L: by L = 8 the median error is already near its floor.
  - The hidden-K Greene estimate stays at the ±2e-3 level. Getting to the K-given 1e-4 level by brute-force
    training alone would take orders of magnitude more compute. A larger model, or an explicit inference
    bottleneck, are the obvious next experiments.

## 2026-12-15: Critical scaling out to 144/233 on the K-given model: each context is a slightly shifted critical map

`scripts/analyze_critical.py` (K-given models; elliptic golden orbits up to F_12/F_13 = 144/233; grid spacing
2.5e-4 in K). Outputs: `runs/cont_symp_kick_Kgiven/critical.json` (2 contexts, K = 0.9685–0.979) and
`critical_narrow.json` (8 contexts, K = 0.9705–0.973). Figure: `figs/critical_cont_symp_kick_Kgiven.png`.

**Each context's own sequence is easy to read.** K_n^θ(c) − K_n, in units of 1e-5, for n = 21 … 233:

| context | 21 | 34 | 55 | 89 | 144 | 233 | K_c^θ(c) |
|---|---|---|---|---|---|---|---|
| 0 | −1.3 | +1.3 | +2.0 | +2.6 | +2.3 | +2.4 | 0.971658 |
| 1 | −5.6 | +10.9 | +22.6 | +18.0 | +19.6 | +18.9 | 0.971825 |
| 2 | −5.9 | +23.1 | +33.5 | +29.3 | +30.8 | +30.2 | 0.971937 |
| 3 | −3.6 | −16.2 | −1.2 | −7.1 | −5.1 | −5.9 | 0.971577 |
| 4 | −24.7 | +18.8 | +14.4 | +13.8 | +12.6 | +13.1 | 0.971764 |
| 5 | +36.5 | +4.6 | +15.2 | +10.4 | +11.9 | +11.2 | 0.971748 |
| 6 | +13.2 | −8.7 | −6.2 | −7.2 | −6.9 | −7.0 | 0.971564 |
| 7 | −7.2 | −2.4 | −20.1 | −7.9 | −9.2 | −10.5 | 0.971532 |

- **K_c^θ(c)** is extrapolated from 144 and 233 with the ratio 2.6.
- **From n ≈ 55 on, the offset of each context is constant to ~1e-5.** So each frozen context defines a map with a
  well-defined critical point K_c^θ(c), approached the same way the true map approaches K_c, just shifted by a
  context-dependent δK(c).
- **Context 0 reproduces the true successive-difference ratios** (2.92, 2.27, 2.86, 2.35 against
  2.70, 2.52, 2.86, 2.35).
- **Distribution over 8 contexts:**

  | | value |
  |---|---|
  | K_c^θ, mean ± std | **0.97170 ± 0.00014** |
  | standard error of the mean | 5e-5 |
  | true K_c | 0.971635 |
  | mean bias | +6.5e-5 (1.3σ) |

- **The spread of 1.4e-4 matches the map's ~1e-4 off-orbit error and the K_eff scatter of 1e-4.** Even with K
  given, the context perturbs the map at this level. The pooled estimate in the earlier entry (0.97153, from 5
  different chaotic contexts) is within this spread.

**Reading.** The model's error does not damage the *critical structure*, meaning the residue fan, the
alternation and the geometric approach out to period 233. It acts like a small, context-dependent
renormalisation of K, which is the most benign kind of error a learned map can have.

## 2026-12-14 (night): circ + kicks, Greene: without exact area preservation the high-period orbits disappear

`cont_circ_kick_hiddenK`, coarse plus fine grid (`runs_greene_circ_kick.log`).

| m/n | true K_n | learned K_n^θ | orbits found |
|---|---|---|---|
| 3/5 | 0.9779 | 0.983 ± 0.004 | 95/130 |
| 5/8 | 0.9690 | no crossing | 75/130 |
| 8/13 | 0.9726 | no crossing | 20/130 |
| 13/21 | 0.9712 | no crossing | 8/130 |
| 21/34 | 0.9718 | no crossing | 4/130 |

Newton converges for fewer and fewer of the seeds as the period grows. This is the same pattern as the K-given
circ model, even though this map is globally accurate (shape error 8e-3, |log det| ≈ 3e-3).

**Cause: a zero-mean but pointwise ±2% area defect.** Settled by `scripts/analyze_learned_map.py`
(`figs/learned_portraits_cont_circ_kick_hiddenK.png`).

| model | ⟨log\|det J\|⟩ over the torus | ⟨\|log\|det J\|\|⟩ | shape error |
|---|---|---|---|
| circ, hidden K, no kicks | −0.094 | 0.26 | 0.16 |
| circ, hidden K, kicks | −0.0004 | **0.022** | 0.005 |
| symp (either) | 0 | 0 (exact) | — |

- **What the kicks removed:** the *mean* contraction.
- **What remains:** local compression and expansion of ±2% that cancel on average. Over an n-step orbit this
  accumulates to n·0.02 ≈ 0.26 for n = 13. That is comparable to the stability angles of near-critical
  island chains, so the elliptic orbits turn into sinks or sources, or are destroyed.
- **The portraits show it directly:**
  - At K = 0.7 the learned map's rotational tori break up.
  - The elliptic fixed point (π, 0) becomes a spiral sink.
  - Regular orbits acquire spurious λ1 ~ 1e-2.
- **Consequence:** mechanisms (a) and (b) are the same thing. A non-symplectic error of 2% in the local Jacobian
  determinant is fatal to long-period KAM structure, even when the map's values are accurate to 5e-3.

Either way, the practical conclusion stands: an exactly symplectic parametrisation is needed for Greene-level
fidelity beyond period ~8, and kicks alone are not enough.

## 2026-12-14 (night): In-context inference of K: one transition identifies K; the map keeps sharpening for ~100 steps

Measured with `scripts/analyze_kinference.py`, giving `runs/kinference.json` and `figs/kinference.png`.
- **Contexts.** Each context is the first L states of an orbit, L = 1…127, for K ∈ {0.5, 0.7, 0.97, 1.2, 1.4},
  with 6 rotational, 6 island and 6 chaotic orbits per K.
- **What is measured.** The free point defines F_c. On a 48×48 grid of the whole torus, measure:
  - K_eff, a least-squares fit of Δp to sin q;
  - the shape error rms|F_c − T_{K_eff}|, the part of the map error that a K shift cannot absorb.

**Kick-trained hidden-K models** (`cont_symp_kick_hiddenK`; seed 1 is the same within noise):

| L | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 127 |
|---|---|---|---|---|---|---|---|---|
| median \|K_eff − K\| | 0.36 | 0.019 | 0.006 | 0.004 | 0.0017 | 0.0016 | 0.0012 | 0.0013 |
| shape error | 0.21 | 0.029 | 0.010 | 0.006 | 0.0042 | 0.0032 | 0.0027 | 0.0023 |

**How the inference works:**
- **With L = 1 there is no transition in the context.** The model outputs the prior: K_eff ≈ the centre of the
  training range, with error 0.36.
- **With L = 2, one transition, the median error drops 20×.** This matches the information-theoretic fact that a
  single step identifies K = Δp / sin q. The rms (0.17) is dominated by contexts whose first point has
  sin q ≈ 0, where one step is uninformative.
- **By L ≈ 16 the inference error saturates** at ~1.5e-3. This is the K_eff scatter that limits the hidden-K
  K_c^θ.
- **The shape error keeps falling** after K is pinned, roughly as L^(−0.35) from L = 8 to 127. The model keeps
  refining its map with more context, beyond the one parameter it needs to know.
- **The circ head with kicks** behaves the same way, with a ~3× higher floor: 2–3e-3 in K, 8e-3 in shape.

**Models without kicks: the global K_eff is not meaningful.**
- `cont_symp_hiddenK`: median |K_eff − K| ≈ 0.07 at every L ≥ 8, shape error ≈ 0.07.
- `cont_circ_hiddenK_s1`: 0.1–0.3.
- `rc_hiddenK` (frozen map): ~1.

These models are accurate only on their local chart, so a whole-torus fit reports their global distortion rather
than inference error. This is the same pathology seen before from another angle. With kicks the global fit
becomes meaningful, and the inference error becomes the small number above.

## 2026-12-14 (night): Control: with K given, kicks are not needed (cont_symp_Kgiven)

`cont_symp_Kgiven` is the same as `cont_symp_kick_Kgiven` with kick_prob = 0, so it trains on clean orbits only.

**Accuracy.**
- **Late MSE:** 1.1e-8 / 6.8e-9 / 9.7e-9, the same as with kicks.
- **Off-orbit error:** 1–3e-4 out to r ≈ 2. That is slightly worse at large r than the kicked model's 1e-4, but
  there is no local-chart pathology.
- **K_eff − K = −3e-5 ± 3e-4.**

**Greene thresholds** (columns are K_n, learned − true):

| m/n | true K_n | learned K_n^θ | difference |
|---|---|---|---|
| 3/5 | 0.977898 | 0.977939 ± 1e-4 | +4e-5 |
| 5/8 | 0.969029 | 0.969048 ± 1e-4 | +2e-5 |
| 8/13 | 0.972634 | 0.972650 ± 1e-4 | +2e-5 |
| 13/21 | 0.971224 | 0.971319 ± 1e-4 | +1e-4 |
| 21/34 | 0.971777 | 0.971816 ± 1e-4 | +4e-5 |
| 34/55 | 0.971572 | 0.97122 ± 4e-4 | −4e-4 |

- **K_c^θ = 0.9716 ± 0.0002.**

**This settles the causal chain.** The overnight evidence across five models:

| model | kicks | head | K_c^θ |
|---|---|---|---|
| K given | no | symp | 0.9716 ± 2e-4 |
| K given | yes | symp | 0.97153 ± 1e-4 |
| hidden K | yes, 10% (2 seeds) | symp | 0.9718 ± 2e-3 |
| hidden K | yes, 2% | symp | 0.9645 |
| hidden K | no | symp | ≈ 0.77 |

- **The failure mode is specific to in-context inference of K.**
- **The transformer's function class is not the obstacle,** and neither is on-orbit training as such. A K-given
  model trained only on clean orbits generalises off-orbit to 1e-4 and gets the critical point right to 2e-4.
- **What goes wrong with hidden K:** on clean data, a model that must read K from the history learns a map that
  is correct only on states consistent with that history, so its "free-point" chart is local. A small fraction of
  kicked (history-inconsistent) states forces it to factor the computation into "infer K, then apply T_K to the
  current state". After that factorisation, the remaining error is K-inference scatter (1.6e-3), which sets the
  ±2e-3 on K_c^θ.
- **Kicks help slightly even with K given:** they flatten the off-orbit error at large r (1e-4 vs 3e-4) and
  tighten the K_eff scatter by 3×.

## 2026-12-14 (night): K given, area-preserving head, kicks: K_c^θ = 0.97153, against true 0.971635

`cont_symp_kick_Kgiven`: symp head, K given as input, kick_prob 0.1, kick size 0.3, the same 0.8M-parameter
model and 10k steps. Analysed with `scripts/analyze_greene.py`; `GREENE_NMAX=55` adds 34/55, on a fine grid with
step 0.0025 (`figs/greene_cont_symp_kick_Kgiven.png`).

**Accuracy of the learned map.**
- **Late-position MSE:** 1.1e-8 / 6e-9 / 5e-9 (rot / isl / chaos). That is ~300× below the hidden-K symp+kick
  model and ~20× below the K-given reservoir computer.
- **Off-orbit error is ~1e-4 everywhere,** flat out to r ≈ 2. K_eff − K = −2e-5 ± 1e-4.
- **The residues track the true ones over 10 decades** (left panel). The 34/55 residue follows the true curve
  down to ~1e-10 at K = 0.5, where the map-error floor takes over.

**Greene thresholds** (log-linear crossing, 5 contexts × 31 K values):

| m/n | true K_n | learned K_n^θ | difference |
|---|---|---|---|
| 3/5 | 0.977898 | 0.977854 | −4e-5 |
| 5/8 | 0.969029 | 0.968960 | −7e-5 |
| 8/13 | 0.972634 | 0.972558 | −8e-5 |
| 13/21 | 0.971224 | 0.971144 | −8e-5 |
| 21/34 | 0.971777 | 0.971683 | −9e-5 |
| 34/55 | 0.971572 | 0.971473 | −1.0e-4 |

The bootstrap errors are ~2e-5, so the −8e-5 offset is real. It is the same for every n, and it amounts to an
effective K shift of 1e-4, about the size of the map error.

**Approach to criticality.** Successive differences K_{n+1} − K_n:

| | ratios of successive differences |
|---|---|
| learned | 2.47, 2.54, 2.62, 2.57 |
| true | 2.46, 2.55, 2.55, 2.70 |

The learned map reproduces the alternating geometric convergence of the approximant thresholds, not just the
first crossing. Extrapolating with ratio r ≈ 2.6, K_c ≈ K_55 + (K_34 − K_55)/(1 + r), gives:

| | K_c from extrapolation | reference |
|---|---|---|
| learned | 0.97153 | — |
| true | 0.97163 | 0.971635 (Greene / MacKay) |

So **K_c^θ = 0.97153 ± 0.0001**, a relative error of 1e-4.

**What this says about the hierarchy:**

| model | K_c^θ |
|---|---|
| free head, on-orbit data, hidden K | ≈ 0.77 |
| + area preservation | ≈ 0.77 |
| + kicks, hidden K | 0.9718 ± 0.002 (limited by K inference: K_eff scatter 1.6e-3) |
| + K given | 0.97153 ± 0.0001 (limited by the 1e-4 map error; the no-kick control is in the entry above) |

- **The shift is linear in the map error.** The threshold shift (1e-4) is comparable to the off-orbit force error
  (1e-4), so the √ε resonance-width amplification is not hurting here. The error is evidently smooth and
  low-harmonic, so it renormalises K instead of opening resonances.
- **Bottom line.** A small transformer trained with interventional (kicked) data and an area-preserving head
  learns the standard map well enough that its own last KAM torus breaks at the right K to four significant
  digits, including the alternation and geometric convergence of the golden approximants.

## 2026-12-14 (night): Kicks also cure the unconstrained (circ) head: no contraction, no local chart

`cont_circ_kick_hiddenK`: circ head (free 4-component output, not area-preserving by construction), hidden K,
kick_prob 0.1, kick size 0.3. Measured with `scripts/analyze_contraction.py` and `scripts/analyze_local_chart.py`
(`figs/contraction_tracking.png`, `figs/local_chart.png`).

| final checkpoint, t ≥ 32 | ⟨log\|det J\|⟩ rot / isl / chaos | Jacobian error (median) | history ratio |
|---|---|---|---|
| circ hidden K, no kicks (s1) | −0.083 / −0.081 / −0.037 | 4–5% (regular), 1.8% (chaos) | 0.1–0.2 |
| **circ hidden K, kicks** | **−0.0035 / −0.0037 / −0.0031** | **~1%** | **0.1–0.2** |
| circ K given, no kicks | −0.005 / −0.009 / −0.003 | ~0.5% | 0.004 |

- **The spurious contraction never develops.** It is already at the ~1e-2 level at step 1000; without kicks it is
  −0.30 there.
- **Local chart off the orbit.** The kick model's error stays at 2–6e-3 out to r ≈ 2, against 0.05–0.19 without
  kicks.
- **The history ratio stays high (~0.15):** the kicked model still reads K from the history, as it must.
- **Correction to the "inference entanglement" picture.** Using the history is not what causes the local-chart
  pathology. The cause is that on-orbit training never tells the network what to do with a free point that is
  inconsistent with the history. A K-given model avoids the question because it needs no history at all. A
  hidden-K model trained on kicked data learns to apply the inferred K to whatever state it is handed.
- **λ1 bias is −0.01 to −0.015.** This is comparable to the other models.
- **Pending:** Greene on this model, still running in queue D. Without exact area preservation it will probably
  share the K-given circ model's problem with high-period orbits.

## 2026-12-14 (night): The kick result replicates, scales with dose, and a K-given circ model is not enough

**1. Seed replicate** (`cont_symp_kick_hiddenK_s1`: same recipe, kick_prob 0.1, σ = 0.3, seed 1; fine-grid Greene, 130 contexts × K):

| m/n | true K_n | seed 0 K_n^θ | seed 1 K_n^θ |
|---|---|---|---|
| 3/5 | 0.9779 | 0.9770 ± 0.0014 | 0.9763 ± 0.0018 |
| 5/8 | 0.9690 | 0.9695 ± 0.0021 | 0.9677 ± 0.0044 |
| 8/13 | 0.9726 | 0.9729 ± 0.0018 | 0.9737 ± 0.0063 |
| 13/21 | 0.9712 | 0.9714 ± 0.0020 | 0.9714 ± 0.0045 |
| 21/34 | 0.9718 | 0.9718 ± 0.0020 | 0.9726 ± 0.0058 |

- **K inference:** K_eff − K = 0.0001 ± 0.0016 (seed 0: −0.0002 ± 0.0015).
- **Local-chart error is flat in r:** 1.0–2.9e-3 out to r ≈ 2.
- **Residue ratios:** median log(R^θ/R(K_eff)) = 0.04, 0.08, 0.13, 0.22, 0.35 for n = 5…34. The growth with n is
  what a fixed small map error does near K_c, where ∂log R/∂K grows roughly like the period, so these are not
  independent discrepancies.
- **Verdict:** the K_c^θ ≈ K_c result is not a lucky seed.

**2. Kick-probability ablation (dose response).** Hidden K, symp head, kick size 0.3:

| kick_prob | K_c^θ (from the 13/21 and 21/34 crossings) | off-chart error at r ≈ 1–2 | K_eff − K |
|---|---|---|---|
| 0 (`cont_symp_hiddenK`) | ≈ 0.77 ± 0.03 | 0.04–0.10 | +0.04 ± 0.065 |
| 0.02 (`cont_symp_kick002_hiddenK`) | 0.9645 ± 0.006 | 4–6e-3 | +0.001 ± 0.003 |
| 0.1 (seeds 0, 1) | 0.9718 ± 0.002 | 2–3e-3 | 0.000 ± 0.0016 |

- **2% kicks get most of the way.** With p = 0.02, all five approximant thresholds sit 0.006–0.010 below the true
  ones: 0.9682, 0.9628, 0.9654, 0.9643, 0.9647. The K_n alternation is mostly washed out, and residues run
  higher (median log ratio 0.09 → 0.85).
- **The bias is in the map's shape, not in K inference.** K_eff is essentially unbiased, so a small
  off-orbit error that K_eff does not capture shifts the torus-breakup point. This fits the √ε fragility
  estimate: a 3–5e-3 force error of the wrong harmonic content is enough to move K_c by ~1%.

**3. K-given circ transformer, frozen-map Greene** (`cont_circ_Kgiven`). This is a Markov model given K, so the
frozen map is also its closed-loop map. Its Jacobian is ~0.5% off and ⟨log det⟩ ≈ −0.005: slightly dissipative.
- **K_eff − K = +0.0035 ± 0.0008.** A small, systematic overshoot of the kick amplitude, even though K is given.
- **Approximant thresholds:**
  - **3/5:** 0.9777 ± 0.0009 vs true 0.9779, good.
  - **5/8:** 0.982 ± 0.004 vs 0.9690, wrong. The alternation is lost.
  - **8/13 and up:** Newton finds the orbits less and less often (28/130, 12/130, 5/130 converged), so there is
    no reliable crossing.
- **Interpretation.** In a slightly dissipative twist map, high-period Birkhoff orbits turn into attracting or
  repelling pairs and can disappear in saddle-node bifurcations, so the conservative Greene picture stops
  applying above period ~8. Under the symmetric residue, the 3/5 crossing is still accurate.
- **Lesson:** a 0.5% Jacobian error with det ≠ 1 is enough to destroy the high-order residue structure. Area
  preservation (the symp head) is what makes the long-period probes meaningful, and the kicks are what make the
  map globally correct.

## 2026-12-14 (night): Reservoir-computer baseline. It learns the map in its state, not in its input-output function

Parameter-aware echo-state network (Kong/Lai; Zhang et al., PRE 2021): `kamgpt/rc.py`, `scripts/train_rc.py`.
- **Setup.** Inputs (cos q, sin q, cos p, sin p) plus a K bias channel, tanh reservoir, ridge readout to the next
  state's circle components. Same orbit distribution and metric as the transformers. Grid search over spectral
  radius, input scale, leak and K scale: best ρ = 0.3, σ_in = 1, leak 1, σ_K = 0.5, ridge 1e-12.
- **Late-position MSE.** `rc_Kgiven` (N = 2000): 1.7e-7 / 1.6e-7 / 2.5e-7 (rot / isl / chaos), 4× better than the
  K-given transformer. `rc_hiddenK` (no K channel, N = 2000): 6.4e-6 / 7.2e-6 / 1.8e-5.

**1. The frozen-memory map is not the standard map.** Hold the reservoir state after the context fixed and
vary the current input z (`RCMap`, the analogue of the transformer's free point):
- **The kick is too weak.** K_eff = 0.25–0.72 for true K = 0.97–1.4.
- **Strong contraction:** ⟨log|det J|⟩ = −0.35 to −0.67.
- **No local accuracy away from z_L:** the error grows like ~0.3·r (0.8 at r ≈ 2).
- **Under iteration it collapses** onto a 1D attractor (`figs/learned_portraits_rc_Kgiven.png`).
- **No golden orbits:** Newton finds none, for K given or hidden.

The readout leans mostly on reservoir memory; the instantaneous input carries only part of the dynamics.

**2. The closed-loop dynamics are the standard map** (`kamgpt/rc_closed.py`, `scripts/analyze_greene_rc_closed.py`,
`figs/greene_closed_rc_Kgiven.png`).
- **Method.** The autonomous RC is a map on (r, z) ∈ R^2000 × T². Newton–Krylov (forward-mode JVPs + GMRES),
  seeded by driving the reservoir with the context and then the true cycle, converges to |G| < 1e-10. Floquet
  spectra by ARPACK.
- **The two physical multipliers are area-preserving to ~1%:** det = 0.98–1.01. The reservoir multipliers are
  1e-2 to 1e-7 of the physical ones.
- **Greene thresholds** (K is fed in, so no K-inference scatter):

  | m/n | true K_n | closed-loop RC K_n^θ |
  |---|---|---|
  | 3/5 | 0.9779 | 0.9808 |
  | 5/8 | 0.9690 | 0.9769 |
  | 8/13 | 0.9726 | 0.9797 |
  | 13/21 | 0.9712 | 0.9798 |
  | 21/34 | 0.9718 | 0.9801 |

  Bootstrap errors are ≤ 1e-4.
- **So K_c^θ(RC) ≈ 0.980 vs 0.9716.** The golden torus survives ~1% too long, and the learned residues sit below
  the true ones by a factor that grows with n: median log ratio −0.02, −0.07, −0.09, −0.18, −0.33. The bias is
  toward regularity, the opposite sign to the plain transformer (0.77). The alternation of K_n is not resolved.

**3. Closed-loop statistics do not discriminate models** (`scripts/analyze_closed_loop.py`, `figs/closed_loop.png`).
- **Setup.** 24 contexts per K, 600 generated steps. Valid steps = median steps until the error exceeds 0.1.
  λ_twin = divergence rate of twin generations. Spread ratio = generated / true p-range on regular orbits.

  | run | K | valid steps | λ_twin chaos | λ_twin regular | p-spread ratio (regular) |
  |---|---|---|---|---|---|
| rc_Kgiven | 0.7 | 81 | 0.054 | 0.0093 | 1.004 |
| rc_Kgiven | 0.97 | 60 | 0.092 | 0.0097 | 1.000 |
| rc_Kgiven | 1.4 | 18 | 0.282 | 0.0083 | 1.002 |
| cont_circ_Kgiven | 0.7 | 43 | 0.092 | 0.0084 | 1.012 |
| cont_circ_Kgiven | 0.97 | 42 | 0.047 | 0.0079 | 1.001 |
| cont_circ_Kgiven | 1.4 | 16 | 0.252 | 0.0063 | 0.999 |
| cont_symp_hiddenK | 0.7 | 30 | 0.067 | 0.0060 | 1.007 |
| cont_symp_hiddenK | 0.97 | 31 | 0.044 | 0.0061 | 1.001 |
| cont_symp_hiddenK | 1.4 | 14 | 0.338 | 0.0075 | 1.000 |
| cont_symp_kick_hiddenK | 0.7 | 24 | 0.082 | 0.0108 | 1.051 |
| cont_symp_kick_hiddenK | 0.97 | 35 | 0.058 | 0.0083 | 0.999 |
| cont_symp_kick_hiddenK | 1.4 | 14 | 0.287 | 0.0080 | 1.001 |

- **Every model reproduces the true chaotic λ1** (0.08–0.10 at 0.97, 0.26 at 1.4) to within the twin-estimate
  noise, and keeps regular orbits in their band. This includes `cont_symp_hiddenK`, whose frozen map has
  K_c^θ ≈ 0.77. In closed loop a model only queries near its own trajectory, where even a local chart is accurate.
- **Climate, valid time and Lyapunov exponents** (the standard metrics in the RC literature) are therefore blind
  to whether a global map was learned. Greene residues are not.

**Methodological note (closed-loop transformers, not pursued).** The autoregressive transformer is a delay map on
(T²)^W. For hidden-K models its Floquet spectrum has a third multiplier ≈ 0.999: a neutral direction, the
inferred K, which is conserved along a cycle. Closed-loop periodic orbits therefore come in one-parameter
families, and residues must be compared at the cycle's own inferred K. Too slow on the shared CPU tonight
(~1.3 s per step Jacobian under load).

## 2026-12-14 (night): Interventional training recovers K_c. Learned K_c^θ = 0.9718 ± 0.002 vs 0.97164

Run `cont_symp_kick_hiddenK`: the symp head with K hidden, trained with state kicks. With probability 0.1 per
step the next input is T(x_t) + δ (Gaussian, σ = 0.3, or a uniform resample of the state). The target is always
T(x_t) − x_t. Evaluation is on clean orbits. Late MSE 3.6e-6 / 9.8e-6 / 3.1e-6 (rot / isl / chaos).
Analyses: `analyze_greene.py` (23 K values in 0.50–1.10 plus 15 in 0.940–1.010, 5 chaotic contexts each),
`analyze_learned_map.py`, `analyze_local_chart.py`. Figures: `figs/greene_cont_symp_kick_hiddenK.png`,
`figs/learned_{portraits,map}_cont_symp_kick_hiddenK.png`, `figs/local_chart.png`.

**Golden residues.** K_n^θ is from a local log-linear fit of R_n^θ vs K_eff within ±0.02 of the crossing, with
bootstrap errors:

| m/n | true K_n | learned K_n^θ, kicks | without kicks (logistic) |
|---|---|---|---|
| 3/5 | 0.9779 | 0.9770 ± 0.0014 | 0.66 ± 0.54 |
| 5/8 | 0.9690 | 0.9695 ± 0.0021 | 0.789 ± 0.029 |
| 8/13 | 0.9726 | 0.9729 ± 0.0018 | 0.768 ± 0.035 |
| 13/21 | 0.9712 | 0.9714 ± 0.0020 | 0.765 ± 0.035 |
| 21/34 | 0.9718 | 0.9718 ± 0.0020 | 0.801 ± 0.035 |

- **The learned thresholds reproduce the true ones to ~1e-3.** That includes the even/odd alternation of K_n
  about K_c, which comes from the continued-fraction approximants. The logistic estimator gives 0.967–0.975
  (biased ~0.003 low by context scatter).
- **Learned and true residues agree** near K_c: median log(R^θ/R(K_eff)) = −0.006 … −0.028 for n = 5 … 34. The
  IQR grows with n (0.09 → 0.96), as expected from the exponential sensitivity of R_n.
- **In-context K is unbiased:** K_eff − K = 0.000 ± 0.002, against +0.04 ± 0.065 without kicks.

**Global map.**
- **Off-orbit error is flat:** |F_c − T_K| = 1.3–1.5e-3 at the true next state and ≤ 2.6e-3 at distance 2,
  against 0.06–0.10 without kicks. The local chart is gone.
- **Phase portraits match the true map** at K = 0.7, 0.97 and 1.4, including the rotational KAM curves at
  K = 0.7 (absent without kicks) and the secondary island chains at K = 1.4.
- **Lyapunov:** chaotic λ1 is on the diagonal. λ1+λ2 = O(1e-17).

**Reading.** The hidden-K transformer can learn the standard map as a global, symplectic, parameterised map. It
infers K from 64 points to ±0.002 and places the breakup of the golden torus at K_c^θ = 0.9718 ± 0.002. Two
ingredients are needed:
1. **Exact area preservation (architecture).** Without it, tori become attractors.
2. **Interventional data that makes the state non-redundant with the history.** Without it, the model entangles
   K inference with the trajectory and is only a local chart: K_c^θ ≈ 0.77.

Plain next-step training gives neither, though its one-step MSE is just as good (2–10e-6). Greene's residues
are a far more sensitive test of having learned the map than one-step loss, Lyapunov exponents or phase
portraits.

## 2026-12-14 (night): K-given control. Contraction and "local chart" both come from in-context K inference

Scripts `scripts/analyze_contraction.py` → `runs/contraction.json`, `figs/contraction_tracking.png`;
`scripts/analyze_local_chart.py` → `runs/local_chart.json`, `figs/local_chart.png`.
Runs: `cont_circ_Kgiven` (circle head, K fed in, otherwise identical to v2), `cont_circ_hiddenK_s1` (v2, seed 1,
checkpoints every 1000 steps), `cont_symp_hiddenK`.

**Final checkpoint, true orbits, t ≥ 32:**

| run | ⟨log\|det J_t\|⟩ rot / isl / chaos | rel. Jacobian error | history ratio | λ1 regular orbits (true 0.027) |
|---|---|---|---|---|
| circ, K hidden (s1) | −0.083 / −0.081 / −0.037 | 4.8% / 3.8% / 1.8% | 0.14 / 0.16 / 0.12 | −0.001 / 0.001 |
| circ, **K given** | **−0.005 / −0.009 / −0.003** | **0.5% / 0.7% / 0.4%** | **0.004 / 0.004 / 0.003** | 0.023 / 0.023 |
| symp, K hidden | 0 (exact) | 20% / 19% / 8% | – | – |

- **Over training:**
  - The hidden-K contraction falls from −0.30 to −0.08 on rotational orbits and is levelling off.
  - The K-given contraction falls from −0.09 to −0.005 and is still decreasing.
- **Contraction vs t:**
  - K given: |s_t| ≈ 0.01–0.02 already at t = 1. It is not a context effect.
  - K hidden: ~0.4 t^−0.4…0.6.
- **Local chart.** Error of F_c vs T_K against distance r from the actual next state:

  | run | r = 0 | r ≈ 0.2 | r ≈ 2 |
  |---|---|---|---|
  | K given | 7e-4 | ~9e-4 | 2–6e-3 |
  | K hidden (both heads) | 1–3e-3 | 0.01–0.02 | 0.05–0.19 |

  **The K-given model is a globally accurate map.**

**Reading (this corrects the previous entry).**
- **The redundancy hypothesis is falsified.** That entry blamed both the off-trajectory error and the contraction
  on z_t being redundant with the history. But z_t is equally redundant with K given, and that model is
  essentially Markov (history ratio 0.004), globally accurate and almost area-preserving.
- **Both pathologies come from hidden K.** The hidden-K model does not factor into "estimate K̂ from the context,
  then apply a global map T_K̂". Its use of the history is a trajectory-local computation: the history ratio is
  0.14, and it decays with t together with the contraction. That computation is valid near the observed orbit
  and degrades away from it. Contraction on the support and error off it are two faces of this entanglement.
  The original "K-inference coupling" explanation was right in spirit. It is not a clean 1/t law, because the
  model is not a Bayesian K-estimator followed by a fixed map.
- **Small residual with K given.** The K-given model still has a one-signed but small contraction (−0.005),
  shrinking with training. This looks like ordinary approximation bias.
- **Implications:**
  - The kick experiment is now a test of whether interventions force the hidden-K model to factor (K̂ + global
    map), not of history redundancy.
  - Greene on the K-given model (queued) tests the √ε argument with a ~1e-3 global error.

## 2026-12-14: The learned map is a local chart around the actual next state

`scripts/analyze_local_chart.py`. Fix a context of L = 64 true points, place the free point at distance r from
the actual next state z_L = T_K(z_{L−1}) and measure |F_c(z) − T_K(z)| (6 seeds × 3 orbit classes):

| r | 0 | 0.01 | 0.05 | 0.2 | 0.5 | 1–3 |
|---|---|---|---|---|---|---|
| symp, K = 0.97 | 0.0013 | 0.0014 | 0.003–0.007 | 0.023 | 0.062 | 0.056 |
| circ v2, K = 0.97 | 0.0021 | 0.0023 | 0.0023–0.0036 | 0.008 | 0.032 | 0.087 |

The same holds at K = 0.7 and 1.4. Both heads are accurate to ~1e-3 at z_L, and the error grows roughly
linearly in r beyond r ≈ 0.03. Even at the context's own points the error is ~0.05. The cause is in the data:
for a deterministic map z_t = T(z_{t−1}) is a function of the history, so next-step training never shows the
model an input off the orbit. The "free point" maps of the previous entries are therefore extrapolations, and
the Greene orbits (distance ~1 from z_L) probe the model where it was never trained. That explains
K_c^θ ≈ 0.77 together with a one-step MSE of 1e-5. [Later: this holds for the hidden-K models only.]

**[Falsified by the K-given control, see the entry above: the K-given model is Markov and globally accurate.]**
**A sharper hypothesis for the contraction of the unconstrained heads.** z_t is redundant with the history,
so the loss cannot distinguish "read z_t" from "predict T²(z_{t−1})". Any mixture F = (1−α)T(z_t) + α·T²(z_{t−1})
has the same loss on-distribution, and gives log|det ∂F/∂z_t| ≈ 2 log(1−α) < 0. The measured history ratio
(0.15 at late t) and contraction (−0.02 to −0.1) are of this size and decay together. This differs from the
K-inference coupling: the redundancy survives when K is given.

**Interventional training (`--kick_prob`, `--kick_size`).** With probability p the next input is
T(x_t) + δ (δ ~ N(0, s²), or a uniform resample of the state), while the target stays T(x_t) − x_t.
Counterfactual inputs are then in-distribution and unpredictable from the history. Running:
`cont_symp_kick_hiddenK` (p = 0.1, s = 0.3). Prediction: the global map becomes accurate and K_c^θ → K_c.
To follow: circle head with kicks (prediction: contraction vanishes).

## 2026-12-14: Area-preserving control ('symp' head) and Greene's criterion: K_c^θ ≈ 0.77 vs K_c = 0.9716

Run `cont_symp_hiddenK`: same backbone as model C v2, but the head outputs Fourier coefficients of two pairs
of shears p ← p + f_j(q), q ← q + p + g_j(p). The coefficients come from position t−1, so for a fixed context
the learned map F_c is an exact composition of shears and has det J ≡ 1. K stays hidden.
Scripts: `scripts/analyze_learned_map.py`, `scripts/analyze_greene.py` → `runs/cont_symp_hiddenK/{learned_map,greene}.json`,
`figs/learned_{portraits,map}_cont_symp_hiddenK.png`, `figs/greene_cont_symp_hiddenK.png`.

**Fit and global map.**
- **Late-position MSE beats the circle head:** 2.4e-6 / 2.7e-6 / 1.0e-5 (rot / isl / chaos), against
  4e-6 / 8e-6 / 3e-5 for v2. A seed-1 rerun of v2 gives 4.1e-6 / 7.9e-6 / 3.3e-5, so the v2 numbers are
  seed-stable.
- **The constraint is satisfied exactly:** log|det J| = 0 to 1e-16 everywhere, λ1+λ2 = O(1e-18), det M = 1 ± 1e-13
  for Floquet matrices of period up to 34. Tori are closed invariant curves again, with no attractors.
- **K inference is better.** The rms of the non-(K sin q) part of the learned kick over the torus is 0.02–0.10,
  against 0.05–0.75 for v2. K_eff is also closer to K:
  - K = 0.5 → 0.63–0.67 (v2: 0.87–0.93);
  - K = 0.97 → 1.01–1.04 (v2: 1.06–1.26).
- **Lyapunov exponents, chaotic ICs:**
  - K = 1.4: λ1 = 0.274 vs FTLE 0.269 (v2: 0.13).
  - K = 0.97: λ1 = 0.178 vs 0.088.
- **Lyapunov exponents, regular ICs: the learned map is too chaotic.** Most true-regular ICs have λ1 = 0.01–0.2
  under F_c:
  - At K = 0.7 the rotational KAM tori of the true map are largely replaced by a chaotic sea; only the main
    islands survive (portraits).
  - At K = 1.4 the true-island ICs mostly stay regular (median λ1 = 0.011).

**Greene residues.**
- **Setup.** 23 K values in 0.50–1.10, 5 chaotic contexts each. Newton on F_c^n(z) = z + (2πm, 0) for golden
  approximants 3/5 … 21/34, seeded along the true orbit at K_eff. The rotation number is checked mod n. The
  elliptic (R > 0) member of each pair is kept.
- **Learned residues sit well above the true ones at the same K_eff, and the gap grows with period:**

  | orbit | median log(R^θ / R(K_eff)) | factor |
  |---|---|---|
  | 3/5 | 0.90 | 2.5× |
  | 5/8 | 1.25 | 3.5× |
  | 8/13 | 2.2 | 9× |
  | 13/21 | 3.2 | 25× |
  | 21/34 | 3.7 | 40× |

  log R_n^θ − log R_n grows roughly linearly in n, as it does above criticality. So at K_eff ≈ K_c the learned
  map sits on the supercritical side.
- **Critical K.** K_n^θ is the 50% point of a logistic fit of the indicator [R_n^θ < 1/4] vs K_eff over
  contexts:

  | orbit | K_n^θ | true K_n |
  |---|---|---|
  | 5/8 | 0.789 ± 0.029 | 0.9690 |
  | 8/13 | 0.768 ± 0.035 | 0.9726 |
  | 13/21 | 0.765 ± 0.035 | 0.9712 |
  | 21/34 | 0.801 ± 0.035 | 0.9718 |

  The logistic width is about 0.08 in K, i.e. context-to-context scatter. The 3/5 fit is ill-conditioned
  (0.66 ± 0.54). 21/34 is found for only 63 of 115 contexts.
- **Hence K_c^θ ≈ 0.77 ± 0.03, against K_c = 0.9716.** The learned map breaks the golden torus at a
  ~20% weaker nonlinearity than the true map.

**Reading.** Making the map exactly symplectic removes the attractors and fixes the chaotic Lyapunov exponent at
large K. But it exposes the next failure mode: torus destruction. The learned map is T_{K_eff} + δ with a small
symplectic error δ (rms kick error a few 1e-2 off the context's support). Resonance widths scale as √amplitude
(a kick harmonic ε sin kq opens a resonance of half-width ~2√(ε/k) in p), so a percent-level force error yields
O(0.1–0.3) secondary resonances. Those overlap with the golden torus's neighbours well before K_c. Greene's
criterion detects this cleanly and quantitatively, since R_n^θ/R_n grows with n.

**Open.**
- Is δ largest off the context's support? (Below K_c a chaotic context is confined to a layer and never visits
  the golden torus.)
- Does K_c^θ move towards K_c with longer contexts, more data or a multi-step loss?

## 2026-12-14: Mechanism tests on model C v2: parroting rejected; accurate dynamics, systematic area contraction

`scripts/analyze_mechanism.py` → `runs/cont_circ_hiddenK/mechanism.json`, figures `figs/mech_*`.

**Test 1: copy-from-context baseline (kernel regression of the context's own increments, τ by leave-one-out).**
- **The parroting hypothesis is rejected.** The transformer's map is about 10× closer to the true map than to the
  parrot at every distance from the context's support. Median one-step discrepancy, near → far:
  - transformer vs true: 0.004 → 0.33 (K = 1.4);
  - transformer vs parrot: 0.17 → 2.6;
  - parrot vs true: same as transformer vs parrot.

  The model learned a *global* map (K inferred from context, then applied everywhere) whose error grows
  smoothly away from the support.
- **The parrot is not contracting** (closed-loop λ1+λ2 = −0.005, +0.17, +0.03 at K = 0.7, 0.97, 1.4); the
  transformer is (−0.10, −0.20, −0.04). Their log|det J| fields are uncorrelated (|r| < 0.1). The
  transformer's dissipation does not come from copying.
- **Attention does not target phase-space neighbours.** The mass on the 5 nearest context points (or their
  successors) is 0.05–0.16 per head, against a chance level of 0.078. No induction-style nearest-neighbour heads.

**Test 2: Jacobians along true orbits** (history = true orbit, J_t = ∂F_t/∂z_t, t = 32..126):
- **The local dynamics are right.** Relative Jacobian error is 1.5–2% on chaotic orbits and 5–15% on regular
  ones. On-support λ1 tracks the true finite-segment λ1: 0.082/0.082, 0.103/0.126, 0.194/0.205, 0.196/0.204 at
  K = 0.7, 0.97, 1.2, 1.4.
- **There is systematic contraction even on the support:** ⟨log|det J_t|⟩ = −0.02 to −0.05 per step on chaotic
  orbits and −0.05 to −0.11 on regular ones. It is always negative, never mixed in sign. On regular orbits this
  cancels the finite-time shear growth: λ1 ≈ 0 vs true 0.02–0.04.
- **The model is not Markov.** Σ_{s<t}‖∂F_t/∂z_s‖ / ‖∂F_t/∂z_t‖ falls from 1.07 (t = 1) to 0.15 (t = 127)
  but stays well above 0 (the true map is Markov).

**Reading.** The model learns the dynamics (global map, correct local Jacobians and Lyapunov exponents on
chaotic orbits) but not the conservation law. Its area defect is small per step but has one sign, so it is
dissipative. Under iteration that turns KAM tori into attracting circles and the chaotic sea into a strange
attractor, which is the closed-loop picture. Open: where does the one-signed contraction come from?
Candidates are MSE regression toward the mean under residual uncertainty, spectral bias, and the history channel.
**Controls to run:** a symplectic-by-construction head (generating function / HénonNet) as a positive control;
log|det J| vs context length and over training.

![parrot](../figs/mech_parrot_cont_circ_hiddenK.png)
![on-support](../figs/mech_onsupport_cont_circ_hiddenK.png)
![attention](../figs/mech_attention_cont_circ_hiddenK.png)

## 2026-12-14: Model C v2 ('circ' head): learned-map analysis

Run `cont_circ_hiddenK`: same as v1 but with a circle-valued head. Wrapped MSE over the last 32 positions:
4e-6 (rotational), 8e-6 (island), 3e-5 (chaotic), i.e. 100–200× below v1 (rms ≈ 0.002–0.006 rad/step
once K is inferred).

- **The artifact is gone.** log|det J| is now smooth: no spike curves.
- **Still not area preserving, and still contracting.** ⟨|log|det J||⟩ is 0.08–0.15 for chaotic contexts at
  K ≥ 0.9, and 0.47–0.68 for regular contexts at K ≤ 0.7. ⟨log|det J|⟩ < 0 everywhere. The defect sits in
  smooth blobs away from the context's support. Closed loop: λ1+λ2 = −0.03 to −0.13.
- **Attractors instead of tori.** Iterated, the map pulls everything onto a set near the context orbit. At
  K = 0.97 (chaotic context) the attractor includes **small attracting closed curves around islands**. These
  are invariant circles turned into limit cycles by weak dissipation, the textbook fate of KAM tori under a
  dissipative perturbation.
- **Lyapunov exponents are underestimated:** chaotic ICs give λ1 ≈ 0.13 vs true 0.26 at K = 1.4, and ≈ 0.01 vs
  0.09 at K = 0.97. The learned dynamics is less chaotic than the truth: contraction damps the stretching.
- **In-context K is better with chaotic contexts** (K_eff = 1.41, 1.25, 1.13 at K = 1.4, 1.2, 1.05; the
  deviation from the K sin q form falls from 0.23 to 0.05 as K grows). It is still biased high at low K
  (0.87 at 0.5), and island contexts are worse.
- **Greene residues.** Low-period golden orbits (3/5, 5/8, 8/13) are now found near K_c and above,
  e.g. 3/5 at K = 0.96: R = 0.209 vs true 0.228. Periods ≥ 13 are not found. K_c^θ is still not
  measurable at this precision.

**Reading (superseded by the mechanism tests above: parroting was rejected).** The model is extremely accurate on the context's support and wrong (contracting) off it. That is
what a map of the form F(z) ≈ Σ_i α_i(z) z_{i+1}, with α = attention to similar context points, would do:
kernel regression on the context, i.e. context parroting. It is contractive toward the support by
construction. **Next test:** compare against a pure kernel-regression parrot baseline, and measure Jacobians
*along* the context orbit (on-support Lyapunov) rather than in closed loop.

![portraits v2](../figs/learned_portraits_cont_circ_hiddenK.png)
![learned map v2](../figs/learned_map_cont_circ_hiddenK.png)

## 2026-12-14: Model C v1 (continuous, hidden K, 'reg' head): learned-map analysis

Run `cont_hiddenK`: 0.96M params, 10k steps, final wrapped MSE 0.0025/step (rms ≈ 0.05 rad).
Context = first 64 points of a true orbit at K; free point at position 64 (`scripts/analyze_learned_map.py`).

- **Not area preserving, and contracting overall.** ⟨log|det J|⟩ over the torus is −0.01 to −0.12, and
  ⟨|log|det J||⟩ is 0.22–0.50. Closed-loop λ1+λ2 is −0.02 to −0.08. Iterated, the learned map collapses
  all initial conditions onto an attractor close to the context orbit's own invariant set. At K = 0.7, with a
  separatrix-layer context, everything is pulled onto the separatrix layer. KAM tori do not survive. This is
  the "context parroting" / in-context invariant-set mechanism (Zhang & Gilpin; Bao, Lai & Gilpin)
  appearing as a dissipative learned map.
- **Lyapunov.** On chaotic ICs at K = 1.4 the learned λ1 ≈ 0.29 vs true 0.26 (close). Regular ICs get
  spurious λ1 ≈ 0.03–0.3: they are carried onto the chaotic attractor.
- **In-context K.** K_eff = ⟨Δp sin q⟩/⟨sin² q⟩ over the whole torus is biased upward at low K (0.90–1.10 at
  true K = 0.5–0.7). Above K_c it is roughly right with chaotic contexts (1.44 at 1.4) and worse with island
  contexts. The rms deviation from the K sin q form is 0.07–0.31: the learned map is accurate only near the
  context's support.
- **Greene residues.** Newton mostly fails to find golden-approximant orbits near the true ones; the few it
  finds have wrong residues. K_c^θ is undefined for this model: no KAM skeleton.
- **Artifact (my parametrization).** The 'reg' head regresses a real-valued increment dq. As a function on
  the torus, dq = p' (mod 2π) winds once, so any continuous real output must jump somewhere. The log|det J| field
  shows exactly that: a spike curve along p' ≈ ±π. Part of the dissipation may come from this. **Fix:** a
  'circ' head (4 outputs read as two points on S¹, angles by atan2) gives a smooth map on the torus. Run
  `cont_circ_hiddenK` is training with it.

![portraits](../figs/learned_portraits_cont_hiddenK.png)
![learned map](../figs/learned_map_cont_hiddenK.png)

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
