# Research plan and design decisions

## Question
When a transformer learns to predict a system with mixed phase space, does it learn the geometry
(tori, islands, cantori, chaotic sea), or local heuristics? Where does it fail?

## Systems
- **Chirikov standard map** (main): p' = p + K sin q, q' = q + p' (mod 2π). K_c = 0.971635406.
- Hénon–Heiles via its Poincaré map (continuous-time check).
- FPUT (optional): the only case where symplecticity is matrix-valued rather than det J = 1.

## Design decisions (and why)

1. **Coarse-grained or noisy observations by default.** The map is Markov: with exact states the context
   is useless and the model only fits a 2D function. Coarse observations make the optimal predictor a
   Bayesian filter on cylinder sets, so locating the torus from history is the computation required.
2. **Two model variants.**
   - *T (tokenized)*: inputs = cell centres (Fourier features), output = categorical over nb² cells.
     Loss floor = entropy rate of the partition process: → h_KS = λ+ (Pesin) on the chaotic
     component, → 0 on tori (block entropy ~ log n). Exact floor computed by a particle-filter oracle
     (`kamgpt/oracle.py`). Used for: entropy-rate result, belief-state probes, in-context K.
   - *C (continuous)*: exact inputs, regression of the wrapped increment, K hidden. A fixed context
     defines a 2D map F_θ(· | ctx); its Jacobian, log|det J|, Lyapunov spectrum, periodic orbits and
     Greene residues are well defined (`kamgpt/learned_map.py`).
3. **Symplecticity in 2D is one scalar.** J^T Ω J = Ω ⇔ det J = 1. The defect is s(z) = log|det J|
   and ⟨s⟩ along an orbit = λ1 + λ2. A dissipative defect turns KAM tori into attracting circles, so
   long rollouts can look regular for the wrong reason.
4. **Ground-truth labels.**
   - Weighted Birkhoff averages (Das–Yorke weights): winding number ω, plus a convergence-digits chaos indicator
     (bimodal; regular ≥ 8, chaotic < 5, ambiguous in between).
   - The action is (1/2π)∮p dq by ordering the orbit in q. ⟨p⟩ = 2πω is *not* the action.
   - For islands: area/2π from the m-step subsequence.
5. **Greene's residue on the learned map.** Golden approximants F_k/F_{k+1}, R = (2 − tr M)/4; K_c^θ
   where the elliptic residues cross R* ≈ 0.25. True-map code reproduces K_c to 1e-7.
6. **Delay-space caveat.** The closed-loop autoregressive model is a map on the delay space R^{2L};
   2L − 2 extra exponents should be strongly negative. Check.

## Experiments
1. **Probes** (`scripts/probe.py`): class, winding, action, log FTLE, K, by layer, position and K bin.
   Controls: fixed-window features (last 1/8/32 cells). Then causal tests: activation patching and steering
   along probe directions.
2. **Learned-map dynamics** (model C): log|det J| field, Lyapunov spectrum vs truth, vs training step and scale.
3. **Periodic orbits**: Newton on wrap(F^n(z) − z) seeded from true orbits; Floquet multipliers;
   residues of golden approximants vs context-K → K_c^θ.
4. **In-context K** (hidden-K runs): K probe vs context length; non-identifiability on tori.
5. **Entropy rate** (`scripts/analyze_entropy.py`): model CE vs Bayes oracle vs λ+ per position,
   class and K. Baseline: context parroting (nearest-neighbour copy).

## Milestones
- [x] Literature check (`docs/literature.md`)
- [x] Data generator and ground truth (labels, periodic orbits, residues, K_c)
- [x] Bayes-optimal oracle for the tokenized setting
- [x] Model, training loop (both variants), learned-map toolkit, tests
- [ ] Pilot T (1M params, K given), entropy analysis, probes ← in progress (CPU)
- [ ] Model C (hidden K): log det, Lyapunov, periodic orbits, K_c^θ
- [ ] Hidden-K T run: in-context K
- [ ] Causal interventions
- [ ] Scale (≥ 2 sizes, needs GPU), Hénon–Heiles
- [ ] Write-up: what the model learned vs what it faked

## Compute
This container is CPU-only (4 cores, ~10 GFLOP/s, ~35k tokens/s for a 1M-parameter model). The pilot fits.
The 5–20M models in the plan need a GPU.
