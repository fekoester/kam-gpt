# Literature check (2026-12-14)

Targeted novelty check for the project. "Verified" means the arXiv or proceedings page was opened or
returned by search; anything else is flagged. Re-verify before citing.

**Bottom line:** no prior work trains a transformer on the standard map (or any mixed phase space with
KAM tori) and reverse-engineers it. Nearby work covers pieces, mostly for dissipative systems.
**Update (second pass):** parameter-aware reservoir computing (Ott, Lai and Wang groups, #16–#20) already
learns parameterised chaotic and Hamiltonian maps and extrapolates across bifurcations. #16 does it on the
standard map itself, with visual KAM diagrams. What remains open is quantitative: whether the learned map
preserves the structure that defines KAM (area preservation, periodic orbits and residues, K_c of the last
torus), and the off-trajectory accuracy of maps learned from orbits.

## Closest prior work

| # | Work | Status | Relevance |
|---|---|---|---|
| 1 | Yilun Liu, …, V. Tresp, Yunpu Ma, *Learning Chaos Without Seeing Chaos: Extrapolation of Global Dynamics in Autoregressive Transformers*, arXiv:2609.38814 (Sep 2026) | verified (abstract) | Small transformers trained from scratch on logistic/sine maps, Lorenz, Hopf with the parameter as a token; Feigenbaum ratio outside the training range; causal interventions on parameter flow. Reportedly λ_max of the frozen map (not confirmed). **Most threatening; dissipative/1D only.** |
| 2 | Bao, Lai, Gilpin, *Transformers for dynamical systems learn transfer operators in-context*, arXiv:2602.18679 (2026) | verified | 2-layer transformer forecasts in-context via delay embedding and long-lived invariant sets. |
| 3 | Duthé, Evangelou, Liu, Kevrekidis, Chatzi, *A Mechanistic Analysis of Transformers for Dynamical Systems*, arXiv:2512.21113 | verified | Attention as history-dependent recurrence / adaptive delay embedding; softmax convexity limits. |
| 4 | Kantamneni, Liu, Tegmark, *How Do Transformers "Do" Physics? Investigating the Simple Harmonic Oscillator*, arXiv:2405.17209, *Entropy* 26:997 (2024) | verified | Probing + causal criteria (matrix-exponential method). Template for experiment 1. |
| 5 | Vafa, Chang, Rambachan, Mullainathan, *What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models*, arXiv:2507.06952, ICML 2025 | verified | Orbit-trained models learn heuristics, not Newtonian mechanics. |
| 6 | Shai, Marzen, Teixeira, Gietelink Oldenziel, Riechers, *Transformers Represent Belief State Geometry in their Residual Stream*, arXiv:2405.15943, NeurIPS 2024 (+ Piotrowski et al., arXiv:2502.01954, ICML 2025) | verified | Belief states linearly decodable. Our tokenized model is a filter: same lens. |
| 7 | Riechers et al., *Next-token pretraining implies in-context learning*, arXiv:2505.18373 (2025) | exists; co-authors unconfirmed | In-context loss → entropy rate for HMMs. No KS-entropy/Lyapunov link. |
| 8 | Liu, Boullé, Sarfati, Earls, *LLMs learn governing principles of dynamical systems…*, arXiv:2402.00795, EMNLP 2024 | verified | In-context neural scaling law on chaotic/stochastic systems. |
| 9 | Zhang & Gilpin, *Zero-shot forecasting of chaotic systems*, arXiv:2409.15771, ICLR 2025; *Context parroting*, arXiv:2505.11349 | verified | Foundation models forecast by copying context motifs. **Baseline to beat.** |
| 10 | Lai, Bao, Gilpin, *Panda*, arXiv:2505.13755 | verified | Pretrained on ~2×10⁴ chaotic ODEs; preserves Lyapunov exponent. |
| 11 | Doria Rosales, Carbone, Lepreti, *Sci. Rep.* (2025), deep learning a non-integrable Hamiltonian system | metadata only | Nets fail to recover standard-map K; blame KAM coexistence. Foil for experiment 4. |
| 12 | Lee & Flach, *Deep Learning of Chaos Classification*, arXiv:2004.10980 | verified | CNN regular/chaotic classification on the standard map. |
| 13 | Chernyshov, Satanin, Shchur, arXiv:2509.11593 | verified | ResNet on Lyapunov maps recovers K_c of the standard map. |
| 14 | Burby, Tang, Maulik, HénonNets, arXiv:2007.04496, *PPCF* 63, 024001 (2020) | verified | Symplectic-by-construction neural Poincaré maps. Control model for symplecticity. |
| 15 | Mikhaeil, Monfared, Durstewitz, arXiv:2110.07238 (NeurIPS 2022); Eisenmann et al. SCYFI, arXiv:2310.17561 (NeurIPS 2023); Hess et al., arXiv:2306.04406 (ICML 2023) | verified | Lyapunov spectra and k-cycles of trained RNNs. Precedent for experiments 2–3 (RNNs only). |
| 16 | Zhang, Fan, Wang, Wang, *Learning Hamiltonian dynamics by reservoir computer*, arXiv:2104.14474, *PRE* 104, 024205 (2021) | verified (full text) | **Closest precedent, missed in the first pass.** Parameter-aware reservoir computer (β as bias input) trained on 6–8 standard-map orbits at K = 0.5 and 1 (and the double pendulum) reconstructs the "KAM dynamics diagram" for unseen initial conditions/parameters. Evaluation is visual or climate-based. No K scan or K_c, no periodic orbits or residues, no symplecticity test, no off-trajectory accuracy. |
| 17 | Patel & Ott, *Using ML to anticipate tipping points and extrapolate to post-tipping dynamics of non-stationary dynamical systems*, arXiv:2207.00521, *Chaos* 33, 023143 (2023) | verified (abstract) | Ott group: parameter-aware ML extrapolates across a bifurcation. Fails when "too much" extrapolation is needed; hybrid with an approximate model helps. Dissipative systems. |
| 18 | Kong, Fan, Grebogi, Lai, *Machine learning prediction of critical transition and system collapse*, arXiv:2012.01545 (2021; journal: Phys. Rev. Research, volume not re-verified) | verified (arXiv id via search) | Lai group: parameter-aware reservoir computing trained pre-transition predicts the critical point and post-transition dynamics (crises in dissipative systems). Origin of the "parameter channel" idea. |
| 19 | Kawano, Soroka, Stephens, *Optimizing reservoir computing for reconstructing ergodic properties*, arXiv:2605.01439 (2026) | verified (abstract, partial text) | Single-trajectory RC on the standard map at K = 1 reproduces λ1 = −λ2 and invariant marginals. No parameter dependence, no KAM structure. |
| 20 | Pathak, Hunt, Girvan, Lu, Ott, *PRL* 120, 024102 (2018); Lu, Hunt, Ott, *Chaos* 28, 061104 (2018) | known, not re-verified | Foundational reservoir-computing results: model-free forecasting and attractor "climate" reconstruction. |

Also: Liu & Tegmark AI Poincaré, *PRL* 126, 180604 (2021); AI Poincaré 2.0 arXiv:2203.12610;
Song et al. arXiv:2508.12448 (energy decodable in LLM residual streams); Celletti et al. *Sci. Rep.* 2022;
Saltas & Lukes-Gerakopoulos arXiv:2402.12359; Zu, Xu, Hao arXiv:2510.21318; Peano arXiv:2611.36115
(ViT on Poincaré sections); Choi arXiv:2607.28977 (random-feature HNNs extrapolating KAM breakup).

Not found / unverified: a Barrio et al. deep-learning chaos-detection paper; Akram & Vikalo arXiv:2410.16546.

## Novelty per component (5 = no close precedent)

| Component | Score | Closest |
|---|---|---|
| 1. Probes for action, winding, regular/chaotic + causal interventions | 4 | Kantamneni 2024, Shai 2024 |
| 2. Lyapunov spectrum + symplecticity defect of the learned map | 3 | Liu et al. 2026 (λ_max, unconfirmed), Durstewitz group (RNNs) |
| 3. Periodic orbits, Floquet, Greene residues → model's own K_c^θ | 5 | SCYFI, Chernyshov 2025 (distant) |
| 4. In-context inference of hidden K | 3 | Liu et al. 2026, Doria Rosales 2025 |
| 5. CE → KS entropy (Pesin) in chaos, → 0 on tori | 4 | Riechers 2025 (HMMs only) |

## Positioning
- Frame as "Does a transformer learn Hamiltonian structure?": KAM theory as ground truth for interpretability.
- Headlines: the model's own K_c^θ from Greene residues; emergent (or not) area preservation, tracked over
  training and scale.
- Component 5: computational mechanics meets Pesin. The asymptotic loss has a closed-form target; state the
  partition explicitly (finite partition gives an ε-entropy).
- Baselines/foils: context parroting; Vafa 2025 (heuristics); Doria Rosales 2025 (K non-identifiable on tori).
- Cite and contrast arXiv:2609.38814 prominently.
