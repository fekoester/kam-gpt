# kam-gpt: does a small transformer learn KAM structure?

We train small GPT-style transformers (≈0.8M parameters) to predict orbits of the
**Chirikov standard map** and ask whether they learn *the physics*, not just good next-step predictions:

$$p' = p + K\sin q,\qquad q' = q + p' \pmod{2\pi}.$$

The test is sharp. For a fixed context, the trained network *defines* a 2-D map $F_\theta(\cdot\mid\text{ctx})$.
We analyse that learned map as a dynamical system in its own right:
- its Jacobian and area defect;
- its Lyapunov spectrum;
- its periodic orbits;
- its **Greene residues**, which give the learned map's own critical point $K_c^\theta$, where its last golden
  KAM torus breaks.

The true value is $K_c = 0.971635\ldots$

<p align="center">
  <img src="figs/hero_phase_portraits.png" width="820" alt="True and learned standard map phase portraits at K = 0.97">
  <br>
  <em>Phase portrait of the true map (left) and of the map a transformer learned from a single chaotic context
  at K = 0.97 (right; K hidden, trained with kicked states). Each point is an iterate of the learned map itself.
  The main islands, island chains, rotational tori and chaotic sea are reproduced.</em>
</p>

## TL;DR

- **Yes, to about 1e-4.** With an exactly area-preserving output head, the learned map reproduces the
  golden-approximant thresholds 3/5 … 34/55 to within 1e-4. That includes their alternation and geometric
  convergence. Its critical point is $K_c^\theta = 0.97153 \pm 10^{-4}$ (K given).
- **Two failure modes have to be removed first.**
  1. *Local chart.* A model that must infer K from the context, trained on clean orbits, learns a map that is
     correct only near the actual next state ($K_c^\theta \approx 0.77$). Training on 2–10 % *kicked* states (the
     input is perturbed, the target is still $T_K(x)$) forces the factorisation "infer K, then apply $T_K$".
  2. *Non-symplectic error.* Unconstrained heads get the 3/5 threshold right but lose most orbits of period
     ≥ 13. A ±2 % pointwise area defect turns elliptic points into sinks.
- **Hidden K at K-given precision.** A scalar *K bottleneck* makes the learned maps a one-parameter family
  $F_{\hat K}$. Fitting the model's own decoder to the context transitions then identifies K to 1e-7, with or
  without kicks.
- **In-context system identification is the hard part.** Attention-based K readouts plateau at 1e-3, whatever
  the size, number of steps or readout. A per-transition statistic (no attention) learns the least-squares
  weighting and reaches 7e-5. Its floor is set by *ergodic averaging* of its own approximation error.
- **Closed-loop metrics are nearly blind to all of this.** Valid-prediction time and twin Lyapunov exponents
  barely separate the models. Greene residues of the learned map do, by orders of magnitude.

## Headline result

<p align="center">
  <img src="figs/summary_kc.png" width="760" alt="Learned critical point K_c^theta minus true K_c for each model">
</p>

| model (0.8M-param GPT, 10k steps unless noted) | $K_c^\theta$ (true 0.971635) | what limits it |
|---|---|---|
| hidden K, clean orbits | ≈ 0.77 | learned map is a *local chart* around the actual next state |
| hidden K, 2 % kicked states | 0.9645 ± 0.006 | residual off-orbit error |
| hidden K, 10 % kicked states (2 seeds) | 0.9718 ± 0.002 | in-context K inference, ~1.5e-3 |
| **hidden K, K bottleneck + decoder fit of K** | **0.97167** (34/55 within 4e-5) | decoder error 2–5e-5 |
| **K given, symplectic head** | **0.97153 ± 1e-4** | 1e-4 map error |
| K given, non-symplectic head | 3/5 right; period ≥ 13 orbits lost | pointwise area defect |
| reservoir computer, K given, closed loop | 0.980 | biased toward regularity |

## How it works

**Data.** Fresh orbits are generated for every batch (infinite data), with $K \sim U(0.4, 1.6)$, random initial
conditions on the torus and length T = 128. Ground-truth labels come from `kamgpt/stdmap.py` and `kamgpt/upo.py`:
- orbit class (rotational / island / chaotic) from weighted Birkhoff averages;
- winding number and action;
- finite-time Lyapunov exponents;
- symmetric periodic orbits and Greene residues. These reproduce $K_c$ to 1e-7.

**Model** (`kamgpt/model.py`). A pre-LN causal transformer: d = 128, 4 layers, 4 heads, Fourier-feature inputs.
K is either given as an input or **hidden**, in which case it must be inferred from the context. Output heads:

| head | output | property |
|---|---|---|
| `circ` | next angles on $S^1$ | smooth on the torus, not area-preserving |
| `symp` | a composition of shears $p \leftarrow p + f_j(q)$, $q \leftarrow q + p + g_j(p)$ | $\det J = 1$ exactly, so for a fixed context the learned map is symplectic by construction |

In the `symp` head, $f_j$ and $g_j$ are Fourier series whose coefficients are read from the residual stream at
position t − 1.

**Interventional training** (`--kick_prob`). With probability p the next input is replaced by
$T_K(x_t) + \delta$, either Gaussian with σ = 0.3 or a uniform resample, while the target stays $T_K(x_t) - x_t$.
A kicked input cannot be predicted from the history, so the model has to read the state and apply the map
everywhere, not only on the orbit it was shown.

**K bottleneck** (`--bottleneck`). The context enters the map only through one scalar:
- an *encoder* produces $\hat K_t$ and $\log\sigma_t$, trained with a Gaussian NLL on K;
- a small *decoder* MLP maps $K \mapsto$ shear coefficients.

The learned maps then form a one-parameter family, and K can be re-identified at test time by Gauss–Newton on the
context transitions using only the learned decoder (`BN_REFINE=1`).

**Analysis of the learned map** (`kamgpt/learned_map.py`, `scripts/analyze_greene.py`).
- Newton's method on $F^n(z) = z + 2\pi m$ finds the golden approximants $m/n$ of the learned map.
- $R = (2 - \operatorname{tr} M)/4$ gives their residues.
- $K_n^\theta$ is where $R$ crosses the threshold, and extrapolating the approximant sequence gives $K_c^\theta$.

## Results in figures

**Greene's criterion on the learned map (K given, symplectic head).** The left panel shows the residues of the
golden approximants against the true ones, over 10 decades. The right panel shows the fraction of contexts in
which each approximant's torus survives, with the per-approximant thresholds $K_n^\theta$ next to the true $K_n$.

<img src="figs/greene_cont_symp_kick_Kgiven.png" alt="Greene residues of the learned map vs the true map">

**K bottleneck.** The panels show:
- (a) in-context inference of K: fitting the decoder to the context gives K to 1e-6;
- (b) map error off the orbit: the local-chart pathology (orange) disappears with the bottleneck, even without
  kicks;
- (c) Greene thresholds against the true ones.

<img src="figs/bottleneck.png" alt="K bottleneck: K inference, off-orbit error, Greene thresholds">

**Can the encoder itself learn exact system identification?** For a Markov system the likelihood factorises over
transitions. For the standard map the exact estimator is least squares:

$$\hat K_L = \frac{\sum_{s} \Delta p_s \sin q_{s-1}}{\sum_s \sin^2 q_{s-1}}.$$

The encoder variants compare as follows:
- *Transformer encoders* plateau at ~1e-3, whatever the readout. Given an exact ratio-of-sums readout, the
  network bypasses it: it computes a running estimate with attention and writes it back as differences, so the
  sums *telescope* (panel c).
- *A per-transition statistic*, an MLP of $(z_{s-1}, z_s)$ only, learns $b_s \propto \sin^2 q_{s-1}$
  (correlation 0.93) and reaches 6.8e-5 after 300k steps.
- *What limits it* is not noise. Its approximation error ε(z) is a smooth field on the torus, and along a
  quasi-periodic orbit $\tfrac1L\sum_s \varepsilon(z_s) \to \langle\varepsilon\rangle_\mu$, the average over that
  orbit's invariant measure. This is a fixed bias per torus that more context cannot average away.

<img src="figs/encoder.png" alt="Encoder study: K inference, training curves, telescoping vs averaging">

The full lab notebook is in [`docs/results.md`](docs/results.md), newest first. Its entries cover:
- the tokenized variant: entropy rate against a Bayes-optimal particle-filter oracle and Pesin's λ⁺, and linear
  probes, a null result at this scale;
- mechanism tests: parroting rejected;
- area-contraction tracking;
- the reservoir-computer comparison;
- critical scaling out to 144/233;
- the capacity and steps ablations.

## Reproduce

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

Train the main models (about 2 h each on 1–4 CPU threads; no GPU needed):

```bash
python scripts/train.py --name cont_symp_kick_Kgiven --variant cont --head symp --kick_prob 0.1 --d 128 --layers 4 --steps 10000 --lr 1e-3
```

```bash
python scripts/train.py --name cont_symp_hiddenK --variant cont --head symp --hidden_K --d 128 --layers 4 --steps 10000 --lr 1e-3
```

```bash
python scripts/train.py --name cont_symp_kick_hiddenK --variant cont --head symp --hidden_K --kick_prob 0.1 --d 128 --layers 4 --steps 10000 --lr 1e-3
```

```bash
python scripts/train.py --name cont_symp_bnd_hiddenK --variant cont --head symp --hidden_K --bottleneck --dec_detach --d 128 --layers 4 --steps 10000 --lr 1e-3
```

The per-transition K head trains fast (≈0.04 s/step), because the transformer is not used:

```bash
python scripts/train.py --name cont_symp_bnd_local300k_hiddenK --variant cont --head symp --hidden_K --bottleneck --dec_detach --khead local --d 128 --layers 4 --steps 300000 --lr 1e-3
```

Analyse a run:
- `analyze_greene.py`: Greene residues → $K_c^\theta$, written to `runs/<run>/greene.json` and
  `figs/greene_<run>.png`.
- `analyze_kinference.py`: K inference against context length.
- `analyze_local_chart.py`: off-orbit map error.

```bash
GREENE_NMAX=55 python scripts/analyze_greene.py runs/cont_symp_kick_Kgiven 5
```

```bash
python scripts/analyze_kinference.py runs/cont_symp_bnd_hiddenK
```

```bash
python scripts/analyze_local_chart.py runs/cont_symp_hiddenK runs/cont_symp_kick_hiddenK
```

For bottleneck models, `BN_REFINE=1` makes these analyses re-identify K with the decoder fit, and `BN_TRUE_K=1`
evaluates the decoder at the true K. Checkpoints are not committed. The per-run metrics and analysis outputs
(`runs/<run>/*.json`) are.

## Repository layout

```
kamgpt/
  stdmap.py          standard map, batched orbits, tangent dynamics, ground-truth labels
  upo.py             symmetric periodic orbits, continuation in K, Greene residues, K_c
  model.py           OrbitGPT: tokenized or continuous; circ / symp heads; K bottleneck and encoder variants
  learned_map.py     F_θ(z | ctx): Jacobians, area defect, Lyapunov spectrum, Newton periodic orbits
  maps.py            load any run (transformer or reservoir computer) as a factory of learned maps
  oracle.py          Bayes-optimal next-cell predictor (particle filter): exact cross-entropy floor
  parrot.py          context-parroting baseline
  rc.py, rc_closed.py  parameter-aware reservoir computer and its closed-loop periodic orbits
  data.py            datasets and tokenization
scripts/
  train.py, train_rc.py          training
  analyze_*.py                   Greene, K inference, local chart, critical scaling, contraction, mechanism, ...
  fig_*.py                       figures
  diag/                          encoder anatomy and the supervised-statistic control
tests/               pytest: ground truth (K_c to 1e-7), learned-map toolkit vs exact map, heads, encoders
docs/
  results.md         lab notebook with every experiment, its numbers and figures (newest first)
  plan.md            research plan and design decisions
  literature.md      related work and what is new here
figs/                all figures
runs/<run>/          per-run metrics and analysis outputs (checkpoints not committed)
```

## Related work

Learning parameterised dynamics and extrapolating across bifurcations has mostly been studied with
*parameter-aware reservoir computers*: Kong, Fan, Grebogi & Lai (2021); Patel & Ott, *Chaos* 33, 023143 (2023).
The closest precedent is Zhang, Fan, Wang & Wang, *PRE* 104, 024205 (2021). They train such a reservoir computer
on standard-map orbits and reconstruct the KAM diagram visually, without a K scan, periodic orbits, residues or
K_c.

Transformers on dynamical systems include the in-context forecasting work of the Gilpin group (context parroting,
Panda, transfer operators). This project differs in two ways:
- it reads off the *learned map's own* KAM structure (Greene residues, $K_c^\theta$), which turns out to be far
  more discriminating than closed-loop forecasting metrics;
- it identifies two failure modes, the local chart and the non-symplectic error, together with their fixes.

See [`docs/literature.md`](docs/literature.md) for the full list.

## License

MIT. See [`LICENSE`](LICENSE). Code and experiments were developed with [Claude Code](https://claude.com/claude-code).
