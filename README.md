# kam-gpt: does a small transformer learn KAM structure?

Train small GPTs on orbits of the Chirikov standard map

$$p' = p + K\sin q,\qquad q' = q + p' \pmod{2\pi}$$

across the KAM breakdown $K_c = 0.971635\ldots$, then reverse-engineer what they learned using
dynamical systems theory as ground truth:
- tori, islands and the chaotic sea;
- action and winding numbers;
- Lyapunov exponents and Kolmogorov–Sinai entropy;
- unstable periodic orbits and Greene residues.

- **Plan and design decisions:** [`docs/plan.md`](docs/plan.md)
- **Literature and novelty:** [`docs/literature.md`](docs/literature.md)
- **Results log:** [`docs/results.md`](docs/results.md)

## Layout

```
kamgpt/                 library
  stdmap.py             map, batched orbits, ground-truth labels (weighted Birkhoff, FTLE, class, action)
  upo.py                symmetric periodic orbits (reversibility), continuation in K, Greene residues, K_c
  oracle.py             Bayes-optimal next-cell predictor (particle filter): the exact CE floor
  data.py               datasets (ICs + labels stored, orbits regenerated), tokenization
  model.py              OrbitGPT: head='cat' (tokenized) or 'reg' (continuous learned map)
  learned_map.py        F_θ(z | ctx): Jacobians, log|det J|, Lyapunov spectrum, Newton periodic orbits
scripts/
  fig_groundtruth.py    ground-truth validation figures
  train.py              training on fresh orbits (infinite data); eval CE by orbit class
  analyze_entropy.py    model vs Bayes oracle vs Pesin (λ+), by context length, class and K
  probe.py              linear probes on the residual stream, with fixed-window controls
tests/                  pytest: labels, Greene K_c, oracle ≈ λ+, learned-map toolkit vs exact map
docs/                   plan, literature, results log
figs/                   figures
runs/<name>/            per-run logs and metrics (checkpoints are not committed)
data/                   cached eval/probe sets and oracle CE (regenerable, not committed)
```

## Quickstart

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

```bash
python scripts/fig_groundtruth.py
```

```bash
python scripts/train.py --name pilot_Kgiven --d 128 --layers 4 --steps 10000
```

```bash
python scripts/analyze_entropy.py runs/pilot_Kgiven
```

```bash
python scripts/probe.py runs/pilot_Kgiven
```

Continuous hidden-K variant for the learned-map experiments:

```bash
python scripts/train.py --name cont_hiddenK --variant cont --hidden_K --d 128 --layers 4 --steps 10000
```
