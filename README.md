# kam-gpt: does a small transformer learn KAM structure?

Train small GPTs on orbits of the Chirikov standard map (p' = p + K sin q, q' = q + p') across the
KAM breakdown K_c = 0.971635..., then reverse-engineer what they learned.

## Layout
- `kamgpt/stdmap.py`: map, batched orbits, ground-truth labels (weighted-Birkhoff winding number
  and convergence digits, FTLE, class rotational/island/chaotic/ambiguous, island period, action).
- `kamgpt/upo.py`: symmetric periodic orbits via reversibility (T = I1∘I0) and continuation in K,
  monodromy, Greene residues, K_c from golden approximants (reproduces 0.9716353 at 377/610).
- `kamgpt/oracle.py`: Bayes-optimal next-cell predictor (particle filter on cylinder sets):
  the exact floor for the tokenized model's cross-entropy.
- `kamgpt/model.py`: OrbitGPT. `head='cat'` = tokenized variant (filter on coarse histories),
  `head='reg'` = continuous variant (defines a learned map F_θ(z | context)).
- `kamgpt/data.py`: datasets (ICs + labels stored, orbits regenerated), tokenization.
- `scripts/fig_groundtruth.py`: validation figures in `figs/`.
- `scripts/train.py`: training on fresh orbits; eval CE per position split by orbit class.

## Two model variants
- **T (token)**: inputs are cell centres, output categorical over nb² cells. Loss floor is the
  entropy rate of the partition process: → λ+ (Pesin) on the chaotic component, → 0 on tori.
  Used for the entropy-rate result, belief-state probes, in-context K.
- **C (continuous)**: exact inputs, regression of the wrapped increment, K hidden. A fixed context
  defines a 2D map whose Jacobian, log|det J|, periodic orbits and residues give the model's own K_c^θ.
