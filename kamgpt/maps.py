"""Load any continuous run (transformer checkpoint or reservoir computer) as a factory of learned maps F_c."""
import os
import numpy as np
import torch

from .learned_map import LearnedMap


def map_factory(run):
    """Returns (make_map(ctx, K) -> LearnedMap-like, use_K, description)."""
    if os.path.exists(os.path.join(run, 'rc.npz')):
        from .rc import Reservoir, RCMap
        rc = Reservoir.from_state(dict(np.load(os.path.join(run, 'rc.npz'), allow_pickle=True)))
        return (lambda c, K=None: RCMap(rc, c, K if rc.use_K else None)), rc.use_K, f'RC N={rc.N}'
    from .model import OrbitGPT
    ck = torch.load(os.path.join(run, 'ckpt.pt'), weights_only=False)
    cfg = ck['cfg']
    model = OrbitGPT(**cfg); model.load_state_dict(ck['model'])
    return (lambda c, K=None: LearnedMap(model, c, K if cfg['use_K'] else None)), cfg['use_K'], \
        f"GPT head={cfg['head']} use_K={cfg['use_K']}"
