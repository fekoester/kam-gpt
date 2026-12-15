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
    if cfg.get('bottleneck') and os.environ.get('BN_REFINE') == '1':
        # in-context system identification with the model's own decoder: start from the encoder's K_hat and
        # minimise the one-step prediction error of dec(K) over the context transitions (Gauss-Newton in K)
        md = model.double().eval()
        return (lambda c, K=None: LearnedMap(md, c, refine_K(md, c))), False, \
            f"GPT head={cfg['head']} bottleneck, K refined on the context with the learned decoder"
    # K-bottleneck models: BN_TRUE_K=1 evaluates the decoder at the true K (no in-context inference)
    use_K = cfg['use_K'] or (cfg.get('bottleneck', False) and os.environ.get('BN_TRUE_K') == '1')
    return (lambda c, K=None: LearnedMap(model, c, K if use_K else None)), use_K, \
        f"GPT head={cfg['head']} use_K={cfg['use_K']} bottleneck={cfg.get('bottleneck', False)} readout_K={use_K}"


def refine_K(model, ctx, iters=8):
    """argmin_K sum_t |wrap(F_dec(K)(z_t) - z_{t+1})|^2 over the context, by Gauss-Newton from the encoder's
    K_hat. Uses only the learned decoder, never the true map. With fewer than 2 points returns K_hat."""
    import math
    z = torch.as_tensor(np.mod(ctx, 2 * np.pi), dtype=torch.float64)[None]
    with torch.no_grad():
        x = model.embed(z)
        for blk in model.blocks:
            x = blk(x)
        K = model.K_hat(x)[0][:, -1].reshape(())
    if z.shape[1] < 2:
        return float(K)
    zi, tgt = z[0, :-1], torch.remainder(z[0, 1:] - z[0, :-1] + math.pi, 2 * math.pi) - math.pi

    def resid(Kv):
        c = model.dec(Kv.view(1, 1)).view(1, model.n_shear, 2, 2, model.n_mode).expand(len(zi), -1, -1, -1, -1)
        return (torch.remainder(model._shears(zi, c) - tgt + math.pi, 2 * math.pi) - math.pi).reshape(-1)

    for _ in range(iters):
        J = torch.autograd.functional.jacobian(resid, K)
        r = resid(K).detach()
        step = (J * r).sum() / ((J * J).sum() + 1e-30)
        K = (K - step).detach()
        if abs(float(step)) < 1e-12:
            break
    return float(K)
