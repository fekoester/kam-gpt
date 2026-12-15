"""Train OrbitGPT on fresh standard-map orbits (infinite data), evaluate per-position cross-entropy
split by ground-truth orbit class on a fixed labelled eval set.

Usage: python scripts/train.py --name pilot --d 96 --layers 3 --steps 6000
"""
import sys, os, time, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
import torch.nn.functional as F
from kamgpt.model import OrbitGPT
from kamgpt.stdmap import orbits, TWO_PI
from kamgpt.data import make_split, tokenize, bin_centres

ap = argparse.ArgumentParser()
ap.add_argument('--name', default='pilot')
ap.add_argument('--nb', type=int, default=32)
ap.add_argument('--d', type=int, default=96)
ap.add_argument('--layers', type=int, default=3)
ap.add_argument('--heads', type=int, default=4)
ap.add_argument('--T', type=int, default=128)
ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--steps', type=int, default=6000)
ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--Kmin', type=float, default=0.4)
ap.add_argument('--Kmax', type=float, default=1.6)
ap.add_argument('--hidden_K', action='store_true')
ap.add_argument('--variant', default='token', choices=['token', 'cont'])
ap.add_argument('--head', default='circ', choices=['reg', 'circ', 'symp'], help='cont variant output head')
ap.add_argument('--obs_noise', type=float, default=0.0, help='cont variant: Gaussian input noise')
ap.add_argument('--kick_prob', type=float, default=0.0,
                help='cont variant: per-step probability of an intervention x_{t+1} = T(x_t) + delta (target stays T(x_t) - x_t)')
ap.add_argument('--kick_size', type=float, default=0.3,
                help='Gaussian std of delta; half of the kicks instead resample the state uniformly on the torus')
ap.add_argument('--bottleneck', action='store_true',
                help='symp head + hidden K: the context enters the map only through a scalar K_hat (aux NLL on K)')
ap.add_argument('--dec_detach', action='store_true',
                help='bottleneck: the K_hat path does not train the decoder (otherwise early, uncertain positions '
                     'blur the decoder towards E[T_K | K_hat])')
ap.add_argument('--enc_trans', action='store_true', help='bottleneck: transition (previous state, increment) inputs')
ap.add_argument('--khead', default='direct', choices=['direct', 'ratio', 'local'], help='bottleneck: K readout')
ap.add_argument('--d_loc', type=int, default=128, help='bottleneck, khead local: width of the per-transition MLP')
ap.add_argument('--k_weight', type=float, default=1.0, help='bottleneck: weight of the Gaussian NLL on K_hat')
ap.add_argument('--eval_every', type=int, default=500)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--save_every', type=int, default=0, help='also keep ckpt_step{N}.pt every N steps')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--resume', action='store_true', help='continue from runs/<name>/ckpt.pt (model, optimizer, schedule, rng)')
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
root = os.path.join(os.path.dirname(__file__), '..')
outdir = os.path.join(root, 'runs', args.name); os.makedirs(outdir, exist_ok=True)

nb, T = args.nb, args.T
rng = np.random.default_rng(args.seed)


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


def kicked_orbits(q0, p0, K):
    """Inputs x_t with random interventions: x_{t+1} = T_K(x_t) w.p. 1 - kick_prob, else T_K(x_t) + delta.
    Returns inputs (B, T, 2) on the torus and targets wrap(T_K(x_t) - x_t): the target is always the true map
    of the actual input, so a kicked input is unpredictable from the history and must be read."""
    B = len(q0)
    x = np.zeros((B, T, 2)); x[:, 0, 0], x[:, 0, 1] = q0, p0
    tgt = np.zeros((B, T, 2))
    for t in range(T):
        q, p = x[:, t, 0], x[:, t, 1]
        pn = p + K * np.sin(q); qn = q + pn
        tgt[:, t] = np.stack([wrap(qn - q), wrap(pn - p)], -1)
        if t + 1 < T:
            nxt = np.stack([qn, pn], -1)
            kick = rng.random(B) < args.kick_prob
            unif = rng.random(B) < 0.5
            d = args.kick_size * rng.standard_normal((B, 2))
            nxt[kick & ~unif] += d[kick & ~unif]
            nxt[kick & unif] = rng.uniform(0, TWO_PI, ((kick & unif).sum(), 2))
            x[:, t + 1] = np.mod(nxt, TWO_PI)
    return x, tgt


def make_batch(q0, p0, K, train=True):
    if args.variant == 'cont' and train and args.kick_prob > 0:
        x, dz = kicked_orbits(q0, p0, K)
        return (torch.tensor(x, dtype=torch.float32), torch.tensor(dz, dtype=torch.float32),
                torch.tensor(K, dtype=torch.float32))
    Z = orbits(q0, p0, K, T + 1)                       # (B, T+1, 2) lifted
    if args.variant == 'cont':
        Zt = np.mod(Z, TWO_PI)
        zin = Zt[:, :-1] + args.obs_noise * rng.standard_normal(Zt[:, :-1].shape)
        dz = wrap(Zt[:, 1:] - Zt[:, :-1])              # target increments, wrapped to (-pi, pi]
        return (torch.tensor(zin, dtype=torch.float32), torch.tensor(dz, dtype=torch.float32),
                torch.tensor(K, dtype=torch.float32))
    tok = tokenize(Z, nb)                               # (B, T+1)
    zin = bin_centres(tok[:, :-1], nb)                  # coarse-grained observations
    return (torch.tensor(zin, dtype=torch.float32), torch.tensor(tok[:, 1:]),
            torch.tensor(K, dtype=torch.float32))


# fixed labelled eval set on a K grid
ev_path = os.path.join(root, 'data', 'eval_grid.npz')
K_eval = [0.5, 0.7, 0.9, 0.97, 1.05, 1.2, 1.4]
if os.path.exists(ev_path):
    ev = dict(np.load(ev_path))
else:
    ev = make_split(len(K_eval) * 600, seed=12345, K_values=K_eval)
    np.savez(ev_path, **ev)
ev_batch = make_batch(ev['q0'], ev['p0'], ev['K'], train=False)  # eval on clean orbits

model = OrbitGPT(nb=nb, d=args.d, n_layer=args.layers, n_head=args.heads, T=T, use_K=not args.hidden_K,
                 head='cat' if args.variant == 'token' else args.head, bottleneck=args.bottleneck,
                 enc_trans=args.enc_trans, khead=args.khead, d_loc=args.d_loc)
print(f'params: {model.n_params()/1e6:.3f}M', flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)


def lossfn(out, y, reduction='mean'):
    """token: cross-entropy (nats); cont: squared error of the wrapped increment (sum over q, p)."""
    if args.variant == 'token':
        return F.cross_entropy(out.transpose(1, 2), y, reduction=reduction)
    err = torch.remainder(out - y + np.pi, TWO_PI) - np.pi
    se = (err ** 2).sum(-1)
    return se.mean() if reduction == 'mean' else se


@torch.no_grad()
def evaluate():
    model.eval()
    z, y, K = ev_batch
    ce = []
    Kerr = []
    for s in range(0, len(y), 256):
        if args.bottleneck:  # evaluate the hidden-K path (decoder at the in-context estimate)
            lg, Kh, _ = model._forward_bn(z[s:s + 256], None, return_K=True)
            Kerr.append((Kh - K[s:s + 256, None]).abs())
        else:
            lg = model(z[s:s + 256], K[s:s + 256])
        ce.append(lossfn(lg, y[s:s + 256], reduction='none'))
    ce = torch.cat(ce).numpy()  # (N, T) nats
    model.train()
    out = {'mean': float(ce.mean())}
    if Kerr:
        Kerr = torch.cat(Kerr).numpy()
        for t in (0, 1, 3, 7, 15, 63, 127):
            out[f'medKerr_t{t}'] = float(np.median(Kerr[:, t]))
    for k, nm in enumerate(['rot', 'isl', 'chaos']):
        sel = ev['kind'] == k
        if sel.any():
            out[nm + '_last32'] = float(ce[sel, -32:].mean())
    return out, ce


log, start = [], 1
ckpt_path = os.path.join(outdir, 'ckpt.pt')
if args.resume and os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ck['model'])
    if 'opt' in ck:
        opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        rng.bit_generator.state = ck['rng']; torch.set_rng_state(ck['torch_rng'])
        start = ck['step'] + 1
    log = json.load(open(os.path.join(outdir, 'log.json')))
    print(f'resumed at step {start}', flush=True)
threads_file = os.path.join(outdir, 'threads')  # write an int here to change the thread count live
t0 = time.time()
for step in range(start, args.steps + 1):
    q0 = rng.uniform(0, TWO_PI, args.bs); p0 = rng.uniform(0, TWO_PI, args.bs)
    K = rng.uniform(args.Kmin, args.Kmax, args.bs)
    z, y, Kt = make_batch(q0, p0, K)
    if args.bottleneck:
        out_hat, out_true, Kh, ls = model.train_outputs(z, Kt, detach_dec=args.dec_detach)
        nll = (0.5 * ((Kh - Kt[:, None]) * torch.exp(-ls)) ** 2 + ls).mean()
        loss_map = lossfn(out_hat, y)
        loss = loss_map + lossfn(out_true, y) + args.k_weight * nll
    else:
        loss = lossfn(model(z, Kt), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 50 == 0:
        extra = f' map {loss_map.item():.2e} nll {nll.item():.3f}' if args.bottleneck else ''
        print(f'step {step} loss {loss.item():.4f}{extra}  {(time.time()-t0)/(step-start+1):.3f}s/step', flush=True)
        if os.path.exists(threads_file):
            try:
                nt = int(open(threads_file).read().strip())
                if nt != torch.get_num_threads():
                    torch.set_num_threads(nt); t0 = time.time(); start = step + 1
                    print(f'threads -> {nt}', flush=True)
            except ValueError:
                pass
    if step % args.eval_every == 0 or step == args.steps:
        ev_out, ce = evaluate()
        ev_out['step'] = step; ev_out['time'] = time.time() - t0
        log.append(ev_out); print('EVAL', json.dumps(ev_out), flush=True)
        torch.save({'model': model.state_dict(), 'cfg': model.cfg, 'args': vars(args),
                    'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step,
                    'rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state()}, ckpt_path)
    if args.save_every and step % args.save_every == 0:
        torch.save({'model': model.state_dict(), 'cfg': model.cfg, 'step': step},
                   os.path.join(outdir, f'ckpt_step{step}.pt'))
        np.save(os.path.join(outdir, 'eval_ce.npy'), ce.astype(np.float32))
        json.dump(log, open(os.path.join(outdir, 'log.json'), 'w'), indent=1)
print('done', flush=True)
