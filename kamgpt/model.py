"""Minimal pre-LN causal transformer for coarse-grained standard-map orbits.

Input at position t: Fourier features of a point z_t on the torus (bin centre during training; any
continuous point at analysis time, so d(output)/dz is defined), optionally plus an embedding of K.
Output at position t: logits over the nb^2 cells for x_{t+1} (head='cat', tokenized variant), or the
increment z_{t+1} - z_t with wrapped q-increment (head='reg', continuous variant: defines a learned map
F_theta(z | context) whose Jacobian, residues etc. can be computed).

Analysis hooks: `forward(..., return_resid=True)` returns the residual stream after every block.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def fourier_features(z, n_freq):
    """z: (..., 2) angles -> (..., 4 n_freq)."""
    k = torch.arange(1, n_freq + 1, device=z.device, dtype=z.dtype)
    a = z[..., :, None] * k  # (..., 2, n_freq)
    return torch.cat([torch.cos(a), torch.sin(a)], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, h, mlp_mult=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_mult * d), nn.GELU(), nn.Linear(mlp_mult * d, d))
        self.h = h

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, -1)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class OrbitGPT(nn.Module):
    def __init__(self, nb=32, d=128, n_layer=4, n_head=4, T=128, n_freq=4, use_K=True, head='cat'):
        super().__init__()
        self.cfg = dict(nb=nb, d=d, n_layer=n_layer, n_head=n_head, T=T, n_freq=n_freq, use_K=use_K, head=head)
        self.head_type = head
        self.n_freq, self.use_K, self.nb = n_freq, use_K, nb
        self.inp = nn.Linear(4 * n_freq, d)
        self.Kemb = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d)) if use_K else None
        self.pos = nn.Parameter(torch.zeros(T, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.lnf = nn.LayerNorm(d)
        # 'cat': logits over nb^2 cells
        # 'reg': (dq, dp) increments, F(z) = z + head(z). NB: a real-valued increment cannot be continuous
        #        on the torus (dq = p' winds once as p goes round), so 'reg' must contain a jump; avoid.
        # 'circ': 4 outputs read as two points on S^1, next angles = atan2; the forward pass returns the
        #        wrapped increment so that F(z) = z + forward(z) still holds, and F is smooth on the torus.
        n_out = {'cat': nb * nb, 'reg': 2, 'circ': 4}[head]
        self.head = nn.Linear(d, n_out)

    def embed(self, z, K=None):
        x = self.inp(fourier_features(z, self.n_freq)) + self.pos[: z.shape[1]]
        if self.use_K:
            x = x + self.Kemb(K.view(-1, 1, 1).to(x.dtype))
        return x

    def forward(self, z, K=None, return_resid=False):
        x = self.embed(z, K)
        resid = [x]
        for blk in self.blocks:
            x = blk(x)
            resid.append(x)
        out = self.head(self.lnf(x))
        if self.head_type == 'circ':
            ang = torch.stack([torch.atan2(out[..., 1], out[..., 0]), torch.atan2(out[..., 3], out[..., 2])], -1)
            out = torch.remainder(ang - z + math.pi, 2 * math.pi) - math.pi
        return (out, resid) if return_resid else out

    def next_state(self, z, K=None):
        """Regression/circle heads: predicted z_{t+1} (lifted, so that q advances by dq) at every position."""
        return z + self.forward(z, K)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
