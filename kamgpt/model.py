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
    def __init__(self, nb=32, d=128, n_layer=4, n_head=4, T=128, n_freq=4, use_K=True, head='cat',
                 bottleneck=False, d_dec=64, enc_trans=False, khead='direct', d_loc=128):
        super().__init__()
        self.cfg = dict(nb=nb, d=d, n_layer=n_layer, n_head=n_head, T=T, n_freq=n_freq, use_K=use_K, head=head)
        if bottleneck:
            self.cfg.update(bottleneck=True, d_dec=d_dec)
        self.bottleneck = bottleneck
        # encoder variants (bottleneck only):
        #   enc_trans: each token also gets the previous state and the wrapped increment z_t - z_{t-1} as inputs,
        #              so a transition is visible to one token without an attention hop
        #   khead='ratio': K_hat_t = (lam0 K0 + sum_{s<=t} a_s) / (lam0 + sum_{s<=t} b_s), with per-token a_s and
        #              b_s = softplus(.) >= 0 read from the residual stream. This is the posterior mean of a Bayesian
        #              linear regression with sufficient statistics (a, b): exact least squares if a = dp sin q,
        #              b = sin^2 q. The only division is the final ratio, done exactly; sigma ~ (lam0 + sum b)^(-1/2).
        #   khead='local': the same ratio readout, but a_s, b_s come from a per-token MLP of the single transition
        #              (z_{s-1}, z_s) only -- no attention, the transformer is not used. The sums cannot telescope
        #              (a running estimate written back as differences), so the only way to fit K is a genuine
        #              learned sufficient statistic: in-context regression with learned features.
        self.enc_trans, self.khead = enc_trans, khead
        if enc_trans or khead != 'direct':
            assert bottleneck
            self.cfg.update(enc_trans=enc_trans, khead=khead)
            if khead == 'local' and d_loc != 128:
                self.cfg.update(d_loc=d_loc)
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
        # 'symp': exactly area-preserving control. The head outputs Fourier coefficients of n_shear pairs of
        #        shears  p <- p + f_j(q),  q <- q + p + g_j(p)  (each det J = 1). Coefficients at position t
        #        come from the residual stream at t-1 (a learned vector at t = 0), so they depend on the
        #        context only, never on z_t: for a fixed context z_t -> z_{t+1} is exactly symplectic.
        self.n_shear, self.n_mode = 2, 6
        n_out = {'cat': nb * nb, 'reg': 2, 'circ': 4, 'symp': self.n_shear * 2 * 2 * self.n_mode}[head]
        self.head = nn.Linear(d, n_out)
        if head == 'symp':
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)  # start at the integrable twist map
            self.coef0 = nn.Parameter(torch.zeros(n_out))
        # K bottleneck (symp head, hidden K): the context enters the map only through a scalar estimate.
        #   encoder: transformer -> Khead -> (K_hat_t, log sigma_t) from z_0..z_t (trained by a Gaussian NLL on K)
        #   decoder: shear coefficients = dec(K), a small MLP of one scalar; the map at position t uses K_hat_{t-1}
        #            (K_prior at t = 0), so for a fixed context z_t -> z_{t+1} is still exactly symplectic, and it
        #            can depend on the history in no way other than through K_hat.
        # forward(z, K) with K given evaluates the decoder at the true K (the 'K-given readout' of the same model).
        if bottleneck:
            assert head == 'symp' and not use_K
            self.Khead = nn.Linear(d, 2)
            nn.init.zeros_(self.Khead.weight); nn.init.zeros_(self.Khead.bias)
            if khead == 'local':
                nin = 8 * n_freq + 2
                self.loc = nn.Sequential(nn.Linear(nin, d_loc), nn.GELU(), nn.Linear(d_loc, d_loc), nn.GELU(),
                                         nn.Linear(d_loc, 2))
                nn.init.zeros_(self.loc[-1].weight); nn.init.zeros_(self.loc[-1].bias)
            if khead in ('ratio', 'local'):   # outputs (u, beta): b = softplus(beta), a = b + u  (so K_hat starts at K0 = 1)
                self.K0 = nn.Parameter(torch.tensor(1.0))
                self.lam0_raw = nn.Parameter(torch.tensor(0.5413))   # softplus -> 1.0
                self.ls0 = nn.Parameter(torch.tensor(-1.0))
            if enc_trans:
                self.trans = nn.Linear(4 * n_freq + 3, d)
                nn.init.zeros_(self.trans.weight); nn.init.zeros_(self.trans.bias)
            self.K_prior = nn.Parameter(torch.tensor(1.0))
            self.dec = nn.Sequential(nn.Linear(1, d_dec), nn.GELU(), nn.Linear(d_dec, d_dec), nn.GELU(),
                                     nn.Linear(d_dec, n_out))
            nn.init.zeros_(self.dec[-1].weight); nn.init.zeros_(self.dec[-1].bias)
            del self.head, self.coef0

    def embed(self, z, K=None):
        x = self.inp(fourier_features(z, self.n_freq)) + self.pos[: z.shape[1]]
        if getattr(self, 'enc_trans', False):
            prev = torch.cat([z[:, :1], z[:, :-1]], 1)
            dz = torch.remainder(z - prev + math.pi, 2 * math.pi) - math.pi
            mask = torch.ones_like(z[..., :1]); mask[:, 0] = 0
            x = x + self.trans(torch.cat([fourier_features(prev, self.n_freq) * mask, dz * mask, mask], -1))
        if self.use_K:
            x = x + self.Kemb(K.view(-1, 1, 1).to(x.dtype))
        return x

    def encode(self, z):
        """Bottleneck encoder: per-position (K_hat, log sigma), each from z_0..z_t, shape (B, T)."""
        if getattr(self, 'khead', 'direct') == 'local':
            prev = torch.cat([z[:, :1], z[:, :-1]], 1)
            dz = torch.remainder(z - prev + math.pi, 2 * math.pi) - math.pi
            o = self.loc(torch.cat([fourier_features(prev, self.n_freq), fourier_features(z, self.n_freq), dz], -1))
            return self._ratio(o, mask=(torch.arange(z.shape[1], device=z.device) > 0).to(o.dtype))  # none at t=0
        x = self.embed(z)
        for blk in self.blocks:
            x = blk(x)
        return self.K_hat(x)

    def _ratio(self, o, mask=None):
        b = F.softplus(o[..., 1]); a = b + o[..., 0]
        if mask is not None:
            a, b = a * mask, b * mask
        lam0 = F.softplus(self.lam0_raw)
        den = lam0 + torch.cumsum(b, -1)
        Kh = (lam0 * self.K0 + torch.cumsum(a, -1)) / den
        return Kh, (self.ls0 - 0.5 * torch.log(den)).clamp(-12.0, 2.0)

    def K_hat(self, x):
        """Bottleneck encoder readout from the residual stream x (B, T, d): per-position K_hat and log sigma (B, T)."""
        o = self.Khead(self.lnf(x))
        if getattr(self, 'khead', 'direct') == 'ratio':
            return self._ratio(o)
        return 1.0 + o[..., 0], o[..., 1].clamp(-12.0, 2.0)

    def _forward_bn(self, z, K=None, return_K=False):
        Kh, ls = self.encode(z)                                          # (B, T): estimate from z_0..z_t
        Km = torch.cat([self.K_prior.expand(z.shape[0], 1), Kh[:, :-1]], 1) if K is None \
            else K.view(-1, 1).to(z.dtype).expand(z.shape[0], z.shape[1])
        c = self.dec(Km[..., None])
        out = self._shears(z, c.view(*c.shape[:2], self.n_shear, 2, 2, self.n_mode))
        return (out, Kh, ls) if return_K else out

    def train_outputs(self, z, K, detach_dec=False):
        """Bottleneck training pass: increments with the decoder at K_hat (end to end) and at the true K, plus
        the per-position estimate (K_hat, log sigma)."""
        Kh, ls = self.encode(z)
        Km = torch.cat([self.K_prior.expand(z.shape[0], 1), Kh[:, :-1]], 1)
        Kt = K.view(-1, 1).to(z.dtype).expand(z.shape[0], z.shape[1])
        sh = (*z.shape[:2], self.n_shear, 2, 2, self.n_mode)
        if detach_dec:  # the K_hat path trains the encoder only; the decoder learns from the true K alone
            dec_hat = torch.func.functional_call(self.dec, {k: v.detach() for k, v in self.dec.named_parameters()},
                                                 (Km[..., None],))
        else:
            dec_hat = self.dec(Km[..., None])
        return (self._shears(z, dec_hat.view(sh)), self._shears(z, self.dec(Kt[..., None]).view(sh)), Kh, ls)

    def context_coef(self, ctx, K=None):
        """symp head: shear coefficients for a free point at position L = len(ctx), shape (1, n_shear, 2, 2, n_mode)."""
        if self.bottleneck:
            if K is None:
                K = self.encode(ctx)[0][:, -1]
            return self.dec(K.view(1, 1).to(ctx.dtype)).view(1, self.n_shear, 2, 2, self.n_mode)
        x = self.embed(ctx, K)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.lnf(x[:, -1])).view(1, self.n_shear, 2, 2, self.n_mode)

    def forward(self, z, K=None, return_resid=False):
        if self.bottleneck:
            assert not return_resid
            return self._forward_bn(z, K)
        x = self.embed(z, K)
        resid = [x]
        for blk in self.blocks:
            x = blk(x)
            resid.append(x)
        out = self.head(self.lnf(x))
        if self.head_type == 'symp':
            c = torch.cat([self.coef0.expand(out.shape[0], 1, -1), out[:, :-1]], 1)  # shift: coefs from t-1
            out = self._shears(z, c.view(*c.shape[:2], self.n_shear, 2, 2, self.n_mode))
        if self.head_type == 'circ':
            ang = torch.stack([torch.atan2(out[..., 1], out[..., 0]), torch.atan2(out[..., 3], out[..., 2])], -1)
            out = torch.remainder(ang - z + math.pi, 2 * math.pi) - math.pi
        return (out, resid) if return_resid else out

    def _shears(self, z, c):
        """Apply the shear composition with coefficients c[..., j, (f|g), (cos|sin), mode]; return the wrapped increment."""
        k = torch.arange(1, self.n_mode + 1, device=z.device, dtype=z.dtype)
        q, p = z[..., 0], z[..., 1]
        for j in range(self.n_shear):
            a = q[..., None] * k
            p = p + (c[..., j, 0, 0, :] * torch.cos(a) + c[..., j, 0, 1, :] * torch.sin(a)).sum(-1)
            b = p[..., None] * k
            q = q + p + (c[..., j, 1, 0, :] * torch.cos(b) + c[..., j, 1, 1, :] * torch.sin(b)).sum(-1)
            if j < self.n_shear - 1:
                q = q - p  # only the last drift carries the twist q <- q + p; earlier drifts are pure g_j(p)
        return torch.remainder(torch.stack([q, p], -1) - z + math.pi, 2 * math.pi) - math.pi

    def next_state(self, z, K=None):
        """Regression/circle heads: predicted z_{t+1} (lifted, so that q advances by dq) at every position."""
        return z + self.forward(z, K)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
