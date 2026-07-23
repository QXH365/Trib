#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EGIB -- Equivariant Geometric Information Bottleneck (doc Part 3).

Given per-atom equivariant features for the K candidate conformers of ONE molecule
  s : (B,K,N,F)   0e
  v : (B,K,N,3,F) 1o
compute the 2D-conditional whitening statistics ACROSS the K candidates (the ensemble),
whiten, gate with invariant-only inputs, inject per-irrep isotropic noise, and return the
whitened+gated features plus the closed-form IB loss.

The three theorems that are hard constraints here (doc 3.2/3.4/3.5):
  * Lemma A : type>=1 noise must be isotropic zero-mean  -> eps1 ~ N(0, I3/3)
  * Lemma B : the gate must be an invariant scalar        -> gate MLP eats only invariants
  * Lemma C : ensemble mean of type>=1 is exactly 0       -> mu1 := 0, whitening only divides
  variance for v uses the modulus-collapse sigma1 = sqrt(mean_k ||v||^2 / 3), NEVER V.std
  (per-component variance is anisotropic -> breaks equivariance, doc 3.3.2).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def gumbel_sigmoid(logits, tau, hard=False, training=True, floor=0.0):
    """`floor` keeps a minimum fraction of every channel open: lam -> floor + (1-floor)*lam.

    Without it the gates are an absorbing state. Shut gates mean no information reaches the
    readout, so CE sits at chance, so there is no useful gradient on the gate MLP, so nothing
    reopens them -- one transient overshoot kills the run permanently (observed: openness driven
    to 0.05 in one epoch, CE stuck at ln K thereafter). A couple of percent of guaranteed capacity
    is negligible for compression but leaves a gradient path back.
    """
    if training:
        u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
        g = torch.log(u) - torch.log(1 - u)
        y = torch.sigmoid((logits + g) / tau)
    else:
        y = torch.sigmoid(logits)
    if hard:
        y = (y > 0.5).float() + y - y.detach()
    return floor + (1.0 - floor) * y if floor else y


class EGIB(nn.Module):
    def __init__(self, F_dim, h2d_dim, tau=0.5, sigma_noise=1.0, shrink_nu=1.0,
                 gate_floor=0.02):
        super().__init__()
        self.F_dim = F_dim
        self.tau = tau
        self.sigma = sigma_noise
        # Shrinkage of the ensemble variance toward a learned per-channel prior scale.
        # Rationale: the whitening statistics are estimated from only K in {2..6} candidates. At
        # K=2 the ML estimate makes s_hat = (s-mu0)/sigma0 identically +-1 per channel, i.e. the
        # amplitude information is destroyed and only the sign survives; K=3 is nearly as
        # degenerate. Mixing in nu pseudo-observations of a learned global scale keeps sigma0 from
        # tracking the sample spread exactly, so small-K groups retain amplitude.
        # Both priors are per-channel SCALARS (0e), so type-1 is still divided by an isotropic
        # quantity and Lemma C (no mean subtraction for l>=1) is untouched -- equivariance holds.
        self.shrink_nu = shrink_nu
        self.gate_floor = gate_floor
        self.log_s0_prior = nn.Parameter(torch.zeros(F_dim))
        self.log_s1_prior = nn.Parameter(torch.zeros(F_dim))
        # Diagnostic override: force every gate to a constant. lam_override=0 shuts the bottleneck
        # completely, which is where the closed-form IB attains its minimum -- measuring the IB
        # there gives the FLOOR, i.e. how much compression is physically available. The constraint
        # target must sit strictly above it or the controller chases an unreachable value forever.
        self.lam_override = None
        # gate MLPs: inputs are all invariant (0e). type-0 and type-1 gates separately.
        gate_in0 = h2d_dim + h2d_dim + F_dim + F_dim         # h2d, hfrag, log sigma0, s_hat
        gate_in1 = h2d_dim + h2d_dim + F_dim + F_dim + F_dim  # + ||v_hat||
        self.gate0 = nn.Sequential(nn.Linear(gate_in0, F_dim), nn.SiLU(), nn.Linear(F_dim, F_dim))
        self.gate1 = nn.Sequential(nn.Linear(gate_in1, F_dim), nn.SiLU(), nn.Linear(F_dim, F_dim))

    def forward(self, s, v, h2d, hfrag_at, atom_mask, conf_mask, hard=False):
        """s:(B,K,N,F) v:(B,K,N,3,F) h2d:(B,N,H) hfrag_at:(B,N,H) (fragment feat gathered to atoms)
        atom_mask:(B,N) conf_mask:(B,K). Returns s_t, v_t (same shapes), ib_loss (scalar)."""
        B, K, N, Fd = s.shape
        cm = conf_mask[:, :, None, None]                              # (B,K,1,1)
        denomK = conf_mask.sum(1).clamp(min=1)[:, None, None]         # (B,1,1) number of confs

        # ---- ensemble statistics over the K candidates (doc 3.9.1 Step 3) ----
        # shrunk toward a learned prior scale: var = (K*var_emp + nu*prior) / (K + nu).
        # K is small (2..6), so the raw ML variance is both high-variance and degenerate at K=2.
        nu = self.shrink_nu
        # Clamp the EXPONENT, never the result. exp(x).clamp(...) looks safe -- the forward value is
        # bounded -- but the clamp hands back a zero gradient which exp's backward then multiplies
        # by its own overflowed local derivative, giving 0*inf = nan and silently poisoning every
        # parameter on the next step. Bounding x keeps exp in range so no infinity is ever formed.
        # +-9.2 reproduces the intended [1e-4, 1e4] variance range.
        p0 = torch.exp((2 * self.log_s0_prior).clamp(-9.2, 9.2))      # (F,) prior variance
        p1 = torch.exp((2 * self.log_s1_prior).clamp(-9.2, 9.2))
        mu0 = (s * cm).sum(1) / denomK                                # (B,N,F) 0e
        var0 = ((s - mu0[:, None]) ** 2 * cm).sum(1) / denomK
        var0 = (denomK * var0 + nu * p0) / (denomK + nu)
        sigma0 = torch.sqrt(var0 + 1e-5)                             # (B,N,F)
        # type-1: mu1 := 0 (Lemma C). variance = modulus collapse, isotropic.
        v2 = (v ** 2).sum(dim=3)                                     # ||v||^2 over geom axis -> (B,K,N,F)
        var1 = (v2 * cm).sum(1) / (denomK * 3.0)                     # (B,N,F) 0e
        var1 = (denomK * var1 + nu * p1) / (denomK + nu)
        sigma1 = torch.sqrt(var1 + 1e-5)                             # (B,N,F) 0e

        # ---- whitening ----
        s_hat = (s - mu0[:, None]) / (sigma0[:, None] + 1e-6)        # 0e: sub + div
        v_hat = v / (sigma1[:, None, :, None, :] + 1e-6)            # 1o: DIVIDE ONLY (Lemma C)

        # ---- gates (invariant inputs only, Lemma B) ----
        h2dK = h2d[:, None].expand(B, K, N, -1)
        hfrK = hfrag_at[:, None].expand(B, K, N, -1)
        log_s0 = torch.log(sigma0[:, None].expand(B, K, N, Fd) + 1e-6)
        log_s1 = torch.log(sigma1[:, None].expand(B, K, N, Fd) + 1e-6)
        vhat_norm = torch.linalg.norm(v_hat, dim=3)                 # (B,K,N,F) 0e
        in0 = torch.cat([h2dK, hfrK, log_s0, s_hat], dim=-1)
        in1 = torch.cat([h2dK, hfrK, log_s1, s_hat, vhat_norm], dim=-1)
        p0 = self.gate0(in0)                                        # logits, 0e
        p1 = self.gate1(in1)
        lam0 = gumbel_sigmoid(p0, self.tau, hard, self.training, self.gate_floor)
        lam1 = gumbel_sigmoid(p1, self.tau, hard, self.training, self.gate_floor)
        if self.lam_override is not None:
            lam0 = torch.full_like(lam0, self.lam_override)
            lam1 = torch.full_like(lam1, self.lam_override)

        # ---- gated bottleneck + isotropic noise (Lemma A) ----
        # Training: stochastic bottleneck (noise on). Eval: posterior mean = gated feature only,
        # which is deterministic AND exactly SO(3)-equivariant (the noise, drawn in the global
        # frame, would otherwise break pointwise equivariance -- see doc 3.2). E[eps]=0 so the
        # mean is just lam*feature.
        if self.training:
            eps0 = torch.randn_like(s_hat) * self.sigma
            eps1 = torch.randn_like(v) * (self.sigma / (3 ** 0.5))      # N(0, sigma^2 I3/3)
            s_t = lam0 * s_hat + (1 - lam0) * eps0
            v_t = lam1[:, :, :, None, :] * v_hat + (1 - lam1[:, :, :, None, :]) * eps1
        else:
            s_t = lam0 * s_hat
            v_t = lam1[:, :, :, None, :] * v_hat

        am = atom_mask[:, None, :, None]
        s_t = s_t * am
        v_t = v_t * am[..., None]

        # ---- closed-form IB loss (doc 3.3.5 / Part 5), per irrep ----
        # L^(l) = -(2l+1)/2 log A + (2l+1)/(2m) A + ||B||^2/(2m),  A=sum_i(1-lam)^2, B=sum_i lam*feat
        m = atom_mask.sum(1).clamp(min=1)[:, None, None]           # atoms per molecule
        amk = atom_mask[:, None, :, None]
        # type-0 (dim 1)
        # A -> 0 in the all-gates-open limit, where d/dA log(A + eps) = 1/eps blows up (-5e5 at
        # eps=1e-6) and can overflow downstream. Clamping A instead bounds that derivative to
        # 1/A_MIN and costs nothing: reaching A < 1e-3 needs every single lambda above 0.99.
        A_MIN = 1e-3
        A0 = ((1 - lam0) ** 2 * amk).sum(2).clamp(min=A_MIN)       # (B,K,F)
        B0 = (lam0 * s_hat * amk).sum(2)                           # (B,K,F)
        L0 = (-0.5 * torch.log(A0) + A0 / (2 * m) + B0 ** 2 / (2 * m))
        # type-1 (dim 3): ||B||^2 sums the geometric axis
        A1 = ((1 - lam1) ** 2 * amk).sum(2).clamp(min=A_MIN)       # (B,K,F)
        Bvec = (lam1[:, :, :, None, :] * v_hat * amk[..., None]).sum(2)   # (B,K,3,F)
        B1sq = (Bvec ** 2).sum(2)                                  # (B,K,F) -- invariant ||.||^2
        L1 = (-1.5 * torch.log(A1 + 1e-6) + 3 * A1 / (2 * m) + B1sq / (2 * m))

        cmk = conf_mask[:, :, None]
        ib = ((L0 + L1) * cmk).sum() / (cmk.sum() * Fd + 1e-6)
        # Mean gate openness over real atoms/conformers. This -- not the IB value -- is what the
        # constraint controller targets: it is bounded in [0,1], has a direct reading ("keep this
        # fraction of the channels"), and is not confounded by feature scale. The IB value mixes
        # gate state with feature magnitude through its ||B||^2 term, so it drifts upward during
        # training even at zero compression pressure (observed: ib_tor -0.08 -> 1.05 with lam=0).
        gmask = amk * cmk[..., None]                               # (B,K,N,1) real atom & conformer
        denom = gmask.sum() * Fd + 1e-6                            # valid gate entries per irrep
        gate_open = ((lam0 + lam1) * gmask).sum() / (2 * denom)
        aux = {"lam0": lam0, "lam1": lam1, "sigma1": sigma1, "gate_open": gate_open}
        return s_t, v_t, ib, aux
