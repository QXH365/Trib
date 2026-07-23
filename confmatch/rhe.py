#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RHE -- Rigid-Hinge Encoding, the S^1 (torsion) half of the bottleneck (doc Part 4).

The conformational manifold is a torsional torus. For each rotatable bond we compute the
dihedral theta_d (an SE(3)-INVARIANT scalar by construction, doc 4.6), embed it in the
Fourier basis {cos k theta, sin k theta} restricted to the symmetry-allowed modes
(C_n hinge -> only n | k survive, doc 4.8.3 -- this is what makes automorphic conformers
representationally identical, e.g. a methyl's 120-degree twist), gate each mode with an
invariant scalar (Lemma B), and inject isotropic N(0, sigma^2 I_2) noise per mode (Lemma A on
SO(2): rho_k is orthogonal, same proof).

Lemma C on S^1: E_Uniform[cos k theta] = 0 for k>=1, so the "off" state = uniform angle =
"2D knows nothing about this torsion" = maximum entropy on the circle. We therefore do NOT
subtract a mean from the k>=1 Fourier features either -- only the k=0 (constant) mode carries
a bias, matching the atom-level type-0 vs type>=1 split exactly.
"""

import torch
import torch.nn as nn

from .egib import gumbel_sigmoid


def dihedral(p0, p1, p2, p3):
    """Differentiable dihedral angle a-j-k-b. Inputs (...,3). Returns (...) in radians."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / (torch.linalg.norm(b1, dim=-1, keepdim=True) + 1e-8)
    w = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
    x = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
    y = torch.cross(b1n, w, dim=-1)
    return torch.atan2((x * y).sum(-1), (x * w).sum(-1))


class RHE(nn.Module):
    def __init__(self, h2d_dim, k_fourier=3, emb_dim=64, tau=0.5, sigma_noise=1.0,
                 gate_floor=0.02):
        super().__init__()
        self.k_fourier = k_fourier
        self.n_modes = k_fourier + 1
        self.tau = tau
        self.sigma = sigma_noise
        # torsion descriptor from the two hinge atoms' 2D features (invariant) + which modes allowed
        gate_in = 2 * h2d_dim + self.n_modes
        self.gate = nn.Sequential(nn.Linear(gate_in, emb_dim), nn.SiLU(),
                                  nn.Linear(emb_dim, self.n_modes))
        # each torsion -> embedding; input = gated fourier features (2 per mode, 1 for k=0)
        feat_dim = 1 + 2 * k_fourier                          # k=0 (cos only) + (cos,sin) for k>=1
        self.proj = nn.Sequential(nn.Linear(feat_dim + 2 * h2d_dim, emb_dim), nn.SiLU(),
                                   nn.Linear(emb_dim, emb_dim))
        self.emb_dim = emb_dim
        self.gate_floor = gate_floor
        self.lam_override = None      # force all gates to a constant (diagnostics/ablation)

    def forward(self, coords, torsions, tor_mask, mode_mask, h2d, conf_mask, hard=False):
        """coords:(B,K,N,3) torsions:(B,T,4) tor_mask:(B,T) mode_mask:(B,T,n_modes)
        h2d:(B,N,H). Returns tor_emb:(B,K,Tdim) pooled, ib_loss, aux."""
        B, K, N, _ = coords.shape
        T = torsions.shape[1]
        H = h2d.shape[-1]
        if T == 0:
            z = torch.zeros(B, K, self.emb_dim, device=coords.device)
            return z, coords.new_zeros(()), {}

        idx = torsions.clamp(min=0)                           # (B,T,4)
        # gather coords for the 4 atoms of each torsion, for every conformer
        p = []
        for a in range(4):
            ia = idx[:, :, a]                                 # (B,T)
            ga = torch.gather(coords, 2, ia[:, None, :, None].expand(B, K, T, 3))  # (B,K,T,3)
            p.append(ga)
        theta = dihedral(p[0], p[1], p[2], p[3])              # (B,K,T)  SE(3)-invariant

        # Fourier features restricted to allowed modes
        ks = torch.arange(self.n_modes, device=coords.device).float()   # 0..K
        ang = theta[..., None] * ks                          # (B,K,T,n_modes)
        cos = torch.cos(ang)
        sin = torch.sin(ang)
        mm = mode_mask[:, None]                               # (B,1,T,n_modes)
        cos = cos * mm
        sin = sin * mm

        # hinge 2D features (invariant): the two central atoms j,k
        hj = torch.gather(h2d, 1, idx[:, :, 1:2].expand(B, T, H))   # (B,T,H)
        hk = torch.gather(h2d, 1, idx[:, :, 2:3].expand(B, T, H))
        hjk = torch.cat([hj, hk], dim=-1)                    # (B,T,2H)

        # gate per mode (invariant inputs; shared across conformers -> allocates capacity)
        glog = self.gate(torch.cat([hjk, mode_mask], dim=-1))       # (B,T,n_modes)
        lam = gumbel_sigmoid(glog, self.tau, hard, self.training,
                             self.gate_floor) * mode_mask     # (B,T,n_modes)
        if self.lam_override is not None:
            lam = torch.full_like(lam, self.lam_override) * mode_mask
        lamK = lam[:, None]                                  # (B,1,T,n_modes)

        # build the (cos,sin) feature vector, k=0 uses cos only (=1); gate + isotropic noise.
        # Eval uses the posterior mean (noise off) -- deterministic and SE(3)-invariant.
        if self.training:
            eps_c = torch.randn_like(cos) * self.sigma
            eps_s = torch.randn_like(sin) * self.sigma
            cos_t = lamK * cos + (1 - lamK) * eps_c
            sin_t = lamK * sin + (1 - lamK) * eps_s
        else:
            cos_t = lamK * cos
            sin_t = lamK * sin
        # assemble features: mode0 -> cos only; modes>=1 -> (cos,sin)
        feats = [cos_t[..., 0:1]]
        for k in range(1, self.n_modes):
            feats.append(cos_t[..., k:k + 1])
            feats.append(sin_t[..., k:k + 1])
        feat = torch.cat(feats, dim=-1)                      # (B,K,T, 1+2*k_fourier)

        hjkK = hjk[:, None].expand(B, K, T, 2 * H)
        emb = self.proj(torch.cat([feat, hjkK], dim=-1))     # (B,K,T,emb)
        tmask = tor_mask[:, None, :, None]
        emb = emb * tmask
        # pool torsions -> per-conformer torsion embedding
        tor_emb = emb.sum(2) / tor_mask.sum(1).clamp(min=1)[:, None, None]

        # IB loss on the torsion irreps (S^1): same closed form, irrep dim = 2 for k>=1, 1 for k=0.
        # Sum is over torsions d (the pooled readout units); disallowed modes excluded per torsion.
        m = tor_mask.sum(1).clamp(min=1)[:, None, None]      # torsions per mol  (B,1,1)
        tmk = tor_mask[:, None, :, None]                     # (B,1,T,1)
        maskT = (mode_mask * tor_mask[..., None])[:, None]   # (B,1,T,n_modes) allowed & real
        A = ((1 - lamK) ** 2 * maskT).sum(2).clamp(min=1e-3)  # (B,1,n_modes); see egib.py A_MIN
        Bc = (lamK * cos * tmk).sum(2)                       # cos already mode-masked
        Bs = (lamK * sin * tmk).sum(2)
        Bsq = Bc ** 2 + Bs ** 2                              # (B,K,n_modes)
        dim = torch.ones(self.n_modes, device=coords.device)
        dim[1:] = 2.0
        L = (-0.5 * dim * torch.log(A) + 0.5 * dim * A / m + Bsq / (2 * m))   # A already clamped
        mode_used = ((mode_mask * tor_mask[..., None]).sum(1) > 0).float()   # (B,n_modes)
        L = L * mode_used[:, None]                           # drop globally-unused modes
        # Average over the modes actually in play, NOT sum. EGIB reports its IB as a mean over its
        # F channels; summing here would make the torsion term ~F times larger per unit of beta, so
        # a single beta would silently be tuning RHE only and the two ablations would not be
        # comparable. Both terms are now "mean nats per conformer per bottleneck unit".
        n_used = mode_used.sum(-1).clamp(min=1)[:, None]     # (B,1)
        ib = ((L.sum(-1) / n_used) * conf_mask).sum() / (conf_mask.sum() + 1e-6)
        # Mean gate openness over (real torsion, symmetry-allowed mode) pairs -- the quantity the
        # constraint controller targets. See the note in egib.py: bounded, scale-free, low-noise.
        vm = mode_mask * tor_mask[..., None]                 # (B,T,n_modes) allowed & real
        gate_open = (lam * vm).sum() / (vm.sum() + 1e-6)
        return tor_emb, ib, {"lam_tor": lam, "theta": theta, "gate_open": gate_open}
