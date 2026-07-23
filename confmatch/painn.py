#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dense PaiNN backbone (SO(3)-equivariant, irreps 0e + 1o).

Operates on padded dense tensors of shape (M, N, .) where M = B*K flattened
(molecule-conformer instances). Only equivariant operations are used:
  scalar s : (M,N,F)      0e   (invariant)
  vector v : (M,N,3,F)    1o   (rotates with R)

Every line preserves equivariance (see doc Part 0, table B):
  ||r_ij||, RBF, cutoff           -> 0e
  r_ij / ||r_ij||                 -> 1o
  scalar * vector                 -> 1o
  <v, v>, ||v||                   -> 0e  (CG 1x1->0)
  channel-mixing linear on v      -> 1o  (mixes channel dim, never the geometric dim)
No non-linearity or bias ever touches the geometric (3-)axis of v.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import N_Z


class RBF(nn.Module):
    """Gaussian radial basis on distances."""
    def __init__(self, n_rbf=20, cutoff=5.0):
        super().__init__()
        self.cutoff = cutoff
        centers = torch.linspace(0.0, cutoff, n_rbf)
        self.register_buffer("centers", centers)
        self.gamma = (n_rbf / cutoff) ** 2 * 0.5

    def forward(self, d):
        return torch.exp(-self.gamma * (d[..., None] - self.centers) ** 2)


def cosine_cutoff(d, cutoff):
    c = 0.5 * (torch.cos(math.pi * d / cutoff) + 1.0)
    return c * (d < cutoff).float()


class PaiNNInteraction(nn.Module):
    def __init__(self, F_dim, n_rbf, cutoff):
        super().__init__()
        self.cutoff = cutoff
        self.phi = nn.Sequential(nn.Linear(F_dim, F_dim), nn.SiLU(),
                                 nn.Linear(F_dim, 3 * F_dim))
        self.filter = nn.Linear(n_rbf, 3 * F_dim)

    def forward(self, s, v, rbf, rhat, fc, nbr):
        # s:(M,N,F) v:(M,N,3,F) rbf:(M,N,N,R) rhat:(M,N,N,3) fc:(M,N,N) nbr:(M,N,N)
        M, N, Fd = s.shape
        W = self.filter(rbf) * (fc * nbr)[..., None]           # (M,N,N,3F)
        x = self.phi(s)                                        # (M,N,3F)
        # message from j -> i : x_j gated by W_ij
        msg = x[:, None, :, :] * W                             # (M,N_i,N_j,3F)
        ds, dvv, dvs = torch.split(msg, Fd, dim=-1)
        d_s = ds.sum(dim=2)                                    # (M,N,F)  0e
        # vector update: v_j * dvv  +  rhat * dvs
        vj = v[:, None, :, :, :]                               # (M,1,N_j,3,F)
        dv = (vj * dvv[..., None, :]).sum(dim=2) \
             + (rhat[..., None] * dvs[:, :, :, None, :]).sum(dim=2)   # (M,N,3,F) 1o
        return d_s, dv


class PaiNNUpdate(nn.Module):
    def __init__(self, F_dim):
        super().__init__()
        self.U = nn.Linear(F_dim, F_dim, bias=False)          # channel mix on v (1o->1o)
        self.V = nn.Linear(F_dim, F_dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(2 * F_dim, F_dim), nn.SiLU(),
                                  nn.Linear(F_dim, 3 * F_dim))

    def forward(self, s, v):
        Uv = self.U(v)                                        # (M,N,3,F)
        Vv = self.V(v)
        vnorm = torch.linalg.norm(Vv, dim=2)                  # (M,N,F) 0e
        a = torch.cat([s, vnorm], dim=-1)                     # 0e
        a_ss, a_sv, a_vv = torch.split(self.mlp(a), s.shape[-1], dim=-1)
        inner = (Uv * Vv).sum(dim=2)                          # <Uv,Vv> (M,N,F) 0e
        d_s = a_ss + a_sv * inner                             # 0e
        d_v = a_vv[:, :, None, :] * Uv                        # scalar * 1o = 1o
        return d_s, d_v


class PaiNN(nn.Module):
    def __init__(self, F_dim=128, n_layers=4, n_rbf=20, cutoff=5.0):
        super().__init__()
        self.embed = nn.Embedding(N_Z, F_dim, padding_idx=0)
        self.rbf = RBF(n_rbf, cutoff)
        self.cutoff = cutoff
        self.inter = nn.ModuleList(PaiNNInteraction(F_dim, n_rbf, cutoff) for _ in range(n_layers))
        self.upd = nn.ModuleList(PaiNNUpdate(F_dim) for _ in range(n_layers))
        self.F_dim = F_dim

    def forward(self, z, coords, atom_mask):
        # z:(M,N)  coords:(M,N,3)  atom_mask:(M,N)
        M, N = z.shape
        s = self.embed(z)                                     # (M,N,F)
        v = torch.zeros(M, N, 3, self.F_dim, device=z.device, dtype=s.dtype)
        rij = coords[:, None, :, :] - coords[:, :, None, :]   # (M,N_i,N_j,3) = r_j - r_i
        d = torch.linalg.norm(rij, dim=-1)                    # (M,N,N)
        eye = torch.eye(N, device=z.device, dtype=torch.bool)[None]
        d = d.masked_fill(eye, 0.0)
        safe = d.clamp(min=1e-8)
        rhat = rij / safe[..., None]
        rbf = self.rbf(d)
        fc = cosine_cutoff(d, self.cutoff)
        pair = atom_mask[:, :, None] * atom_mask[:, None, :]
        nbr = pair * (~eye).float()                           # no self, no padding
        am = atom_mask[..., None]
        for inter, upd in zip(self.inter, self.upd):
            ds, dv = inter(s, v, rbf, rhat, fc, nbr)
            s = (s + ds) * am
            v = (v + dv) * am[..., None]
            ds, dv = upd(s, v)
            s = (s + ds) * am
            v = (v + dv) * am[..., None]
        return s, v
