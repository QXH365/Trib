#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Spectrum tower + learned 2D-conditional whitening + a small 2D graph encoder.

Each modality (IR, Raman) has its own 1D-CNN encoder phi_m(S_m). The query is a SINGLE
spectrum (inductive test: unseen molecule, no candidate spectra available), so the whitening
statistics cannot be empirical over a group -- they are PREDICTED from the 2D graph:
  z_Sm = (phi_m(S) - mu^S_m(G)) / sigma^S_m(G)
This is the doc's "learned / inductive" whitening (3.6): G says where the common mode sits;
the residual is the discriminative part. mu^S(G), sigma^S(G) come from the shared 2D GNN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import N_Z


class Graph2D(nn.Module):
    """Small message-passing net on topology (atom Z + bond adjacency). All features 0e."""
    def __init__(self, dim=128, n_layers=3):
        super().__init__()
        self.embed = nn.Embedding(N_Z, dim, padding_idx=0)
        self.msg = nn.ModuleList(nn.Sequential(nn.Linear(dim, dim), nn.SiLU()) for _ in range(n_layers))
        self.upd = nn.ModuleList(nn.Sequential(nn.Linear(2 * dim, dim), nn.SiLU()) for _ in range(n_layers))
        self.dim = dim

    def forward(self, z, adj, atom_mask):
        h = self.embed(z)                                   # (B,N,d)
        deg = adj.sum(-1, keepdim=True).clamp(min=1)
        for msg, upd in zip(self.msg, self.upd):
            m = torch.bmm(adj, msg(h)) / deg                # mean aggregation
            h = upd(torch.cat([h, m], dim=-1)) * atom_mask[..., None]
        return h                                            # (B,N,d) 0e per-atom 2D features


def frag_pool(h_atom, frag_id, frag_mask, atom_mask):
    """Pool per-atom features into per-fragment features, then scatter back to atoms.
    Returns (hfrag_per_atom, hfrag). frag_id:(B,N) frag_mask:(B,F) atom_mask:(B,N).

    The count MUST be the number of *real* atoms per fragment. Padding atoms carry frag_id 0
    (the collate default), so counting them would divide fragment 0 by a number that depends on
    the largest molecule in the batch -- i.e. the same molecule would get different features
    depending on who it is batched with."""
    B, N, D = h_atom.shape
    F = frag_mask.shape[1]
    hfrag = h_atom.new_zeros(B, F, D)
    cnt = h_atom.new_zeros(B, F, 1)
    hfrag.scatter_add_(1, frag_id[..., None].expand(B, N, D), h_atom * atom_mask[..., None])
    cnt.scatter_add_(1, frag_id[..., None].expand(B, N, 1), atom_mask[..., None])
    hfrag = hfrag / cnt.clamp(min=1)
    hfrag_at = torch.gather(hfrag, 1, frag_id[..., None].expand(B, N, D))
    return hfrag_at, hfrag


class AttnPool1d(nn.Module):
    """Attention pooling over the frequency axis: a learned per-head query weights positions so
    the encoder focuses on the few discriminative bands instead of averaging everything away."""
    def __init__(self, dim, n_heads=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_heads, dim // n_heads) * 0.02)
        self.h = n_heads
        self.scale = (dim // n_heads) ** -0.5

    def forward(self, x):                                    # x: (M, dim, L)
        M, D, L = x.shape
        xh = x.transpose(1, 2).reshape(M, L, self.h, D // self.h)
        attn = torch.einsum("mlhd,hd->mlh", xh, self.q) * self.scale
        attn = attn.softmax(dim=1)                           # over frequency positions
        out = torch.einsum("mlh,mlhd->mhd", attn, xh)
        return out.reshape(M, D)


class SpecEncoder(nn.Module):
    """1D-CNN over a spectrum -> embedding.
    - a second input channel = absolute (normalised) wavenumber breaks translation-invariance so
      the model can exploit absolute peak POSITION (the dominant conformer cue);
    - milder downsampling (~219 tokens) + attention pooling preserve fine peak-shift localisation;
    - a final affine-free LayerNorm standardises the embedding so the downstream distillation
      target (empirical mean/std over K) stays O(1) and predictable REGARDLESS of the encoder --
      this is the robustness fix that stops `aux` from exploding when the encoder changes."""
    def __init__(self, out_dim=128, dropout=0.1, n_pos_freq=6, width=1.0):
        super().__init__()
        self.n_pos_freq = n_pos_freq
        in_ch = 1 + 2 * n_pos_freq                            # spectrum + Fourier(position)
        c1, c2, c3 = (max(8, int(round(c * width))) for c in (32, 64, 128))
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, c1, 15, stride=2, padding=7), nn.SiLU(),
            nn.Conv1d(c1, c2, 11, stride=2, padding=5), nn.SiLU(), nn.Dropout(dropout),
            nn.Conv1d(c2, c3, 7, stride=2, padding=3), nn.SiLU(),
            nn.Conv1d(c3, out_dim, 5, stride=2, padding=2), nn.SiLU(), nn.Dropout(dropout),
        )
        self.pool = AttnPool1d(out_dim)
        self.norm = nn.LayerNorm(out_dim, elementwise_affine=False)
        self.out_dim = out_dim

    def forward(self, x):
        # x:(...,W) -> (...,out_dim)
        shape = x.shape[:-1]
        W = x.shape[-1]
        xf = x.reshape(-1, 1, W)
        M = xf.shape[0]
        # Fourier positional encoding over the wavenumber axis: finer band localisation than a
        # single linear ramp. freqs = pi * 2^k so each channel resolves a different length scale.
        t = torch.linspace(0.0, 1.0, W, device=x.device, dtype=x.dtype)
        ks = (2.0 ** torch.arange(self.n_pos_freq, device=x.device, dtype=x.dtype)) * torch.pi
        ang = t[None, :] * ks[:, None]                        # (n_pos_freq, W)
        pos = torch.cat([ang.sin(), ang.cos()], dim=0)        # (2*n_pos_freq, W)
        pos = pos[None].expand(M, -1, W)
        f = self.stem(torch.cat([xf, pos], dim=1))           # (M,out_dim,L)
        y = self.norm(self.pool(f))                          # (M,out_dim) standardised
        return y.reshape(*shape, -1)


class NodeAttnPool(nn.Module):
    """Masked attention pooling over atoms -> one graph vector (richer than mean-pool)."""
    def __init__(self, dim, n_heads=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_heads, dim // n_heads) * 0.02)
        self.h = n_heads
        self.scale = (dim // n_heads) ** -0.5

    def forward(self, h, mask):                              # h:(B,N,D) mask:(B,N)
        B, N, D = h.shape
        hh = h.reshape(B, N, self.h, D // self.h)
        attn = torch.einsum("bnhd,hd->bnh", hh, self.q) * self.scale
        attn = attn.masked_fill(mask[..., None] < 0.5, torch.finfo(attn.dtype).min)
        attn = attn.softmax(dim=1)
        out = torch.einsum("bnh,bnhd->bhd", attn, hh)
        return out.reshape(B, D)


class SpectrumTower(nn.Module):
    def __init__(self, g2d_dim, emb_dim=128, out_dim=128, dropout=0.1, width=1.0):
        super().__init__()
        self.ir = SpecEncoder(emb_dim, dropout, width=width)
        self.raman = SpecEncoder(emb_dim, dropout, width=width)
        # The common-mode predictor mu^S(G),sigma^S(G) is the SOLE whitening at test (single query),
        # and the discriminative signal is the tiny residual off a ~99% common mode -> it must
        # predict well. So: richer graph summary (mean + attention pool over atoms) and a 2-layer
        # MLP head, instead of mean-pool + single Linear.
        self.node_pool = NodeAttnPool(g2d_dim)
        gin = 2 * g2d_dim
        self.stat_ir = nn.Sequential(nn.Linear(gin, 2 * emb_dim), nn.SiLU(),
                                     nn.Linear(2 * emb_dim, 2 * emb_dim))
        self.stat_raman = nn.Sequential(nn.Linear(gin, 2 * emb_dim), nn.SiLU(),
                                        nn.Linear(2 * emb_dim, 2 * emb_dim))
        self.proj_ir = nn.Sequential(nn.Linear(emb_dim, out_dim), nn.SiLU(),
                                     nn.Dropout(dropout), nn.Linear(out_dim, out_dim))
        self.proj_raman = nn.Sequential(nn.Linear(emb_dim, out_dim), nn.SiLU(),
                                        nn.Dropout(dropout), nn.Linear(out_dim, out_dim))

    def _cond_whiten(self, phi, stat, conf_mask, proj, w_sd=1.0):
        """Return BOTH whitened views so train and test can use the SAME (learned) path:
          z_learned : (phi - mu^S(G)) / sigma^S(G)  -- used for scoring at train AND test
          z_emp     : (phi - empirical group mean/std) -- auxiliary bootstrap (train only),
                      breaks the initial collapse and teaches the encoder good features
          aux       : distillation MSE tying learned stats -> empirical (single-query honest)
        Using the learned path for the actual score removes the train/test mismatch that
        otherwise re-collapses the K test embeddings and pins test accuracy at random."""
        cm = conf_mask[:, :, None]                          # (B,K,1)
        K = cm.sum(1).clamp(min=1)                           # (B,1)
        mu_emp = (phi * cm).sum(1) / K                       # (B,emb)
        var_emp = ((phi - mu_emp[:, None]) ** 2 * cm).sum(1) / K
        sd_emp = torch.sqrt(var_emp + 1e-4)                  # (B,emb)
        mu_l, logsd_l = stat.chunk(2, dim=-1)
        # Bound the exponent so exp() cannot overflow to inf and hand back a nan gradient. phi is
        # LayerNorm'd (affine-free) so the distillation target log(sd_emp) is O(1); +-8 is far
        # outside anything legitimate and only bites while the stat head is still wild early on,
        # which is exactly when it used to blow up.
        sd_l = torch.exp(logsd_l.clamp(-8.0, 8.0)) + 1e-4
        # The two distillation targets are weighted separately because they are not equally
        # useful, and the sigma one may be actively harmful. Measured on a trained checkpoint:
        # swapping in the TRUE sigma while keeping the predicted mu makes accuracy WORSE (0.488 ->
        # 0.416), because sd_l has co-adapted to absorb part of mu_l's error. Forcing sd_l toward
        # sd_emp fights that compensation -- which is also why this term plateaus instead of
        # converging. w_sd < 1 lets the model keep the compensation.
        aux = (F.mse_loss(mu_l, mu_emp.detach())
               + w_sd * F.mse_loss(logsd_l, torch.log(sd_emp + 1e-4).detach()))
        z_learned = proj((phi - mu_l[:, None]) / sd_l[:, None])
        z_emp = proj((phi - mu_emp[:, None]) / sd_emp[:, None])
        return z_learned, z_emp, aux

    def whiten_parts(self, ir, raman, g_graph, atom_mask, conf_mask):
        """Expose the pieces of the conditional whitening so a diagnostic can MIX them.

        The honest path predicts both mu and sigma from the graph; the oracle uses the episode's
        empirical values for both. Swapping them one at a time says which of the two the accuracy
        gap is actually paying for -- and the two have very different fixes. mu is a molecule-level
        quantity, so more (molecule, spectrum) pairs can teach it. sigma is the within-episode
        spread, which depends on WHICH K conformers are present and is therefore not a function of
        the graph at all; no amount of single-conformer data can supply it.
        """
        gmean = (g_graph * atom_mask[..., None]).sum(1) / atom_mask.sum(1, keepdim=True).clamp(min=1)
        gvec = torch.cat([gmean, self.node_pool(g_graph, atom_mask)], dim=-1)
        out = {}
        for name, phi, stat, proj in (("ir", self.ir(ir), self.stat_ir(gvec), self.proj_ir),
                                      ("raman", self.raman(raman), self.stat_raman(gvec),
                                       self.proj_raman)):
            cm = conf_mask[:, :, None]
            K = cm.sum(1).clamp(min=1)
            mu_e = (phi * cm).sum(1) / K
            sd_e = torch.sqrt(((phi - mu_e[:, None]) ** 2 * cm).sum(1) / K + 1e-4)
            mu_l, logsd_l = stat.chunk(2, dim=-1)
            sd_l = torch.exp(logsd_l.clamp(-8.0, 8.0)) + 1e-4
            out[name] = dict(phi=phi, mu_l=mu_l, sd_l=sd_l, mu_e=mu_e, sd_e=sd_e, proj=proj)
        return out

    def forward(self, ir, raman, g_graph, atom_mask, conf_mask, w_sd=1.0):
        # ir/raman: (B,K,W). g_graph: (B,N,d) -> mean + attention pool over atoms.
        gmean = (g_graph * atom_mask[..., None]).sum(1) / atom_mask.sum(1, keepdim=True).clamp(min=1)
        gvec = torch.cat([gmean, self.node_pool(g_graph, atom_mask)], dim=-1)
        phi_ir = self.ir(ir)                                # (B,K,emb)
        phi_ra = self.raman(raman)
        zl_ir, ze_ir, a_ir = self._cond_whiten(phi_ir, self.stat_ir(gvec), conf_mask,
                                              self.proj_ir, w_sd)
        zl_ra, ze_ra, a_ra = self._cond_whiten(phi_ra, self.stat_raman(gvec), conf_mask,
                                              self.proj_raman, w_sd)
        learned = {"ir": zl_ir, "raman": zl_ra}
        emp = {"ir": ze_ir, "raman": ze_ra}
        return learned, emp, a_ir + a_ra
