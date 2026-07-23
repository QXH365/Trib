#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ConfMatch: full model.

Conformer tower  : PaiNN -> EGIB (SO(3) bottleneck) -> invariant fragment readout
                             RHE  (S^1 torsion bottleneck) -> torsion readout
                   -> per-conformer geometry embedding T_k
Spectrum tower   : IR/Raman encoders + learned 2D-conditional whitening -> z_S per modality
Scoring          : within a group the K spectra x K conformers form a K x K matrix
                   score[q,k] = sum_m w_m * cos(z_S_m[q], head_m(T_k)) / tau
                   K-way cross-entropy (each spectrum picks its conformer) + beta * IB.

w_m is the learnable modality-sensitivity (doc 4.10), the robust modality-level version of the
(modality x DOF) matrix.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .painn import PaiNN
from .egib import EGIB
from .rhe import RHE
from .spectra import Graph2D, SpectrumTower, frag_pool


def group_whiten(x, conf_mask, prior=1.0, nu=1.0):
    """Whiten x:(B,K,D) across the K candidates of each episode.

    Legitimate at test time: the task hands over all K candidate GEOMETRIES; only the spectrum
    query is a single item. That asymmetry is the whole reason mu^S(G) has to be predicted on the
    spectrum side, and it does not apply here. EGIB already uses these same group statistics.

    Shrunk toward a prior scale for the same reason as egib.py: at K=2 the ML estimate makes the
    result identically +-1 per dimension, destroying amplitude.
    """
    c = conf_mask[:, :, None]
    K = c.sum(1).clamp(min=1)
    mu = (x * c).sum(1, keepdim=True) / K[:, None]
    var = (((x - mu) ** 2) * c).sum(1) / K
    var = (K * var + nu * prior) / (K + nu)
    return (x - mu) / torch.sqrt(var + 1e-5)[:, None]


def build_model(a):
    """Construct a ConfMatch from a train.py args namespace/dict (what checkpoints store under
    'args'), so every entry point reconstructs the *same* architecture as the run that trained it."""
    a = a if isinstance(a, dict) else vars(a)
    return ConfMatch(F_dim=a.get("Fdim", 128), n_painn=a.get("painn", 4),
                     g2d_dim=a.get("g2d_dim", 128), emb_dim=a.get("emb_dim", 128),
                     g2d_layers=a.get("g2d_layers", 3), spec_width=a.get("spec_width", 1.0),
                     whiten_score=a.get("whiten_score", False), learn_tau=a.get("learn_tau", False),
                     tau=a.get("tau", 0.1), dropout=a.get("dropout", 0.1),
                     sigma_noise=a.get("sigma", 0.5), shrink_nu=a.get("shrink_nu", 1.0), gate_floor=a.get("gate_floor", 0.02),
                     use_egib=not a.get("no_egib", False), use_rhe=not a.get("no_rhe", False))


def load_checkpoint(path, map_location="cpu"):
    """Load a train.py checkpoint: rebuild the architecture from its stored args, then the weights.
    Returns (model, ckpt)."""
    ck = torch.load(path, map_location=map_location)
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError(f"{path} is not a ConfMatch checkpoint (expected a dict with a 'model' key)")
    model = build_model(ck.get("args", {}))
    model.load_state_dict(ck["model"])
    return model, ck


class ConfMatch(nn.Module):
    def __init__(self, F_dim=128, g2d_dim=128, emb_dim=128, n_painn=4, cutoff=5.0,
                 k_fourier=3, tau=0.1, use_egib=True, use_rhe=True, sigma_noise=0.5,
                 dropout=0.1, shrink_nu=1.0, gate_floor=0.02, g2d_layers=3, spec_width=1.0,
                 whiten_score=False, learn_tau=False):
        super().__init__()
        self.use_egib = use_egib
        self.use_rhe = use_rhe
        self.whiten_score = whiten_score
        # Temperature. Fixed by default -- that is the configuration with a track record. With
        # --whiten_score the right value changes a lot (see the note in _score), so --learn_tau
        # makes it a parameter initialised from --tau.
        self.learn_tau = learn_tau
        if learn_tau:
            self.log_tau = nn.Parameter(torch.tensor(float(math.log(tau))))
        else:
            self.register_buffer("_tau", torch.tensor(float(tau)))

        self.g2d = Graph2D(g2d_dim, n_layers=g2d_layers)
        self.painn = PaiNN(F_dim, n_painn, cutoff=cutoff)
        self.egib = EGIB(F_dim, g2d_dim, sigma_noise=sigma_noise, shrink_nu=shrink_nu,
                         gate_floor=gate_floor)
        self.rhe = RHE(g2d_dim, k_fourier=k_fourier, emb_dim=emb_dim, sigma_noise=sigma_noise,
                       gate_floor=gate_floor)

        # invariant readout of atom features -> fragment/molecule geometry embedding
        self.atom_readout = nn.Sequential(nn.Linear(2 * F_dim, emb_dim), nn.SiLU(),
                                          nn.Dropout(dropout), nn.Linear(emb_dim, emb_dim))
        tor_dim = emb_dim if use_rhe else 0
        self.geom_head = nn.Sequential(nn.Linear(emb_dim + tor_dim, emb_dim), nn.SiLU(),
                                       nn.Dropout(dropout), nn.Linear(emb_dim, emb_dim))
        self.spec = SpectrumTower(g2d_dim, emb_dim=emb_dim, out_dim=emb_dim, dropout=dropout,
                                  width=spec_width)
        # per-modality MLP projection heads (SimCLR: non-linear projection > linear, esp. for weak
        # signal) mapping geometry embedding into each modality's contrastive space
        self.head_ir = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.head_raman = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.w_mod = nn.Parameter(torch.zeros(2))            # modality sensitivity (softmax)

    def encode_conformers(self, batch):
        z = batch["z"]; coords = batch["coords"]; am = batch["atom_mask"]
        B, K, N, _ = coords.shape
        # atom_mask = "this atom exists" (topology). geom_mask = "this atom's POSITION is visible".
        # They differ only under masked-fragment pretraining, where a rigid fragment is hidden from
        # the geometry while the 2D graph still knows it is there. Downstream they are equal, so
        # nothing changes for the fine-tuning path.
        gm = batch.get("geom_mask", am)
        h2d = self.g2d(z, batch["adj"], am)                  # (B,N,d) invariant, full topology
        hfrag_at, _ = frag_pool(h2d, batch["frag_id"], batch["frag_mask"], am)

        # PaiNN over all B*K conformers; masked atoms are absent from the distance graph
        zf = z[:, None].expand(B, K, N).reshape(B * K, N)
        cf = coords.reshape(B * K, N, 3)
        amf = gm[:, None].expand(B, K, N).reshape(B * K, N)
        s, v = self.painn(zf, cf, amf)
        s = s.reshape(B, K, N, -1)
        v = v.reshape(B, K, N, 3, -1)

        ib_atom = coords.new_zeros(())
        ib_tor = coords.new_zeros(())
        open_atom = coords.new_zeros(())
        open_tor = coords.new_zeros(())
        if self.use_egib:
            s_t, v_t, ib_e, aux = self.egib(s, v, h2d, hfrag_at, gm, batch["conf_mask"])
            ib_atom = ib_atom + ib_e
            open_atom = open_atom + aux["gate_open"]
        else:
            s_t, v_t = s, v * gm[:, None, :, None, None]

        # invariant atom readout: s and ||v|| (CG 1x1->0)
        vnorm = torch.linalg.norm(v_t, dim=3)                # (B,K,N,F) 0e
        inv = self.atom_readout(torch.cat([s_t, vnorm], dim=-1))  # (B,K,N,emb)
        amk = gm[:, None, :, None]
        geom = (inv * amk).sum(2) / gm.sum(1)[:, None, None].clamp(min=1)  # (B,K,emb)

        if self.use_rhe:
            tor_emb, ib_t, aux_t = self.rhe(coords, batch["torsions"], batch["tor_mask"],
                                            batch["mode_mask"], h2d, batch["conf_mask"])
            ib_tor = ib_tor + ib_t
            open_tor = open_tor + aux_t.get("gate_open", open_tor)
            geom = torch.cat([geom, tor_emb], dim=-1)
        T = self.geom_head(geom)                             # (B,K,emb)
        # s_t/v_t are exposed so pretraining can hang an equivariant head (e.g. denoising) on the
        # post-bottleneck features. A per-conformer objective that only sees T would train PaiNN
        # and leave EGIB's gates without gradient.
        return T, h2d, {"ib_atom": ib_atom, "ib_tor": ib_tor,
                        "open_atom": open_atom, "open_tor": open_tor,
                        "s_t": s_t, "v_t": v_t}

    def _score(self, z_s, T, conf_mask=None):
        """K x K score matrix from a spectrum-embedding dict and geometry embeddings T.

        The candidate embeddings are whitened across the K RIGHT HERE, after the projection head
        and immediately before the cosine. Placement is not incidental -- measured at init on a
        real batch:

            head_ir(T)                        mean pairwise cos 1.00000, spread 0.00000
            whiten T, then head_ir            mean pairwise cos 0.99999, spread 0.00000
            head_ir(T), then whiten           mean pairwise cos -0.38074, spread 0.61838

        i.e. whitening before the projection buys nothing, because the MLP re-injects a constant
        component that dominates after normalisation. That is the same mechanism by which
        atom_readout undoes EGIB's whitening five layers upstream (EGIB gets per-atom cos to
        -0.386; after atom_readout + pooling it is back to 0.9997). At tau=0.1 the un-whitened
        logit spread across k is ~9e-6, so log_softmax is uniform and CE sits at exactly ln K --
        which is what a frozen pretrained tower produced for five straight epochs.

        This is the geometry-side counterpart of what spectra.py already does for phi.
        """
        t_ir = self.head_ir(T)
        t_ra = self.head_raman(T)
        # OPT-IN (--whiten_score). It fixes a real defect -- measured at init, head_ir(T) has mean
        # pairwise cosine 1.00000 across the K candidates, so the logits are identical and CE is
        # pinned at ln K -- but turning it on ALONE makes training worse, not better: it takes the
        # cosine spread from 0.015 to 0.9, so at a fixed tau the softmax goes from near-uniform to
        # near-one-hot, and since the IB noise is the same size as the conformer signal (measured
        # SNR ~1) that near-one-hot pick is close to random. The CE gradient becomes large and
        # random while the IB gradient stays small and systematically closes the gates, so the
        # gates win: openness fell 0.52 -> 0.056 in four epochs and CE never left ln K. Pair it
        # with --beta 0 (and/or --learn_tau) if you want to explore it.
        if self.whiten_score and conf_mask is not None:
            t_ir = group_whiten(t_ir, conf_mask)
            t_ra = group_whiten(t_ra, conf_mask)
        t_ir = F.normalize(t_ir, dim=-1)
        t_ra = F.normalize(t_ra, dim=-1)
        s_ir = F.normalize(z_s["ir"], dim=-1)
        s_ra = F.normalize(z_s["raman"], dim=-1)
        sim_ir = torch.einsum("bqd,bkd->bqk", s_ir, t_ir)
        sim_ra = torch.einsum("bqd,bkd->bqk", s_ra, t_ra)
        w = torch.softmax(self.w_mod, dim=0)
        return (w[0] * sim_ir + w[1] * sim_ra) / self.tau()  # (B,Kq,Kk)

    def tau(self):
        # clamp the EXPONENT, never the result: exp(x).clamp(...) hands back a zero gradient at
        # the bound which exp's backward multiplies by its own overflowed derivative -> 0*inf = nan,
        # with a perfectly healthy forward value. Same trap as egib.py's shrinkage prior and
        # spectra.py's sd_l; this was the last instance in the repo.
        if not self.learn_tau:
            return self._tau
        return self.log_tau.clamp(math.log(0.02), math.log(2.0)).exp()

    def forward(self, batch):
        """Inference / eval: use the LEARNED-whitening score (train/test consistent)."""
        T, h2d, bn = self.encode_conformers(batch)
        z_learned, _, spec_aux = self.spec(batch["ir"], batch["raman"], h2d,
                                           batch["atom_mask"], batch["conf_mask"])
        return (self._score(z_learned, T, batch["conf_mask"]),
                bn["ib_atom"] + bn["ib_tor"], spec_aux)

    def _ce(self, score, cm):
        B, Kq, Kk = score.shape
        neg = torch.finfo(score.dtype).min
        score = score.masked_fill(cm[:, None, :].expand(B, Kq, Kk) < 0.5, neg)
        labels = torch.arange(Kk, device=score.device)[None, :].expand(B, Kq)
        logp = F.log_softmax(score, dim=-1)
        ce_all = -logp.gather(2, labels[..., None]).squeeze(-1)
        ce = (ce_all * cm).sum() / cm.sum().clamp(min=1)
        with torch.no_grad():
            acc = ((score.argmax(-1) == labels).float() * cm).sum() / cm.sum().clamp(min=1)
        return ce, acc

    def loss(self, batch, beta_atom=0.01, beta_tor=0.01, gamma=1.0, boot=0.5, w_sd=1.0):
        """beta_atom / beta_tor are separate multipliers because the two bottlenecks are separate
        constraints; train.py drives them with a dual-ascent controller rather than fixing them."""
        T, h2d, bn = self.encode_conformers(batch)
        z_learned, z_emp, spec_aux = self.spec(batch["ir"], batch["raman"], h2d,
                                               batch["atom_mask"], batch["conf_mask"], w_sd)
        cm = batch["conf_mask"]
        # MAIN: learned-whitening path (identical to test). BOOTSTRAP: empirical path (train only),
        # breaks the initial collapse and trains the encoders while learned stats catch up.
        ce_learned, acc = self._ce(self._score(z_learned, T, cm), cm)
        ce_emp, _ = self._ce(self._score(z_emp, T, cm), cm)
        total = (ce_learned + boot * ce_emp
                 + beta_atom * bn["ib_atom"] + beta_tor * bn["ib_tor"] + gamma * spec_aux)
        log = {"ce": ce_learned.detach(), "ce_emp": ce_emp.detach(),
               "ib": (bn["ib_atom"] + bn["ib_tor"]).detach(),
               "aux": spec_aux.detach(), "acc": acc.detach()}
        log.update({k: v.detach() for k, v in bn.items() if v.dim() == 0})
        return total, log
