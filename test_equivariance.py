#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Correctness test: the final K x K score must be SO(3)-invariant (doc 3.9.3).

The bottleneck is stochastic, so equivariance is a distributional property -> we fix the RNG
seed on both forward passes and require the scores to match. Rotating every conformer of a group
by the SAME random R must leave the score matrix unchanged. Also checks the IB loss invariance.
"""

import numpy as np
import torch
from functools import partial
from torch.utils.data import DataLoader

from confmatch.graph import precompute_all
from confmatch.data import EpisodeDataset, collate
from confmatch.model import ConfMatch


def rand_R():
    q = np.random.randn(4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return torch.tensor([
        [1 - 2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1 - 2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1 - 2*(x*x+y*y)],
    ], dtype=torch.float32)


def main(h5="geom_qm9s_30000.h5", graphs_path="confmatch_graphs.pkl"):
    torch.manual_seed(0); np.random.seed(0)
    graphs = precompute_all(h5, graphs_path)
    ds = EpisodeDataset(h5, graphs, "test", augment=False)
    dl = DataLoader(ds, 6, shuffle=False, collate_fn=partial(collate, k_fourier=3), num_workers=0)
    batch = next(iter(dl))
    model = ConfMatch(F_dim=64, n_painn=3)
    model.eval()

    R = rand_R()
    b2 = dict(batch)
    b2["coords"] = torch.einsum("bknc,cd->bknd", batch["coords"], R.T)

    torch.manual_seed(123); s1, ib1, _ = model(batch)
    torch.manual_seed(123); s2, ib2, _ = model(b2)

    valid = batch["conf_mask"][:, None, :] * batch["conf_mask"][:, :, None]
    diff = ((s1 - s2).abs() * valid).max().item()
    rel = diff / (s1.abs() * valid).max().clamp(min=1e-6).item()
    print(f"max |score(RC) - score(C)|  = {diff:.3e}")
    print(f"relative                    = {rel:.3e}")
    print(f"IB loss diff                = {abs(ib1.item()-ib2.item()):.3e}")
    ok = diff < 1e-3
    print("EQUIVARIANCE:", "PASS ✓" if ok else "FAIL ✗")

    # sanity: the bottleneck noise must actually be there. This only means anything in TRAIN mode
    # -- eval() takes the posterior mean, so two eval draws are identical by construction and this
    # check silently passed on any model at all.
    model.train()
    torch.manual_seed(1); s3, _, _ = model(batch)
    torch.manual_seed(2); s4, _, _ = model(batch)
    noise = ((s3 - s4).abs() * valid).max().item()
    model.eval()
    print(f"noise sanity (train mode, should be >0): {noise:.3e}",
          "PASS ✓" if noise > 0 else "FAIL ✗")
    return ok and noise > 0


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3])
