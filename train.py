#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train / evaluate ConfMatch on the GEOM-QM9 IR+Raman conformer-retrieval task.

  python train.py --epochs 30 --batch 24
  python train.py --smoke                 # 2 quick steps to check everything runs
"""

import argparse
import math
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader

from confmatch.graph import precompute_all
from confmatch.data import EpisodeDataset, collate
from confmatch.model import build_model
from confmatch.ibctrl import DualIB


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n_corr = n_tot = 0
    by_k = {}
    for batch in loader:
        batch = move(batch, device)
        score, _, _ = model(batch)
        B, Kq, Kk = score.shape
        cm = batch["conf_mask"]
        neg = torch.finfo(score.dtype).min
        score = score.masked_fill(cm[:, None, :] < 0.5, neg)
        labels = torch.arange(Kk, device=device)[None, :].expand(B, Kq)
        pred = score.argmax(-1)
        ok = (pred == labels).float() * cm
        n_corr += ok.sum().item()
        n_tot += cm.sum().item()
        for b in range(B):
            k = int(cm[b].sum().item())
            c = (ok[b].sum().item(), cm[b].sum().item())
            by_k.setdefault(k, [0, 0])
            by_k[k][0] += c[0]; by_k[k][1] += c[1]
    acc = n_corr / max(n_tot, 1)
    return acc, by_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default="geom_qm9s_30000.h5")
    ap.add_argument("--graphs", default="confmatch_graphs.pkl")
    ap.add_argument("--test_frac", type=float, default=0.1,
                    help="fraction of SMILES held out for test (SMILES-level, hash-based)")
    ap.add_argument("--split_seed", type=int, default=0, help="seed for the SMILES-level split")
    ap.add_argument("--max_imag", type=int, default=None,
                    help="drop conformers with more than this many imaginary frequencies. "
                         "n_imag_ir/n_imag_raman are stored but were never read; a nonzero count "
                         "means a transition state or a failed optimisation. Try 0.")
    ap.add_argument("--use_h5_split", action="store_true",
                    help="use the split stored in the h5 (~76/24) instead of --test_frac")
    ap.add_argument("--seed", type=int, default=0, help="init / shuffling / augmentation seed")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    # --- IB weight ---
    # DEFAULT: a small fixed beta with a warmup. This is the configuration that actually trained
    # (0.3382 in the original sweep at beta=0.003); everything below is why it is the default.
    #
    # The IB gradient on a gate is one-directional -- d/dlam of -0.5*log(sum (1-lam)^2) is
    # +(1-lam)/A > 0, always pushing the gate shut. Nothing balances it except the CE gradient. But
    # for the first several epochs CE sits at ln K (the distillation term has to settle first), so
    # there IS no CE gradient, and ANY beta closes the gates unopposed. Once shut, CE can never
    # learn, so no gradient ever reopens them. Every collapse seen on this task -- fixed beta=0.03,
    # an infeasible IB-value target, and a per-step multiplier overshoot -- is this same mechanism.
    # The warmup is what prevents it: keep beta at 0 until the model has something to defend.
    ap.add_argument("--beta", type=float, default=0.003, help="IB weight (applied to both bottlenecks)")
    ap.add_argument("--beta_warmup", type=int, default=8, help="epochs to ramp beta 0 -> --beta")
    # OPT-IN: solve the multiplier from a target gate openness instead of fixing beta. Same warmup
    # applies. Left in because "keep this fraction of the channels" is a more interpretable knob
    # than beta, but it is not the default: it has no track record on this task and beta does.
    ap.add_argument("--keep_atom", type=float, default=None,
                    help="target mean gate openness for EGIB; overrides --beta for the atom term")
    ap.add_argument("--keep_tor", type=float, default=None,
                    help="target mean gate openness for RHE; overrides --beta for the torsion term")
    ap.add_argument("--lr_dual", type=float, default=0.5,
                    help="dual-ascent rate; the multiplier is updated ONCE PER EPOCH")
    ap.add_argument("--lam_max", type=float, default=0.5, help="cap on the IB multipliers")
    ap.add_argument("--max_dlam", type=float, default=0.05,
                    help="anti-windup: max change of an IB multiplier per epoch")
    ap.add_argument("--gate_floor", type=float, default=0.02,
                    help="minimum gate openness; keeps a gradient path so an overshoot is recoverable")
    ap.add_argument("--gamma", type=float, default=1.0, help="distillation (aux) weight")
    ap.add_argument("--w_sd", type=float, default=1.0,
                    help="weight of the SIGMA half of the distillation, relative to the mu "
                         "half. Measured: the learned sigma absorbs part of the learned mu's "
                         "error, and forcing it toward the empirical sigma fights that. "
                         "Try 0.1 or 0.")
    ap.add_argument("--boot", type=float, default=0.5, help="empirical-path bootstrap weight")
    ap.add_argument("--sigma", type=float, default=0.5, help="IB isotropic-noise scale")
    ap.add_argument("--shrink_nu", type=float, default=1.0,
                    help="pseudo-observations shrinking the K-sample whitening variance toward a "
                         "learned per-channel prior (0 = old un-shrunk ML estimate)")
    ap.add_argument("--lr_warmup", type=int, default=300, help="LR warmup steps")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--Fdim", type=int, default=128)
    ap.add_argument("--painn", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no_egib", action="store_true")
    ap.add_argument("--no_rhe", action="store_true")
    ap.add_argument("--whiten_score", action="store_true",
                    help="EXPERIMENTAL: whiten the candidate embeddings across the K before scoring. "
                         "Fixes a measured collinearity but destabilises training on its own -- see "
                         "the note in model._score. Try it with --beta 0 --learn_tau.")
    ap.add_argument("--learn_tau", action="store_true",
                    help="make the temperature a learned parameter initialised from --tau")
    # capacity (must match between pretrain_spec.py and train.py or the weights will not load)
    ap.add_argument("--g2d_dim", type=int, default=128)
    ap.add_argument("--emb_dim", type=int, default=128)
    ap.add_argument("--g2d_layers", type=int, default=3)
    ap.add_argument("--spec_width", type=float, default=1.0,
                    help="width multiplier for the 1D-CNN spectrum encoder")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=10, help="early-stop patience (epochs)")
    ap.add_argument("--save", default="confmatch_best.pt", help="checkpoint path for best test top1")
    ap.add_argument("--tag", default="", help="optional run tag prefixed to log lines")
    ap.add_argument("--init_from", default="",
                    help="pretrain_spec.py checkpoint to initialise the tower")
    ap.add_argument("--freeze_epochs", type=int, default=0,
                    help="keep the PRETRAINED tensors frozen for this many epochs (0 = never). "
                         "Freezes what the checkpoint lists under 'refit', not everything it "
                         "restored. Prefer 0 or 2 for a QM9S head: it was fitted against QM9's "
                         "equilibrium conformer, which is a deterministic function of G, so it has "
                         "learnt mu_mol + eta_eq(G) and only fine-tuning against mu_emp removes "
                         "that bias. Long freezes make it permanent.")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    print("device:", device)
    graphs = precompute_all(args.h5, args.graphs)

    split_kw = dict(test_frac=args.test_frac, split_seed=args.split_seed,
                    use_h5_split=args.use_h5_split, max_imag=args.max_imag)
    train_ds = EpisodeDataset(args.h5, graphs, "train", augment=True, **split_kw)
    test_ds = EpisodeDataset(args.h5, graphs, "test", augment=False, **split_kw)
    n_tr, n_te = len(train_ds), len(test_ds)
    src = "h5" if args.use_h5_split else f"hash(seed={args.split_seed})"
    print(f"episodes: train {n_tr}  test {n_te}  "
          f"({n_te/max(n_tr+n_te,1):.1%} held out, SMILES-level, split={src})")
    assert not (set(s for s, _ in train_ds.episodes) & set(s for s, _ in test_ds.episodes)), \
        "train/test SMILES overlap -- the split is not inductive"
    col = partial(collate, k_fourier=3)
    tl = DataLoader(train_ds, args.batch, shuffle=True, collate_fn=col,
                    num_workers=args.workers, drop_last=True)
    vl = DataLoader(test_ds, args.batch, shuffle=False, collate_fn=col, num_workers=args.workers)

    model = build_model(args).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"params: {n_par/1e6:.2f}M")

    frozen = []
    if args.init_from:
        ck = torch.load(args.init_from, map_location=device)
        tower = ck["tower"] if "tower" in ck else ck["model"]
        missing, unexpected = model.load_state_dict(tower, strict=False)
        loaded = [k for k in tower if k not in unexpected]
        if not loaded:
            raise ValueError(
                f"{args.init_from} restored NOTHING into this model. Every key was unexpected -- "
                f"almost always an architecture mismatch. Pass the same --g2d_dim/--emb_dim/"
                f"--g2d_layers/--spec_width/--Fdim/--painn the checkpoint was produced with.")
        print(f"init_from {args.init_from}: loaded {len(loaded)} tensors "
              f"({sum(tower[k].numel() for k in loaded)/1e6:.2f}M params), "
              f"{len(unexpected)} unexpected")
        print(f"  restored modules: {sorted({k.split('.')[0] for k in loaded})}")

        # A pretrained spectrum encoder is only meaningful on the wavenumber axis it was fitted
        # against: SpecEncoder is length-agnostic and its positional channels are linspace(0,1,W),
        # i.e. indexed rather than referenced to cm^-1. A checkpoint from a different grid loads
        # with no error at all and the positional channels then denote different wavenumbers, so
        # the state_dict shape check cannot catch it -- convs carry no length.
        grid = ck.get("wavenumber_cm1")
        if grid is not None:
            import h5py
            with h5py.File(args.h5, "r") as _h5:
                here = _h5["wavenumber_cm1"][:]
            # torch.load(map_location=device) puts it on the device; .cpu() before numpy
            g = grid.detach().cpu().numpy() if torch.is_tensor(grid) else np.asarray(grid)
            if g.shape != here.shape or not np.allclose(g, here, atol=1e-3):
                raise ValueError(
                    f"wavenumber grid mismatch: checkpoint was fitted on {len(g)} points "
                    f"[{g[0]:.1f},{g[-1]:.1f}], this dataset has {len(here)} points "
                    f"[{here[0]:.1f},{here[-1]:.1f}]. The spectrum encoder's positional channels "
                    f"are indexed, not wavenumber-referenced, so these weights mean something "
                    f"different here. Re-run prepare_qm9s.py against THIS dataset.")
            print(f"  wavenumber grid matches ({len(here)} points)")
        elif any(k.startswith("spec.") for k in loaded):
            print("  !! checkpoint records no wavenumber grid; if it was fitted on a different "
                  "axis the spectrum weights are silently wrong")

        # Freeze exactly the PARAMETERS that were pretrained, not the modules containing them, and
        # not everything that happened to load.
        #
        # Module granularity is wrong here: a checkpoint may legitimately carry only part of a
        # module (pretrain_spec.py refits spec.stat_* and spec.node_pool but NOT spec.proj_*, which
        # it never executes), and freezing the whole module would pin randomly-initialised weights
        # -- with --freeze_epochs 999 that leaves an untrained MLP sitting in front of the cosine
        # for the entire run.
        #
        # "everything that loaded" is wrong too, now that pretrain_spec.py ships the FULL downstream
        # state so that its mu head arrives with the phi it was fitted against. Freezing all of that
        # would pin the entire model. The checkpoint lists what it actually refitted under 'refit';
        # older tower-only checkpoints have no such key, and there `loaded` is the right set.
        if args.freeze_epochs > 0:
            refit = ck.get("refit")
            keep = (set(refit) & set(loaded)) if refit is not None else set(loaded)
            frozen = [p_ for n_, p_ in model.named_parameters() if n_ in keep]
            for p_ in frozen:
                p_.requires_grad_(False)
            print(f"frozen for {args.freeze_epochs} epoch(s): {len(frozen)} tensors "
                  f"({sum(p_.numel() for p_ in frozen)/1e6:.2f}M params)")
            if any(k.startswith("g2d.") for k in keep):
                print("  note: g2d is SHARED with EGIB and RHE, so freezing it also pins the 2D "
                      "features the conformer tower reads")
            if any(k.startswith("spec.stat_") for k in keep):
                # aux = ||mu_l - sg[mu_emp]||^2 + w_sd * ||log sd_l - sg[log sd_emp]||^2. Both
                # targets are detached, so with the stat heads frozen the term has no gradient path
                # at all -- it is a constant for the whole freeze, not a loss.
                print(f"  note: the stat heads are frozen, so the distillation term (gamma * aux) "
                      f"contributes NO gradient for {args.freeze_epochs} epoch(s); the aux number "
                      f"in the log is a constant until they unfreeze")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * max(len(tl), 1)
    warm = max(args.lr_warmup, 1)

    def lr_lambda(step):
        if step < warm:
            return step / warm                               # linear LR warmup
        p = (step - warm) / max(total_steps - warm, 1)
        return 0.5 * (1.0 + math.cos(math.pi * p))           # then cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # ---- IB constraint controllers ----
    # An ablated bottleneck has no gates to constrain, so its controller stays inert (target None)
    # rather than pushing a multiplier against a term that cannot respond.
    ctl_atom = DualIB(None if args.no_egib else args.keep_atom, args.lr_dual,
                      lam_max=args.lam_max, max_dlam=args.max_dlam)
    ctl_tor = DualIB(None if args.no_rhe else args.keep_tor, args.lr_dual,
                     lam_max=args.lam_max, max_dlam=args.max_dlam)
    use_ctl = ctl_atom.target is not None or ctl_tor.target is not None
    if use_ctl:
        fmt = lambda x: "off" if x is None else f"{x:.2f}"
        print(f"IB: gate-openness targets atom {fmt(ctl_atom.target)} tor {fmt(ctl_tor.target)} "
              f"(per-epoch, max_dlam {args.max_dlam}, lam_max {args.lam_max}), "
              f"warmup {args.beta_warmup} ep, gate_floor {args.gate_floor}")
    else:
        print(f"IB: fixed beta {args.beta} with {args.beta_warmup}-epoch warmup, "
              f"gate_floor {args.gate_floor}")

    if args.smoke:
        model.train()
        for i, batch in enumerate(tl):
            batch = move(batch, device)
            b = 0.0 if use_ctl else args.beta          # smoke runs past the warmup ramp
            loss, log = model.loss(batch, b, b, args.gamma, args.boot, args.w_sd)
            opt.zero_grad(); loss.backward(); opt.step()
            print(f"step {i}: loss {loss.item():.4f} ce {log['ce']:.4f} "
                  f"ib {log['ib_atom']:.3f}/{log['ib_tor']:.3f} "
                  f"open {log['open_atom']:.3f}/{log['open_tor']:.3f} "
                  f"beta {b:.4f} "
                  f"aux {log['aux']:.3f} acc {log['acc']:.3f}")
            if i >= 2:
                break
        acc, by_k = evaluate(model, vl, device)
        print("smoke test acc:", round(acc, 4))
        return

    tag = (args.tag + " | ") if args.tag else ""
    best, best_ep, no_improve, n_stuck = 0.0, -1, 0, 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        agg = {"ce": 0, "ib_a": 0, "ib_t": 0, "op_a": 0, "op_t": 0, "aux": 0, "acc": 0, "n": 0}
        n_bad = 0
        # The warmup applies to BOTH paths. It is not a tuning nicety: the IB gradient closes gates
        # unopposed while CE is still at chance, and shut gates are unrecoverable.
        if frozen and ep == args.freeze_epochs:
            for p_ in frozen:
                p_.requires_grad_(True)
            print(f"   pretrained modules unfrozen at epoch {ep}")
        warm = min(1.0, ep / max(args.beta_warmup, 1))
        beta_a = warm * (ctl_atom.lam if use_ctl else args.beta)
        beta_t = warm * (ctl_tor.lam if use_ctl else args.beta)
        for batch in tl:
            batch = move(batch, device)
            loss, log = model.loss(batch, beta_a, beta_t, args.gamma, args.boot, args.w_sd)
            opt.zero_grad(); loss.backward()
            # clip_grad_norm_ returns the pre-clip norm, which is non-finite iff some gradient is.
            # It does NOT protect against that: with a nan norm the clip coefficient is nan too and
            # every gradient becomes nan. So check it and drop the step -- a single poisoned
            # gradient otherwise turns all 2M parameters to nan and the run is dead from then on
            # (every reported number becomes nan one epoch later, with no clue as to the cause).
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                n_bad += 1
                if n_bad in (1, 10, 100):
                    bad = [k for k, v in log.items() if not torch.isfinite(v).all()]
                    print(f"   !! non-finite gradient at epoch {ep} (#{n_bad}); step dropped. "
                          f"non-finite loss terms: {bad if bad else 'none (gradient-only)'}")
                continue
            opt.step(); sched.step()
            agg["ce"] += log["ce"].item()
            agg["ib_a"] += log["ib_atom"].item(); agg["ib_t"] += log["ib_tor"].item()
            agg["op_a"] += log["open_atom"].item(); agg["op_t"] += log["open_tor"].item()
            agg["aux"] += log["aux"].item(); agg["acc"] += log["acc"].item(); agg["n"] += 1
        n = max(agg["n"], 1)
        # The multipliers move ONCE per epoch, on the epoch-mean openness. Stepping them per batch
        # let lam travel ~141x further per epoch than the gates could respond, which overshot the
        # target straight into the dead zone. lam_used is what the epoch actually ran with.
        lam_used = (beta_a, beta_t)
        if use_ctl:
            ctl_atom.step(agg["op_a"] / n); ctl_tor.step(agg["op_t"] / n)
        acc, by_k = evaluate(model, vl, device)
        if acc > best:
            best, best_ep, no_improve = acc, ep, 0
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "ib_atom": ctl_atom.state_dict(), "ib_tor": ctl_tor.state_dict(),
                        "epoch": ep, "test_top1": acc}, args.save)
        else:
            no_improve += 1
        rnd = np.mean([1.0 / k for k in by_k for _ in range(int(by_k[k][1]))]) if by_k else 0
        # Two different things can go wrong here and only one of them is fatal.
        #  - lambda at the cap: the requested compression is not being delivered. Benign -- the cap
        #    is doing its job; it only means --keep_* is tighter than this run reaches at this
        #    lam_max. CE is unaffected.
        #  - CE stuck at the K-way chance level: the gates are shut and the model has stopped
        #    learning. THIS is the collapse an infeasible target used to cause.
        ce_chance = np.mean([math.log(k) for k in by_k for _ in range(int(by_k[k][1]))]) if by_k else 0
        # Early epochs legitimately sit at chance while the distillation term settles (aux starts
        # ~17 and dominates), so only complain if it PERSISTS. The previous version fired on every
        # healthy warmup, which is worse than not warning at all.
        n_stuck = n_stuck + 1 if (ce_chance > 0 and agg["ce"] / n > 0.98 * ce_chance) else 0
        if n_stuck == 5:
            print(f"!! train ce has sat at the chance level {ce_chance:.3f} for 5 epochs -- the "
                  f"model is not learning. --keep_atom 1 --keep_tor 1 removes IB pressure "
                  f"entirely to isolate the cause.")
        for nm, ctl in ((("atom", ctl_atom), ("tor", ctl_tor)) if use_ctl else ()):
            if ctl.saturated >= 1:
                print(f"   note: {nm} lambda at cap ({ctl.lam_max}) for a full epoch -- the "
                      f"openness target is not being reached; raise --keep_{nm} or --lam_max")
        print(f"{tag}ep {ep:02d} | train ce {agg['ce']/n:.3f} "
              f"ib {agg['ib_a']/n:.3f}/{agg['ib_t']/n:.3f} "
              f"open {agg['op_a']/n:.3f}/{agg['op_t']/n:.3f} "
              f"beta {lam_used[0]:.4f}/{lam_used[1]:.4f} tau {model.tau().item():.3f} "
              f"aux {agg['aux']/n:.2f} acc {agg['acc']/n:.3f} | TEST top1 {acc:.4f} "
              f"(best {best:.4f}@{best_ep}) | rand~{rnd:.3f}"
              f"{f' | DROPPED {n_bad}' if n_bad else ''} | {time.time()-t0:.0f}s")
        bk = " ".join(f"K{k}:{v[0]/max(v[1],1):.2f}" for k, v in sorted(by_k.items()))
        print("   by-K:", bk)
        if no_improve >= args.patience:
            print(f"early stop: no test improvement for {args.patience} epochs "
                  f"(best {best:.4f}@{best_ep}, saved to {args.save})")
            break
    print(f"DONE best test top1 {best:.4f}@{best_ep} -> {args.save}")


if __name__ == "__main__":
    main()
