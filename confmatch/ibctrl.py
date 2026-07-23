#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Constrained-IB controller (replaces the fixed beta).

Why the fixed beta had to go. The closed-form IB objective is MINIMISED by shutting every gate:
with all lambda -> 0 the type-0 term tends to -0.5*log(m) and the type-1 term to -1.5*log(m)
(m = atoms per molecule), so IB has a finite, strongly negative optimum at "discard all geometry".
Adding beta*IB to the CE therefore creates a cliff: below some beta the compression term is
harmless, above it the IB optimum outbids the CE and the model falls into the degenerate solution
and never comes back (the gates are shut, so no gradient reopens them). The original sweep shows
exactly this -- beta=0.01 trains to 0.32, beta=0.03 sits at ln(K) with ib pinned at its floor.

So compression is expressed as a CONSTRAINT rather than a penalty:

    minimise  CE       subject to   (gate openness) <= target

with the multiplier solved by dual ascent,  lam <- clamp(lam + lr*(open - target), 0, lam_max).
Too many gates open raises lam; overshooting into the degenerate region drives lam back to zero
and releases the pressure that caused it. The collapse stops being an optimum of the objective.

WHAT THE CONSTRAINT IS ON. An earlier version constrained the IB VALUE, calibrated against the
IB measured at initialisation. Two things were wrong with that, both visible in real runs:

  * The IB value is not a stable scale. It mixes gate state with feature magnitude through its
    ||B||^2 term, so it drifts on its own as the encoder trains -- observed climbing from -0.08
    to +1.05 over a run with lam identically zero. Targeting it means chasing a moving quantity.
  * The IB at initialisation is not where training goes. Within the first epoch the model drives
    the gates shut by itself (the distillation term dominates early), sending IB to its floor
    before climbing back, so a target placed relative to the initial value is arbitrary. It was
    also easy to place BELOW the floor, which made the constraint infeasible: the multiplier
    ratcheted to lam_max and stayed, reproducing exactly the large-fixed-beta collapse.

Mean gate openness has none of these problems: it is bounded in [0,1] by construction (so an
infeasible target is unrepresentable and no calibration is needed at all), it is invariant to
feature scale, it reads directly as "keep this fraction of the channels", and being a mean over
millions of gate values it is far less noisy than the IB estimate, which removes the multiplier
chattering the IB-targeted version showed.

The loss itself is unchanged: the model still minimises the doc's closed-form IB. Only the
quantity that decides the multiplier has changed.
"""


class DualIB:
    """One Lagrange multiplier for one bottleneck. Updated ONCE PER EPOCH, not per step.

    `target` is a mean gate openness in [0,1]; None leaves the controller inert (lam stays put),
    which is how an ablated bottleneck is handled.

    ON THE UPDATE RATE. The multiplier used to be updated every optimiser step, which is integral
    windup waiting to happen: with ~141 steps per epoch, lam could travel 141*lr_dual*error within
    a single epoch, i.e. two orders of magnitude faster than the gates it is steering actually
    respond. The observed failure was exactly that -- asking for openness 0.4 drove the gates
    straight past it to 0.05 inside epoch 0, and by the time the undershoot released lam back to
    zero the model was at chance CE with no gradient left to reopen anything. The end-of-epoch lam
    printed as 0.0000 the whole time, hiding the excursion.

    Note this makes the earlier claim precise: releasing lam on undershoot stops the collapse from
    being an EQUILIBRIUM of the objective, but says nothing about the TRANSIENT. A controller
    faster than its plant reaches the dead state anyway. Hence: one update per epoch, on the epoch
    mean, with a cap on how far lam may move in a single update.
    """

    def __init__(self, target=None, lr_dual=0.5, lam_init=0.0, lam_max=0.5, ema=0.5,
                 max_dlam=0.05):
        self.target = None if target is None else min(max(float(target), 0.0), 1.0)
        self.lr_dual = lr_dual
        self.lam = lam_init
        self.lam_max = lam_max
        self.ema = ema
        self.max_dlam = max_dlam      # cap on |change| per update, the anti-windup rate limit
        self.open_avg = None
        self.saturated = 0            # consecutive updates pinned at lam_max

    def step(self, openness):
        """Observe the epoch's mean gate openness, update the multiplier, return the new lam."""
        o = float(openness)
        self.open_avg = o if self.open_avg is None else (1 - self.ema) * self.open_avg + self.ema * o
        if self.target is not None:
            # more gates open than asked for -> raise lam. Fewer -> release, floor at 0.
            d = self.lr_dual * (self.open_avg - self.target)
            d = min(max(d, -self.max_dlam), self.max_dlam)
            self.lam = min(max(self.lam + d, 0.0), self.lam_max)
            self.saturated = self.saturated + 1 if self.lam >= self.lam_max else 0
        return self.lam

    def state_dict(self):
        return {"target": self.target, "lam": self.lam, "open_avg": self.open_avg}

    def load_state_dict(self, d):
        self.target = d.get("target")
        self.lam = d.get("lam", 0.0)
        self.open_avg = d.get("open_avg")
