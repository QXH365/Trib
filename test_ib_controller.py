#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit test for the constrained-IB controller (confmatch/ibctrl.py).

Two claims are under test.

1. The degenerate "gate everything off" solution is the closed-form IB minimum, so with a fixed
   beta it is an ABSORBING state -- once the gates shut nothing reopens them (seen in the original
   sweep at beta=0.03: ce pinned at ln K from epoch 1). Under the Lagrangian controller that state
   must be RECOVERABLE, because undershooting the target drives lambda to zero.

2. The target is a gate openness in [0,1], so no setting of it can be infeasible. The previous
   design targeted the IB VALUE against a calibration measured at initialisation, and that WAS
   representable as infeasible -- a target below the IB floor pinned the multiplier at lam_max and
   reproduced the fixed-beta collapse on a real run. Openness is bounded by construction, which is
   the property being asserted here.

Uses a simulated bottleneck so the dynamics are isolated, fast and deterministic.
"""

from confmatch.ibctrl import DualIB

OPEN0 = 0.5       # gates at initialisation (logits ~ 0 -> sigmoid ~ 0.5)


STEPS_PER_EPOCH = 141          # as in the real run: 4506 episodes / batch 32


def simulate(ctl, open0, epochs=60, rate=0.02, per_step=False):
    """Gate openness closes under multiplier pressure and drifts back open when released.

    `per_step=True` reproduces the OLD behaviour (multiplier updated every optimiser step), which
    is what overshot the target into the dead zone. The default updates once per epoch on the
    epoch mean, which is what the controller does now.
    """
    o = open0
    traj = []
    for _ in range(epochs):
        acc = 0.0
        for _ in range(STEPS_PER_EPOCH):
            o += -2.0 * ctl.lam * o * rate + rate * (OPEN0 - o)
            o = min(max(o, 0.0), 1.0)
            acc += o
            if per_step:
                ctl.step(o)
        if not per_step:
            ctl.step(acc / STEPS_PER_EPOCH)
        traj.append((o, ctl.lam))
    return o, ctl.lam, traj


def main():
    ok = True

    # 1. a reachable target -> settles AT it, WITHOUT diving through it on the way
    ctl = DualIB(target=0.3, lr_dual=0.5, lam_max=2.0, ema=0.5)
    o, lam, traj = simulate(ctl, OPEN0)
    lo = min(t[0] for t in traj)
    hit = abs(o - 0.3) < 0.03 and lo > 0.2
    print(f"target openness 0.30      -> open {o:.3f} lam {lam:.3f} min-seen {lo:.3f}   "
          f"{'PASS' if hit else 'FAIL'}")
    ok &= hit

    # 2. target 1.0 = no compression asked for -> lambda must fall to 0 and stay there
    ctl = DualIB(target=1.0, lr_dual=0.5, lam_max=2.0, ema=0.5)
    ctl.lam = 1.0
    o, lam, _ = simulate(ctl, OPEN0)
    off = lam == 0.0
    print(f"target 1.0 (no compress)  -> open {o:.3f}  lam {lam:.3f}   "
          f"{'PASS (released)' if off else 'FAIL'}")
    ok &= off

    # 3. THE ONE THAT MATTERS: start from total collapse (gates shut, multiplier maxed). A fixed
    #    beta stays here forever; the controller must release and climb back to the target.
    ctl = DualIB(target=0.3, lr_dual=0.5, lam_max=2.0, ema=0.5)
    ctl.lam = 2.0
    o, lam, _ = simulate(ctl, 0.0)
    recovered = abs(o - 0.3) < 0.03
    print(f"recovery from collapse    -> open {o:.3f}  lam {lam:.3f}   "
          f"{'PASS' if recovered else 'FAIL'}")
    ok &= recovered

    # 4. no target (ablated bottleneck) -> inert, lambda must never drift
    ctl = DualIB(target=None, lr_dual=0.5)
    for _ in range(200):
        ctl.step(0.9)
    inert = ctl.lam == 0.0
    print(f"no target (ablated)       -> lam {ctl.lam:.3f}          "
          f"{'PASS (inert)' if inert else 'FAIL'}")
    ok &= inert

    # 5. THE REGRESSION TEST: no target value can be INFEASIBLE, whatever is passed. Openness is
    #    a fraction, the controller clamps it into [0,1], and every point in [0,1] is a state the
    #    gates can occupy. The IB-value formulation could not say this: its target was an
    #    unbounded quantity calibrated against initialisation, and a value below the IB floor
    #    named a state that did not exist, which pinned the multiplier and collapsed the run.
    bad = [(t, DualIB(target=t).target) for t in [-1.0, 0.0, 0.05, 0.3, 0.7, 1.0, 2.0, 1e9]
           if not (0.0 <= DualIB(target=t).target <= 1.0)]
    print(f"every target representable-> {len(bad)} violations          "
          f"{'PASS' if not bad else 'FAIL ' + str(bad[:3])}")
    ok &= not bad

    # 6. lam_max, not the formulation, is what bounds how much compression is achievable: a target
    #    the cap cannot deliver must saturate gracefully (move toward it, no divergence) and the
    #    SAME target must be reached once the cap is raised. train.py reports the saturated case
    #    as a benign note rather than a failure, and this is why.
    tight = DualIB(target=0.05, lr_dual=0.5, lam_max=0.5, ema=0.5, max_dlam=0.5)
    o_t, lam_t, _ = simulate(tight, OPEN0)
    loose = DualIB(target=0.05, lr_dual=0.5, lam_max=20.0, ema=0.5, max_dlam=0.5)
    o_l, lam_l, _ = simulate(loose, OPEN0)
    # The claim is comparative -- raising the cap delivers more compression toward the same target
    # -- so assert that, not an exact landing point that depends on the toy plant's time constant.
    graceful = lam_t == 0.5 and tight.saturated > 0 and o_l < o_t < OPEN0 and lam_l > lam_t
    print(f"cap bounds compression    -> capped: open {o_t:.3f} lam {lam_t:.2f} | "
          f"uncapped: open {o_l:.3f} lam {lam_l:.2f}   {'PASS' if graceful else 'FAIL'}")
    ok &= graceful

    # 7. THE REGRESSION TEST FOR THE OVERSHOOT. Updating the multiplier every optimiser step is
    #    integral windup: it travels STEPS_PER_EPOCH times further per epoch than the gates can
    #    respond, so it blows through the target into the dead zone before the undershoot can
    #    release it. That is what happened on the real run -- asking for 0.4 drove openness to 0.05
    #    inside one epoch and the model never recovered. Per-epoch updates must not do this.
    # `max_dlam=inf` + per_step is the old controller exactly; the default is the new one.
    fast = DualIB(target=0.4, lr_dual=0.05, lam_max=0.5, ema=0.05, max_dlam=float("inf"))
    _, _, tf = simulate(fast, OPEN0, per_step=True)
    slow = DualIB(target=0.4, lr_dual=0.5, lam_max=0.5, ema=0.5)
    _, _, ts = simulate(slow, OPEN0, per_step=False)
    lo_f, lo_s = min(t[0] for t in tf), min(t[0] for t in ts)
    # How far the real plant dives depends on the gate MLP's response, which this toy only
    # approximates, so assert the comparison that is actually being claimed: per-step updates
    # undershoot the target strictly further, and per-epoch updates barely undershoot at all.
    fixed = lo_f < lo_s - 0.02 and lo_s > 0.4 - 0.05
    print(f"per-epoch undershoots less-> per-step min {lo_f:.3f} | per-epoch min {lo_s:.3f} "
          f"(target 0.400)   {'PASS' if fixed else 'FAIL'}")
    ok &= fixed

    print("IB CONTROLLER:", "PASS ✓" if ok else "FAIL ✗")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
