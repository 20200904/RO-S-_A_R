"""Scripted peg-in-hole insertion: settle -> approach -> align -> insert -> hold -> retract.

All targets are for the peg-tip site. The planner's belief of the hole position is an
input (`hole_xy_belief`); Day-2 policy-error injectors (P1/P2) perturb it or the speed.
"""
from __future__ import annotations

import numpy as np

from sim.controller import CartesianPlan, Segment


def make_plan(task_cfg: dict, tip_start: np.ndarray, hole_xy_belief, insert_time_scale: float = 1.0) -> CartesianPlan:
    ph = task_cfg["phases"]
    h = task_cfg["hole"]
    top = h["top_z"]
    bottom = top - h["depth"]
    xy = np.asarray(hole_xy_belief, float)
    p_above = np.array([xy[0], xy[1], top + ph["approach_height"]])
    p_align = np.array([xy[0], xy[1], top + ph["align_height"]])
    p_in = np.array([xy[0], xy[1], bottom - ph["insert_overshoot"]])
    t = 0.0
    segs = []

    def add(name, dur, p0, p1, profile="minjerk"):
        nonlocal t
        segs.append(Segment(name, t, t + dur, np.asarray(p0, float), np.asarray(p1, float), profile))
        t += dur

    tip_start = np.asarray(tip_start, float)
    add("settle", ph["settle"], tip_start, tip_start)
    add("approach", ph["approach"], tip_start, p_above)
    add("align", ph["align"], p_above, p_align)
    add("insert", ph["insert"] * insert_time_scale, p_align, p_in, "linear")
    add("hold", ph["hold"], p_in, p_in)
    add("retract", ph["retract"], p_in, p_above)
    return CartesianPlan(segs)


PHASES = ["settle", "approach", "align", "insert", "hold", "retract"]
