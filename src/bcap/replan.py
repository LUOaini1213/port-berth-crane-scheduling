"""Disruption re-planning: late vessel or crane breakdown, with a stability penalty."""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

import numpy as np

from .core import Board, CostModel, Instance
from .heuristics import alns
from .mip import solve_mip


@dataclass(frozen=True)
class Disruption:
    kind: str            # "delay" or "breakdown"
    t0: int              # hour at which the disruption becomes known
    vessel: int = -1     # delayed vessel id (delay only)
    hours: int = 0       # delay length, or breakdown length
    cranes_lost: int = 0


def random_disruption(inst: Instance, baseline: dict, kind: str, seed: int) -> Disruption:
    rng = random.Random(seed)
    if kind == "delay":
        v = inst.vessels[int(rng.random() * len(inst.vessels))]
        return Disruption("delay", max(0, v.arrival - 4), v.id, 4 + int(rng.random() * 9))
    makespan = max(s + inst.duration(v, baseline[v.id][2])
                   for v in inst.vessels for s in [baseline[v.id][1]])
    t0 = makespan // 4 + int(rng.random() * max(1, makespan // 4))
    return Disruption("breakdown", t0, hours=12 + int(rng.random() * 13), cranes_lost=1)


def apply_disruption(inst: Instance, baseline: dict, d: Disruption) -> tuple:
    """Return (disrupted instance, frozen vessel ids, hours where the crane loss was clamped).

    Vessels that started before t0 are frozen: they keep berth, start and cranes.
    If a breakdown would leave fewer cranes than the frozen vessels already hold,
    capacity is clamped to that committed level (counted in the third value).
    """
    frozen = frozenset(vid for vid, (b, s, q) in baseline.items() if s < d.t0)
    out = inst.with_horizon(inst.horizon + 24 + d.hours)
    clamped = 0
    if d.kind == "delay":
        if d.vessel in frozen:
            raise ValueError("delayed vessel has already started")
        vs = tuple(replace(v, arrival=v.arrival + d.hours) if v.id == d.vessel else v
                   for v in out.vessels)
        out = replace(out, vessels=vs)
    elif d.kind == "breakdown":
        held = np.zeros(out.horizon, dtype=int)
        for v in inst.vessels:
            if v.id in frozen:
                b, s, q = baseline[v.id]
                held[s:s + inst.duration(v, q)] += q
        cranes = list(out.cranes)
        for t in range(d.t0, min(out.horizon, d.t0 + d.hours)):
            want = cranes[t] - d.cranes_lost
            if want < held[t]:
                clamped += 1
            cranes[t] = max(want, int(held[t]))
        out = replace(out, cranes=tuple(cranes))
    else:
        raise ValueError(d.kind)
    return out, frozen, clamped


def right_shift(inst: Instance, baseline: dict, frozen, t0: int) -> dict:
    """Repair without re-optimising: same berth, cranes and order; push starts later as needed."""
    vmap = {v.id: v for v in inst.vessels}
    board = Board(inst)
    for vid in frozen:
        board.place(vmap[vid], *baseline[vid])
    rest = sorted((vid for vid in baseline if vid not in frozen),
                  key=lambda vid: (baseline[vid][1], vid))
    for vid in rest:
        v = vmap[vid]
        b, s0, q = baseline[vid]
        ok = board.feasible_starts(v, b, q)
        ok[:max(s0, v.arrival, t0)] = False
        if not ok.any():
            raise ValueError(f"right-shift: no slot for vessel {vid}")
        board.place(v, b, int(np.argmax(ok)), q)
    return board.sched


def stability(baseline: dict, sched: dict, frozen=()) -> dict:
    moved = [vid for vid in sched if vid not in frozen]
    return {
        "shift_hours": int(sum(abs(sched[v][1] - baseline[v][1]) for v in moved)),
        "berth_changes": int(sum(sched[v][0] != baseline[v][0] for v in moved)),
    }


def replan(inst: Instance, baseline: dict, frozen, t0: int, c_shift: float, c_move: float,
           method: str = "mip", seed: int = 0, time_limit: float = 60.0, iters: int = 6000) -> dict:
    """Re-optimise the non-frozen vessels: operational cost + stability penalty."""
    cm = CostModel(inst, baseline, c_shift, c_move, frozen, earliest=t0)
    if method == "mip":
        res = solve_mip(inst, cm, time_limit)
        return {"schedule": res["schedule"], "objective": res["cost"], "optimal": res["optimal"]}
    start = right_shift(inst, baseline, frozen, t0)
    sched, obj = alns(inst, start, cm, seed=seed, iters=iters)
    return {"schedule": sched, "objective": obj, "optimal": False}
