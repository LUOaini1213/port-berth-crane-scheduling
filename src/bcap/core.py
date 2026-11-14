"""Instance, schedule, cost and feasibility for the discrete BAP + QCAP.

Time is in whole hours. A schedule maps vessel id -> (berth, start, cranes).
The crane count of a vessel is constant during its stay (time-invariant QCAP).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace

import numpy as np

INF = float("inf")


@dataclass(frozen=True)
class Vessel:
    id: int
    arrival: int      # expected time of arrival, hour index
    due: int          # requested departure, hour index
    length: int       # metres
    workload: int     # crane-hours needed with a single crane
    qmin: int
    qmax: int
    pref_berth: int   # berth closest to the vessel's yard blocks
    weight: int       # priority weight


@dataclass(frozen=True)
class Instance:
    name: str
    horizon: int
    berth_lengths: tuple
    cranes: tuple           # cranes available in each hour, len == horizon
    vessels: tuple
    c_wait: int = 1         # per weighted hour between arrival and berthing
    c_late: int = 3         # per weighted hour of departure after due time
    c_berth: int = 2        # per berth of distance from the preferred berth
    interference: float = 0.9

    def duration(self, v: Vessel, q: int) -> int:
        """Handling time in hours with q cranes (crane interference exponent)."""
        return int(math.ceil(v.workload / q ** self.interference - 1e-9))

    def compatible(self, v: Vessel) -> list:
        return [b for b, L in enumerate(self.berth_lengths) if v.length <= L]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @staticmethod
    def from_json(text: str) -> "Instance":
        d = json.loads(text)
        d["vessels"] = tuple(Vessel(**v) for v in d["vessels"])
        d["berth_lengths"] = tuple(d["berth_lengths"])
        d["cranes"] = tuple(d["cranes"])
        return Instance(**d)

    def with_horizon(self, horizon: int) -> "Instance":
        extra = horizon - self.horizon
        cranes = self.cranes + (self.cranes[-1],) * extra if extra > 0 else self.cranes[:horizon]
        return replace(self, horizon=horizon, cranes=cranes)


def vessel_cost(inst: Instance, v: Vessel, berth: int, start: int, q: int) -> dict:
    end = start + inst.duration(v, q)
    wait = start - v.arrival
    late = max(0, end - v.due)
    return {
        "wait": v.weight * inst.c_wait * wait,
        "late": v.weight * inst.c_late * late,
        "berth": inst.c_berth * abs(berth - v.pref_berth),
        "wait_h": wait,
        "late_h": late,
    }


def evaluate(inst: Instance, sched: dict) -> dict:
    """Operational cost and KPIs of a complete schedule."""
    tot = {"wait": 0, "late": 0, "berth": 0, "wait_h": 0, "late_h": 0}
    n_late = 0
    busy_berth_h = 0
    crane_h = 0
    makespan = 0
    for v in inst.vessels:
        b, s, q = sched[v.id]
        c = vessel_cost(inst, v, b, s, q)
        for k in tot:
            tot[k] += c[k]
        n_late += c["late_h"] > 0
        p = inst.duration(v, q)
        busy_berth_h += p
        crane_h += p * q
        makespan = max(makespan, s + p)
    span = max(1, makespan)
    return {
        "cost": tot["wait"] + tot["late"] + tot["berth"],
        "cost_wait": tot["wait"],
        "cost_late": tot["late"],
        "cost_berth": tot["berth"],
        "wait_hours": tot["wait_h"],
        "late_hours": tot["late_h"],
        "late_vessels": int(n_late),
        "makespan": makespan,
        "berth_occupancy_pct": round(100.0 * busy_berth_h / (span * len(inst.berth_lengths)), 1),
        "crane_utilisation_pct": round(100.0 * crane_h / max(1, sum(inst.cranes[:span])), 1),
    }


def violations(inst: Instance, sched: dict, earliest: int = 0, frozen=()) -> list:
    """Return a list of human-readable constraint violations (empty == feasible)."""
    out = []
    T = inst.horizon
    used = np.zeros(T, dtype=int)
    occ = np.zeros((len(inst.berth_lengths), T), dtype=int)
    if set(sched) != {v.id for v in inst.vessels}:
        return ["schedule does not cover exactly the instance vessels"]
    for v in inst.vessels:
        b, s, q = sched[v.id]
        if not (0 <= b < len(inst.berth_lengths)) or v.length > inst.berth_lengths[b]:
            out.append(f"vessel {v.id}: berth {b} too short or unknown")
            continue
        if not (v.qmin <= q <= v.qmax):
            out.append(f"vessel {v.id}: {q} cranes outside [{v.qmin},{v.qmax}]")
            continue
        e = s + inst.duration(v, q)
        if v.id not in frozen:
            if s < v.arrival:
                out.append(f"vessel {v.id}: starts before arrival")
            if s < earliest:
                out.append(f"vessel {v.id}: starts before re-planning time")
        if s < 0 or e > T:
            out.append(f"vessel {v.id}: outside planning horizon")
            continue
        used[s:e] += q
        occ[b, s:e] += 1
    if (occ > 1).any():
        b, t = np.argwhere(occ > 1)[0]
        out.append(f"berth {b} double-booked at hour {t}")
    over = used > np.asarray(inst.cranes)
    if over.any():
        out.append(f"crane capacity exceeded at hour {int(np.argmax(over))}")
    return out


class CostModel:
    """Start-time cost table shared by the MIP and the heuristics.

    With a baseline schedule it adds the stability penalty used in re-planning:
    c_shift per hour of start-time change plus c_move per berth change.
    Frozen vessels keep their baseline assignment; the others may not start
    before `earliest`.
    """

    def __init__(self, inst: Instance, baseline: dict | None = None, c_shift: float = 0.0,
                 c_move: float = 0.0, frozen=(), earliest: int = 0):
        self.inst = inst
        self.baseline = baseline
        self.c_shift = c_shift
        self.c_move = c_move
        self.frozen = frozenset(frozen)
        self.earliest = earliest
        self._cache = {}

    def start_costs(self, v: Vessel, b: int, q: int) -> np.ndarray:
        """Cost of starting v at berth b with q cranes at each hour (inf if not allowed)."""
        key = (v.id, b, q)
        if key in self._cache:
            return self._cache[key]
        inst = self.inst
        T = inst.horizon
        p = inst.duration(v, q)
        t = np.arange(T)
        cost = (v.weight * inst.c_wait * (t - v.arrival)
                + v.weight * inst.c_late * np.maximum(0, t + p - v.due)
                + inst.c_berth * abs(b - v.pref_berth)).astype(float)
        if self.baseline is not None:
            b0, s0, _ = self.baseline[v.id]
            cost += self.c_shift * np.abs(t - s0) + self.c_move * (b != b0)
        if v.id in self.frozen:
            keep = np.full(T, INF)
            b0, s0, q0 = self.baseline[v.id]
            if (b, q) == (b0, q0):
                keep[s0] = cost[s0]
            cost = keep
        else:
            cost[t < max(v.arrival, self.earliest)] = INF
            cost[t + p > T] = INF
        self._cache[key] = cost
        return cost

    def total(self, sched: dict) -> float:
        return float(sum(self.start_costs(v, sched[v.id][0], sched[v.id][2])[sched[v.id][1]]
                         for v in self.inst.vessels))


class Board:
    """Mutable berth/crane occupancy used by FCFS, right-shift repair and ALNS."""

    def __init__(self, inst: Instance):
        self.inst = inst
        T = inst.horizon
        self.busy = np.zeros((len(inst.berth_lengths), T), dtype=np.int64)
        self.free = np.asarray(inst.cranes, dtype=np.int64).copy()
        self.sched = {}

    def copy(self) -> "Board":
        o = Board.__new__(Board)
        o.inst = self.inst
        o.busy = self.busy.copy()
        o.free = self.free.copy()
        o.sched = dict(self.sched)
        return o

    def place(self, v: Vessel, b: int, s: int, q: int) -> None:
        e = s + self.inst.duration(v, q)
        self.busy[b, s:e] += 1
        self.free[s:e] -= q
        self.sched[v.id] = (b, s, q)

    def remove(self, v: Vessel) -> None:
        b, s, q = self.sched.pop(v.id)
        e = s + self.inst.duration(v, q)
        self.busy[b, s:e] -= 1
        self.free[s:e] += q

    def feasible_starts(self, v: Vessel, b: int, q: int) -> np.ndarray:
        """Boolean array over start hours 0..T-p: berth free and q cranes free throughout."""
        p = self.inst.duration(v, q)
        T = self.inst.horizon
        if p > T:
            return np.zeros(0, dtype=bool)
        cb = np.concatenate(([0], np.cumsum(self.busy[b])))
        cc = np.concatenate(([0], np.cumsum(self.free < q)))
        return ((cb[p:] - cb[:T - p + 1]) == 0) & ((cc[p:] - cc[:T - p + 1]) == 0)

    def options(self, v: Vessel, cm: CostModel) -> list:
        """Best start per (berth, cranes): sorted list of (cost, end, berth, start, cranes)."""
        out = []
        for b in self.inst.compatible(v):
            for q in range(v.qmin, v.qmax + 1):
                ok = self.feasible_starts(v, b, q)
                if not ok.any():
                    continue
                c = np.where(ok, cm.start_costs(v, b, q)[:len(ok)], INF)
                s = int(np.argmin(c))
                if c[s] < INF:
                    out.append((float(c[s]), s + self.inst.duration(v, q), b, s, q))
        out.sort()
        return out
