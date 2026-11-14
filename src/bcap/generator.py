"""Documented random instance generator (synthetic data, not real port data).

Only `random.Random.random()` is used so that instances are reproducible.

Vessel classes (probability; length m; workload crane-hours; cranes min-max; weight):
  feeder  0.5   U{100..190}  U{6..14}    1-2   1
  medium  0.3   U{200..290}  U{15..30}   1-3   2
  large   0.2   U{300..390}  U{30..54}   2-4   3
Inter-arrival times: exponential, mean = mean workload / (cranes * load), rounded to hours.
Due time: arrival + ceil(slack * fastest handling time), slack ~ U[1.3, 2.0].
Preferred berth: uniform over the berths long enough for the vessel.
Horizon: FCFS makespan + 12 h, rounded up to a multiple of 12 h.
"""
from __future__ import annotations

import hashlib
import math
import random

from .core import Instance, Vessel
from .heuristics import fcfs

CLASSES = (
    # name, prob, length lo/hi, workload lo/hi, qmin, qmax, weight
    ("feeder", 0.5, 100, 190, 6, 14, 1, 2, 1),
    ("medium", 0.3, 200, 290, 15, 30, 1, 3, 2),
    ("large", 0.2, 300, 390, 30, 54, 2, 4, 3),
)
MEAN_WORKLOAD = sum(c[1] * (c[4] + c[5]) / 2 for c in CLASSES)

TERMINALS = {
    "small": {"berth_lengths": (200, 300, 400), "cranes": 5},
    "large": {"berth_lengths": (200, 300, 400, 400), "cranes": 7},
}


def _randint(rng, lo, hi):
    return lo + int(rng.random() * (hi - lo + 1))


def generate(n: int, seed: int, terminal: str = "small", load: float = 0.8) -> Instance:
    rng = random.Random(seed)
    spec = TERMINALS[terminal]
    lengths, cranes = spec["berth_lengths"], spec["cranes"]
    mean_gap = MEAN_WORKLOAD / (cranes * load)
    probe = Instance("probe", 1, lengths, (cranes,), ())
    vessels, t = [], 0.0
    for i in range(n):
        u, acc = rng.random(), 0.0
        for _, prob, l0, l1, w0, w1, qmin, qmax, weight in CLASSES:
            acc += prob
            if u < acc:
                break
        t += -math.log(1.0 - rng.random()) * mean_gap
        arrival = int(round(t))
        length = _randint(rng, l0, l1)
        workload = _randint(rng, w0, w1)
        slack = 1.3 + 0.7 * rng.random()
        compat = [b for b, L in enumerate(lengths) if length <= L]
        pref = compat[int(rng.random() * len(compat))]
        v = Vessel(i, arrival, 0, length, workload, qmin, qmax, pref, weight)
        due = arrival + int(math.ceil(slack * probe.duration(v, qmax)))
        vessels.append(Vessel(i, arrival, due, length, workload, qmin, qmax, pref, weight))
    name = f"{terminal}_n{n:02d}_s{seed}"
    big = sum(probe.duration(v, v.qmin) for v in vessels) + max(v.arrival for v in vessels) + 1
    draft = Instance(name, big, lengths, (cranes,) * big, tuple(vessels))
    sched = fcfs(draft)
    makespan = max(s + draft.duration(v, sched[v.id][2])
                   for v in vessels for s in [sched[v.id][1]])
    horizon = 12 * int(math.ceil((makespan + 12) / 12))
    return draft.with_horizon(horizon)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
