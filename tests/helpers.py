"""Hand-made instances and a brute-force oracle used by the tests."""
from itertools import product
from pathlib import Path

from bcap.core import CostModel, Instance, Vessel, violations

ROOT = Path(__file__).resolve().parents[1]


def tiny(horizon: int = 9) -> Instance:
    vessels = (
        Vessel(0, 0, 4, 150, 4, 1, 2, 0, 1),
        Vessel(1, 0, 5, 250, 6, 1, 2, 1, 2),
        Vessel(2, 1, 4, 150, 3, 1, 2, 0, 3),
    )
    return Instance("tiny", horizon, (200, 300), (3,) * horizon, vessels)


def brute_force(inst: Instance, cm: CostModel | None = None, earliest: int = 0, frozen=()):
    """Enumerate every assignment; return (best cost, best schedule)."""
    cm = cm or CostModel(inst)
    choices = []
    for v in inst.vessels:
        opts = []
        for b in inst.compatible(v):
            for q in range(v.qmin, v.qmax + 1):
                c = cm.start_costs(v, b, q)
                opts += [(b, s, q) for s in range(inst.horizon) if c[s] < float("inf")]
        choices.append(opts)
    best = (float("inf"), None)
    for combo in product(*choices):
        sched = {v.id: a for v, a in zip(inst.vessels, combo)}
        cost = cm.total(sched)
        if cost < best[0] and not violations(inst, sched, earliest, frozen):
            best = (cost, sched)
    return best
