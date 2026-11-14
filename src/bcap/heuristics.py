"""First-come-first-served baseline and an ALNS metaheuristic."""
from __future__ import annotations

import math
import random

from .core import Board, CostModel, Instance


def fcfs(inst: Instance) -> dict:
    """Serve vessels in arrival order; each takes the (berth, cranes) that finishes earliest."""
    cm = CostModel(inst)
    board = Board(inst)
    for v in sorted(inst.vessels, key=lambda v: (v.arrival, v.id)):
        opts = board.options(v, cm)
        if not opts:
            raise ValueError(f"FCFS: no slot for vessel {v.id} within the horizon")
        _, _, b, s, q = min(opts, key=lambda o: (o[1], o[0], o[2], o[4]))
        board.place(v, b, s, q)
    return board.sched


# ---------------------------------------------------------------- destroy operators
def _d_random(board, movable, k, rng, cm, ideal):
    return rng.sample(movable, k)


def _d_worst(board, movable, k, rng, cm, ideal):
    def excess(v):
        b, s, q = board.sched[v.id]
        return cm.start_costs(v, b, q)[s] - ideal[v.id]
    ranked = sorted(movable, key=lambda v: (-excess(v), v.id))
    out = []
    while len(out) < k:
        out.append(ranked.pop(int(len(ranked) * rng.random() ** 3)))
    return out


def _d_related(board, movable, k, rng, cm, ideal):
    seed = rng.choice(movable)
    s0 = board.sched[seed.id][1]
    return sorted(movable, key=lambda v: (abs(board.sched[v.id][1] - s0), v.id))[:k]


# ---------------------------------------------------------------- repair operators
def _insert_in_order(board, order, cm, rng=None, bias=0, price=0.0):
    """Insert vessels one by one at their best option.

    price > 0 adds price * crane-hours to the ranking, so a vessel may accept a
    slightly worse slot of its own to leave cranes free for the others.
    """
    inst = board.inst
    for v in order:
        opts = board.options(v, cm)
        if not opts:
            return False
        if price:
            opts.sort(key=lambda o: (o[0] + price * o[4] * inst.duration(v, o[4]), o[1]))
        _, _, b, s, q = opts[int(len(opts) * rng.random() ** bias)] if bias else opts[0]
        board.place(v, b, s, q)
    return True


def _r_greedy_random(board, removed, rng, cm):
    order = list(removed)
    rng.shuffle(order)
    return _insert_in_order(board, order, cm)


def _r_greedy_priority(board, removed, rng, cm):
    return _insert_in_order(board, sorted(removed, key=lambda v: (-v.weight, v.arrival, v.id)), cm)


def _r_priced_random(board, removed, rng, cm):
    order = list(removed)
    rng.shuffle(order)
    return _insert_in_order(board, order, cm, price=rng.choice(CRANE_PRICES))


def _r_biased_random(board, removed, rng, cm):
    """Random order; each vessel takes a rank-biased random option, not always its best."""
    order = list(removed)
    rng.shuffle(order)
    return _insert_in_order(board, order, cm, rng, bias=3)


def _r_regret(board, removed, rng, cm):
    left = list(removed)
    while left:
        pick = None
        for v in left:
            opts = board.options(v, cm)
            if not opts:
                return False
            regret = opts[1][0] - opts[0][0] if len(opts) > 1 else 1e9
            if pick is None or regret > pick[0]:
                pick = (regret, v, opts[0])
        _, v, (_, _, b, s, q) = pick
        board.place(v, b, s, q)
        left.remove(v)
    return True


CRANE_PRICES = (0.01, 0.1, 0.3, 1.0)
DESTROY = (_d_random, _d_worst, _d_related)
REPAIR = (_r_greedy_random, _r_greedy_priority, _r_priced_random, _r_biased_random, _r_regret)


def _roulette(weights, rng):
    x = rng.random() * sum(weights)
    for i, w in enumerate(weights):
        x -= w
        if x <= 0:
            return i
    return len(weights) - 1


def alns(inst: Instance, init: dict, cm: CostModel | None = None, seed: int = 0,
         iters: int = 6000, max_remove: int = 6, start_temp: float = 0.05) -> tuple:
    """Adaptive large neighbourhood search with simulated-annealing acceptance.

    Returns (best schedule, best cost under `cm`). `init` must be feasible.
    Frozen vessels of the cost model are never moved.
    """
    rng = random.Random(seed)
    cm = cm or CostModel(inst)
    vmap = {v.id: v for v in inst.vessels}
    movable = [v for v in inst.vessels if v.id not in cm.frozen]
    board = Board(inst)
    for vid, (b, s, q) in init.items():
        board.place(vmap[vid], b, s, q)
    cur = cm.total(board.sched)
    best, best_cost = dict(board.sched), cur
    if not movable:
        return best, best_cost
    ideal = {v.id: min(float(cm.start_costs(v, b, q).min())
                       for b in inst.compatible(v) for q in range(v.qmin, v.qmax + 1))
             for v in movable}
    temp = start_temp * max(cur, 1.0) / math.log(2)
    cooling = (0.002) ** (1.0 / max(1, iters))
    wd, wr = [1.0] * len(DESTROY), [1.0] * len(REPAIR)
    sd, sr = [0.0] * len(DESTROY), [0.0] * len(REPAIR)
    nd, nr = [0] * len(DESTROY), [0] * len(REPAIR)
    kmax = min(len(movable), max_remove)
    for it in range(1, iters + 1):
        di, ri = _roulette(wd, rng), _roulette(wr, rng)
        k = rng.randint(1, kmax)
        trial = board.copy()
        removed = DESTROY[di](trial, movable, k, rng, cm, ideal)
        for v in removed:
            trial.remove(v)
        score = 0.0
        if REPAIR[ri](trial, removed, rng, cm):
            new = cm.total(trial.sched)
            if new < best_cost - 1e-9:
                best, best_cost, score = dict(trial.sched), new, 10.0
            elif new < cur - 1e-9:
                score = 5.0
            if new < cur - 1e-9 or rng.random() < math.exp(-(new - cur) / max(temp, 1e-9)):
                if score == 0.0 and new > cur + 1e-9:
                    score = 1.0
                board, cur = trial, new
        sd[di] += score
        sr[ri] += score
        nd[di] += 1
        nr[ri] += 1
        temp *= cooling
        if it % 50 == 0:
            for w, s_, n_ in ((wd, sd, nd), (wr, sr, nr)):
                for i in range(len(w)):
                    if n_[i]:
                        w[i] = max(0.1, 0.8 * w[i] + 0.2 * s_[i] / n_[i])
                    s_[i], n_[i] = 0.0, 0
    return best, best_cost
