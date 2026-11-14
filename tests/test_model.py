import json
from dataclasses import replace

import pytest

from bcap.core import Board, CostModel, Instance, Vessel, evaluate, violations
from bcap.generator import generate, sha256_text
from bcap.heuristics import alns, fcfs
from bcap.mip import solve_mip
from helpers import ROOT, brute_force, tiny

GOOD = {0: (0, 0, 1), 1: (1, 0, 2), 2: (0, 4, 1)}


def test_duration_uses_interference_exponent():
    inst = tiny()
    v0, v1, v2 = inst.vessels
    assert [inst.duration(v0, q) for q in (1, 2)] == [4, 3]
    assert [inst.duration(v1, q) for q in (1, 2)] == [6, 4]
    assert [inst.duration(v2, q) for q in (1, 2)] == [3, 2]
    assert inst.duration(Vessel(9, 0, 0, 100, 8, 1, 4, 0, 1), 4) == 3   # 8 / 4**0.9 = 2.3


def test_compatible_berths_by_length():
    inst = tiny()
    assert inst.compatible(inst.vessels[0]) == [0, 1]
    assert inst.compatible(inst.vessels[1]) == [1]
    assert inst.compatible(replace(inst.vessels[0], length=200)) == [0, 1]


def test_evaluate_hand_computed():
    k = evaluate(tiny(), GOOD)
    # v0: on time. v1: 0-4, on time. v2: waits 3 h (weight 3), ends 7, 3 h late (weight 3, x3).
    assert k["cost_wait"] == 9 and k["cost_late"] == 27 and k["cost_berth"] == 0
    assert k["cost"] == 36 and k["wait_hours"] == 3 and k["late_hours"] == 3
    assert k["late_vessels"] == 1 and k["makespan"] == 7
    assert k["berth_occupancy_pct"] == round(100 * 11 / 14, 1)
    assert k["crane_utilisation_pct"] == round(100 * 15 / 21, 1)


def test_berth_distance_cost():
    sched = dict(GOOD)
    sched[2] = (1, 4, 1)
    assert evaluate(tiny(), sched)["cost_berth"] == 2


def test_feasible_schedule_has_no_violations():
    assert violations(tiny(), GOOD) == []


@pytest.mark.parametrize("change, word", [
    ({2: (0, 3, 1)}, "double-booked"),
    ({2: (0, 0, 1)}, "before arrival"),
    ({1: (0, 0, 2)}, "too short"),
    ({1: (1, 0, 3)}, "outside"),
    ({0: (0, 0, 2), 2: (0, 3, 2)}, "crane capacity"),
    ({2: (0, 7, 1)}, "horizon"),
    ({2: (0, 6, 1)}, None),
])
def test_violations_are_detected(change, word):
    sched = {**GOOD, **change}
    found = violations(tiny(), sched)
    if word is None:
        assert found == []
    else:
        assert any(word in f for f in found), found


def test_violations_missing_vessel_and_replan_time():
    inst = tiny()
    assert violations(inst, {0: GOOD[0], 1: GOOD[1]})
    assert any("re-planning" in f for f in violations(inst, GOOD, earliest=2))
    assert violations(inst, GOOD, earliest=2, frozen={0, 1}) == []


def test_crane_capacity_can_vary_by_hour():
    inst = tiny()
    low = replace(inst, cranes=(3, 3, 2, 3, 3, 3, 3, 3, 3))
    assert violations(inst, GOOD) == []
    assert any("hour 2" in f for f in violations(low, GOOD))


def test_cost_model_equals_evaluate_and_blocks_early_starts():
    inst = tiny()
    cm = CostModel(inst)
    assert cm.total(GOOD) == evaluate(inst, GOOD)["cost"]
    c = cm.start_costs(inst.vessels[2], 0, 1)
    assert c[0] == float("inf") and c[1] == 0 and c[2] == 3 + 9
    assert c[6] < float("inf") and c[7] == float("inf")          # 3 h job must end by hour 9


def test_cost_model_stability_penalty():
    inst = tiny()
    cm = CostModel(inst, baseline=GOOD, c_shift=2, c_move=5, frozen={0}, earliest=2)
    v0, v1, v2 = inst.vessels
    assert cm.start_costs(v2, 0, 1)[4] == CostModel(inst).start_costs(v2, 0, 1)[4]
    assert cm.start_costs(v2, 0, 1)[6] - CostModel(inst).start_costs(v2, 0, 1)[6] == 4
    assert cm.start_costs(v2, 0, 1)[2] - CostModel(inst).start_costs(v2, 0, 1)[2] == 4   # earlier costs too
    assert cm.start_costs(v2, 1, 1)[4] - CostModel(inst).start_costs(v2, 1, 1)[4] == 5
    assert cm.start_costs(v2, 0, 1)[1] == float("inf")           # before the re-planning time
    frozen_costs = cm.start_costs(v0, 0, 1)
    assert frozen_costs[0] == 0 and sum(c < float("inf") for c in frozen_costs) == 1
    assert all(c == float("inf") for c in cm.start_costs(v0, 0, 2))


def test_board_place_remove_and_feasible_starts():
    inst = tiny()
    board = Board(inst)
    v0, v1, v2 = inst.vessels
    board.place(v1, 1, 0, 2)
    board.place(v0, 0, 0, 1)
    ok = board.feasible_starts(v2, 0, 1)
    assert list(ok) == [False, False, False, False, True, True, True]
    assert list(board.feasible_starts(v2, 0, 2)) == [False] * 4 + [True] * 4
    board.remove(v0)
    assert list(board.feasible_starts(v2, 0, 1)) == [True] * 7
    assert list(board.feasible_starts(v2, 0, 2)) == [False] * 4 + [True] * 4   # cranes held by v1
    assert board.sched == {1: (1, 0, 2)}


def test_fcfs_serves_in_arrival_order_and_is_feasible():
    inst = tiny()
    sched = fcfs(inst)
    assert violations(inst, sched) == []
    assert sched[0] == (0, 0, 2)          # first arrival takes the fastest option
    assert sched[1] == (1, 0, 1)          # only one crane left
    assert sched[2][1] >= 3


def test_mip_matches_brute_force():
    inst = tiny()
    cost, _ = brute_force(inst)
    res = solve_mip(inst, time_limit=30)
    assert res["optimal"] and violations(inst, res["schedule"]) == []
    assert res["cost"] == cost == evaluate(inst, res["schedule"])["cost"]
    assert abs(res["bound"] - cost) < 1e-6


def test_mip_respects_varying_crane_capacity():
    inst = replace(tiny(), cranes=(1, 1, 3, 3, 3, 3, 3, 3, 3))
    cost, _ = brute_force(inst)
    res = solve_mip(inst, time_limit=30)
    assert violations(inst, res["schedule"]) == [] and res["cost"] == cost


def test_alns_reaches_optimum_on_tiny_and_is_deterministic():
    inst = tiny()
    cost, _ = brute_force(inst)
    start = fcfs(inst)
    s1, c1 = alns(inst, start, seed=3, iters=300)
    s2, c2 = alns(inst, start, seed=3, iters=300)
    assert violations(inst, s1) == [] and c1 == cost == evaluate(inst, s1)["cost"]
    assert (s1, c1) == (s2, c2)


def test_solver_ordering_on_generated_instance():
    inst = generate(6, 11, "small")
    base = fcfs(inst)
    heur, hc = alns(inst, base, seed=0, iters=400)
    exact = solve_mip(inst, time_limit=60)
    assert violations(inst, heur) == [] and violations(inst, exact["schedule"]) == []
    assert exact["optimal"]
    assert exact["cost"] <= hc <= evaluate(inst, base)["cost"]
    assert hc == evaluate(inst, heur)["cost"]


def test_alns_never_moves_frozen_vessels():
    inst = generate(6, 11, "small")
    base = fcfs(inst)
    cm = CostModel(inst, baseline=base, frozen={0, 1, 2})
    sched, _ = alns(inst, base, cm, seed=1, iters=200)
    assert all(sched[i] == base[i] for i in (0, 1, 2))


def test_generator_properties_and_reproducibility():
    a, b = generate(10, 4, "small"), generate(10, 4, "small")
    assert a == b and a != generate(10, 5, "small")
    assert len(a.cranes) == a.horizon and a.horizon % 12 == 0
    arrivals = [v.arrival for v in a.vessels]
    assert arrivals == sorted(arrivals)
    for v in a.vessels:
        assert a.compatible(v) and v.pref_berth in a.compatible(v)
        assert 1 <= v.qmin <= v.qmax <= 4 and v.due > v.arrival and v.weight in (1, 2, 3)
        assert v.due >= v.arrival + a.duration(v, v.qmax)
    assert violations(a, fcfs(a)) == []


def test_committed_instances_match_manifest_and_generator():
    folder = ROOT / "data" / "instances"
    manifest = json.loads((folder / "SHA256SUMS.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "results" / "config.json").read_text(encoding="utf-8"))
    assert len(manifest) == sum(len(g["sizes"]) for g in config["groups"]) * len(config["instance_seeds"])
    for name, digest in manifest.items():
        text = (folder / f"{name}.json").read_text(encoding="utf-8")
        assert sha256_text(text) == digest
        inst = Instance.from_json(text)
        terminal, n, seed = name.split("_")
        assert inst == generate(int(n[1:]), int(seed[1:]), terminal, config["load_factor"])


def test_greedy_insertion_takes_the_cheapest_option():
    from bcap.heuristics import _insert_in_order
    inst = tiny()
    cm = CostModel(inst)
    v0 = inst.vessels[0]
    board = Board(inst)
    best = board.options(v0, cm)[0]
    assert _insert_in_order(board, [v0], cm) and board.sched[0] == best[2:] == (0, 0, 2)
    priced = Board(inst)                                     # crane price 1: 1 crane x 4 h beats 2 x 3 h
    assert _insert_in_order(priced, [v0], cm, price=1.0) and priced.sched[0] == (0, 0, 1)


def test_alns_never_offers_frozen_vessels_for_removal(monkeypatch):
    import bcap.heuristics as h
    inst = generate(6, 11, "small")
    base = fcfs(inst)
    frozen = {0, 1, 2}
    seen = set()

    def spy(op):
        def wrapped(board, movable, k, rng, cm, ideal):
            seen.update(v.id for v in movable)
            return op(board, movable, k, rng, cm, ideal)
        return wrapped

    monkeypatch.setattr(h, "DESTROY", tuple(spy(op) for op in h.DESTROY))
    h.alns(inst, base, CostModel(inst, baseline=base, frozen=frozen), seed=1, iters=50)
    assert seen == {v.id for v in inst.vessels} - frozen
