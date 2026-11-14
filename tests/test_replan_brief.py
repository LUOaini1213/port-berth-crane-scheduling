from dataclasses import replace

import pytest

from bcap.brief import PLAN_HEADER, check_brief, fill, kpi_values, plan_lines, template_brief
from bcap.core import CostModel, evaluate, violations
from bcap.replan import (Disruption, apply_disruption, random_disruption, replan, right_shift,
                         stability)
from helpers import brute_force, tiny

BASE = {0: (0, 0, 1), 1: (1, 0, 2), 2: (0, 4, 1)}


def big():
    return tiny(horizon=14)


def test_delay_moves_arrival_and_freezes_started_vessels():
    inst = big()
    d = Disruption("delay", t0=1, vessel=2, hours=5)
    dinst, frozen, clamped = apply_disruption(inst, BASE, d)
    assert frozen == {0, 1} and clamped == 0
    assert dinst.vessels[2].arrival == 6 and dinst.vessels[0].arrival == 0
    assert dinst.horizon == 14 + 24 + 5 == len(dinst.cranes)
    with pytest.raises(ValueError):
        apply_disruption(inst, BASE, Disruption("delay", t0=1, vessel=0, hours=2))
    with pytest.raises(ValueError):
        apply_disruption(inst, BASE, Disruption("storm", t0=1))


def test_breakdown_reduces_cranes_only_in_window_and_clamps():
    inst = big()
    dinst, frozen, clamped = apply_disruption(inst, BASE, Disruption("breakdown", 2, hours=4, cranes_lost=1))
    assert frozen == {0, 1} and clamped == 2            # hours 2-3: frozen vessels hold all 3 cranes
    assert dinst.cranes[:8] == (3, 3, 3, 3, 2, 2, 3, 3)
    dinst2, _, clamped2 = apply_disruption(inst, BASE, Disruption("breakdown", 4, hours=3, cranes_lost=2))
    assert clamped2 == 0 and dinst2.cranes[3:8] == (3, 1, 1, 1, 3)


def test_right_shift_keeps_berth_cranes_and_never_starts_earlier():
    inst = big()
    d = Disruption("delay", t0=0, vessel=0, hours=3)
    dinst, frozen, _ = apply_disruption(inst, BASE, d)
    rs = right_shift(dinst, BASE, frozen, d.t0)
    assert violations(dinst, rs, d.t0, frozen) == []
    assert rs == {0: (0, 3, 1), 1: (1, 0, 2), 2: (0, 7, 1)}
    assert stability(BASE, rs, frozen) == {"shift_hours": 6, "berth_changes": 0}


def test_right_shift_waits_for_cranes_after_breakdown():
    inst = big()
    d = Disruption("breakdown", 4, hours=3, cranes_lost=3)
    dinst, frozen, _ = apply_disruption(inst, BASE, d)
    rs = right_shift(dinst, BASE, frozen, d.t0)
    assert rs[2] == (0, 7, 1) and rs[0] == BASE[0] and rs[1] == BASE[1]


def test_stability_ignores_frozen_and_counts_berth_changes():
    new = {0: (1, 2, 1), 1: (1, 0, 2), 2: (1, 6, 1)}
    assert stability(BASE, new) == {"shift_hours": 4, "berth_changes": 2}
    assert stability(BASE, new, frozen={0}) == {"shift_hours": 2, "berth_changes": 1}


@pytest.mark.parametrize("c_shift", [0, 2])
def test_replan_mip_is_optimal_for_penalised_objective(c_shift):
    inst = tiny(horizon=9)
    d = Disruption("delay", t0=0, vessel=0, hours=2)
    frozen = frozenset()
    dinst = replace(inst, vessels=tuple(replace(v, arrival=2) if v.id == 0 else v for v in inst.vessels))
    cm = CostModel(dinst, BASE, c_shift, 4 * c_shift, frozen, earliest=d.t0)
    best, _ = brute_force(dinst, cm, d.t0, frozen)
    out = replan(dinst, BASE, frozen, d.t0, c_shift, 4 * c_shift, "mip")
    assert out["optimal"] and out["objective"] == best
    assert violations(dinst, out["schedule"], d.t0, frozen) == []
    heur = replan(dinst, BASE, frozen, d.t0, c_shift, 4 * c_shift, "alns", seed=0, iters=300)
    assert heur["objective"] == best


def test_replan_respects_frozen_and_replan_time_and_beats_right_shift():
    inst = big()
    d = Disruption("breakdown", 2, hours=6, cranes_lost=1)
    dinst, frozen, _ = apply_disruption(inst, BASE, d)
    rs = right_shift(dinst, BASE, frozen, d.t0)
    cm = CostModel(dinst, BASE, 1, 4, frozen, earliest=d.t0)
    for method in ("mip", "alns"):
        out = replan(dinst, BASE, frozen, d.t0, 1, 4, method, seed=0, iters=200)
        sched = out["schedule"]
        assert all(sched[i] == BASE[i] for i in frozen)
        assert all(sched[i][1] >= d.t0 for i in sched if i not in frozen)
        assert violations(dinst, sched, d.t0, frozen) == []
        assert out["objective"] <= cm.total(rs) + 1e-9
        assert abs(out["objective"] - cm.total(sched)) < 1e-9


def test_higher_stability_penalty_does_not_increase_shift():
    inst = big()
    d = Disruption("delay", t0=0, vessel=1, hours=4)
    dinst, frozen, _ = apply_disruption(inst, {0: (0, 0, 1), 1: (1, 1, 2), 2: (1, 5, 2)}, d)
    base = {0: (0, 0, 1), 1: (1, 1, 2), 2: (1, 5, 2)}
    free = replan(dinst, base, frozen, d.t0, 0, 0, "mip")["schedule"]
    sticky = replan(dinst, base, frozen, d.t0, 50, 200, "mip")["schedule"]
    assert evaluate(dinst, free)["cost"] <= evaluate(dinst, sticky)["cost"]
    assert stability(base, sticky, frozen)["berth_changes"] == 0
    assert stability(base, sticky, frozen)["shift_hours"] <= stability(base, free, frozen)["shift_hours"] + 0


def test_random_disruption_is_reproducible_and_in_range():
    inst = big()
    for seed in range(20):
        d = random_disruption(inst, BASE, "delay", seed)
        assert d == random_disruption(inst, BASE, "delay", seed)
        v = inst.vessels[d.vessel]
        assert 4 <= d.hours <= 12 and d.t0 == max(0, v.arrival - 4)
        b = random_disruption(inst, BASE, "breakdown", seed)
        assert 12 <= b.hours <= 24 and b.cranes_lost == 1 and 1 <= b.t0 < 7
        apply_disruption(inst, BASE, d)


# ------------------------------------------------------------------ shift brief
def test_template_brief_is_consistent_and_complete():
    inst = tiny()
    text = template_brief(inst, BASE)
    assert check_brief(text, inst, BASE) == []
    assert "3 vessels on 2 berths" in text and "finishes at hour 7" in text
    assert "V02 | berth 1 | start h4 | end h7 | 1 crane" in text.splitlines()
    assert "V01 | berth 2 | start h0 | end h4 | 2 cranes" in text.splitlines()
    assert plan_lines(inst, BASE)[0].startswith("V00")
    assert kpi_values(inst, BASE)["cost"] == "36"


@pytest.mark.parametrize("old, new", [
    ("wait 3 hours", "wait 5 hours"),
    ("cost is 36", "cost is 35"),
    ("start h4 | end h7", "start h4 | end h8"),
    ("V02 | berth 1", "V02 | berth 2"),
    ("| 2 cranes", "| 1 crane"),
    ("V00 | berth 1 | start h0 | end h4 | 1 crane\n", ""),
    (PLAN_HEADER, "Plan"),
    ("V02 |", "V07 |"),
])
def test_check_brief_catches_wrong_numbers(old, new):
    inst = tiny()
    text = template_brief(inst, BASE)
    assert old in text
    assert check_brief(text.replace(old, new), inst, BASE) != []


def test_check_brief_rejects_other_schedule():
    inst = tiny()
    other = {0: (0, 0, 1), 1: (1, 0, 2), 2: (0, 5, 1)}
    assert check_brief(template_brief(inst, BASE), inst, other) != []


def test_fill_rejects_digits_and_unknown_fields():
    inst = tiny()
    assert "waits 3 hours" in fill("The fleet waits {wait_hours} hours.", inst, BASE)
    for bad in ("The fleet waits 3 hours.", "Cost {costs}.", "Cost {cost.", "Cost {}"):
        with pytest.raises(ValueError):
            fill(bad, inst, BASE)


def _llm_script():
    import importlib.util
    from helpers import ROOT
    spec = importlib.util.spec_from_file_location("llm_brief", ROOT / "scripts" / "llm_brief.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_llm_brief_path_with_fake_model_retries_then_falls_back():
    mod = _llm_script()
    inst = tiny()
    replies = {0: "Vessels wait 3 hours.", 1: "Vessels wait {wait_hours} hours at cost {cost}."}
    ok = mod.brief_row(inst, BASE, lambda i, s, seed: replies[seed])
    assert [a["accepted"] for a in ok["attempts"]] == [False, True] and not ok["fell_back"]
    assert ok["final_check_errors"] == [] and "wait 3 hours at cost 36." in ok["final_text"]
    bad = mod.brief_row(inst, BASE, lambda i, s, seed: "Cost {costs}.")
    assert bad["fell_back"] and bad["final_text"] == template_brief(inst, BASE)
    first = mod.brief_row(inst, BASE, lambda i, s, seed: "Makespan {makespan} h.")
    summary = mod.summarise("fake", [ok, bad, first])
    assert (summary["accepted_first_try"], summary["accepted_after_retry"], summary["fell_back"],
            summary["final_check_passed"]) == (1, 1, 1, 3)


LATE_V2 = {0: (0, 0, 1), 1: (1, 0, 2), 2: (0, 6, 1)}       # V2 could start at hour 4 but is planned at 6


def test_right_shift_never_moves_a_vessel_earlier_than_planned():
    d = Disruption("delay", t0=0, vessel=1, hours=1)
    dinst, frozen, _ = apply_disruption(big(), LATE_V2, d)
    rs = right_shift(dinst, LATE_V2, frozen, d.t0)
    assert rs == {0: (0, 0, 1), 1: (1, 1, 2), 2: (0, 6, 1)}


@pytest.mark.parametrize("method", ["mip", "alns"])
def test_replan_never_starts_before_the_replanning_time(method):
    inst = big()
    out = replan(inst, LATE_V2, {0, 1}, 5, 0, 0, method, seed=0, iters=200)
    assert out["schedule"][2][1] >= 5
    assert violations(inst, out["schedule"], 5, {0, 1}) == []


def test_check_brief_rejects_an_extra_vessel_line():
    inst = tiny()
    text = template_brief(inst, BASE) + "V09 | berth 1 | start h0 | end h4 | 1 crane\n"
    assert check_brief(text, inst, BASE) == ["vessel 9 is not in the schedule"]
