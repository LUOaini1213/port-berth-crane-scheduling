"""Regenerate data/instances and results/*.json. Usage: python scripts/run_experiments.py [stage ...]

Stages: instances, static, replan, brief (default: all four, in that order).
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scipy import stats  # noqa: E402

from bcap.brief import check_brief, template_brief  # noqa: E402
from bcap.core import CostModel, Instance, evaluate, violations  # noqa: E402
from bcap.generator import CLASSES, TERMINALS, generate, sha256_text  # noqa: E402
from bcap.heuristics import alns, fcfs  # noqa: E402
from bcap.mip import solve_mip  # noqa: E402
from bcap.replan import (apply_disruption, random_disruption, replan, right_shift,  # noqa: E402
                         stability)

CONFIG = {
    "groups": [
        {"group": "small", "terminal": "small", "sizes": [8, 10, 12]},
        {"group": "large", "terminal": "large", "sizes": [20, 40]},
    ],
    "instance_seeds": [1, 2, 3, 4, 5],
    "alns_seeds": [0, 1, 2, 3, 4],
    "alns_iterations": 6000,
    "mip_time_limit_s": 120,
    "confidence_level_pct": 95,
    "load_factor": 0.8,
    "replan": {"size": 20, "terminal": "large", "scenario_seeds": [1, 2],
               "kinds": ["delay", "breakdown"], "shift_penalties": [0, 1, 3],
               "berth_change_hours": 4, "mip_time_limit_s": 60},
    "workers": 4,
    # Descriptive copies of model constants, written to results/config.json for the README;
    # tests/test_repo.py checks that they still match the code.
    "generator": {
        "classes": [{"name": c[0], "share_pct": round(100 * c[1]), "length_m": [c[2], c[3]],
                     "workload_crane_hours": [c[4], c[5]], "cranes": [c[6], c[7]], "weight": c[8]}
                    for c in CLASSES],
        "terminals": {k: {"berth_lengths_m": list(t["berth_lengths"]), "cranes": t["cranes"]}
                      for k, t in TERMINALS.items()},
        "due_slack_range": [1.3, 2.0],
    },
    "cost": {"interference_exponent": Instance.interference, "wait_per_weighted_hour": Instance.c_wait,
             "late_per_weighted_hour": Instance.c_late, "per_berth_of_distance": Instance.c_berth},
    "disruption": {"delay_hours": [4, 12], "notice_hours": 4, "breakdown_hours": [12, 24],
                   "cranes_lost": 1},
}
DATA = ROOT / "data" / "instances"
RES = ROOT / "results"


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def mean_ci(xs, level=CONFIG["confidence_level_pct"] / 100):
    """Mean and half-width of the two-sided t confidence interval."""
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, 0.0
    half = stats.t.ppf(0.5 + level / 2, len(xs) - 1) * statistics.stdev(xs) / len(xs) ** 0.5
    return m, float(half)


def all_instances():
    for g in CONFIG["groups"]:
        for n in g["sizes"]:
            for seed in CONFIG["instance_seeds"]:
                yield g["group"], generate(n, seed, g["terminal"], CONFIG["load_factor"])


def stage_instances():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for _, inst in all_instances():
        text = inst.to_json() + "\n"
        (DATA / f"{inst.name}.json").write_text(text, encoding="utf-8", newline="\n")
        manifest[inst.name] = sha256_text(text)
    dump(DATA / "SHA256SUMS.json", manifest)
    dump(RES / "config.json", CONFIG)


def load(name: str) -> Instance:
    return Instance.from_json((DATA / f"{name}.json").read_text(encoding="utf-8"))


def _alns_job(args):
    name, seed = args
    inst = load(name)
    t = time.perf_counter()
    sched, cost = alns(inst, fcfs(inst), seed=seed, iters=CONFIG["alns_iterations"])
    assert not violations(inst, sched)
    return name, seed, evaluate(inst, sched)["cost"], time.perf_counter() - t


def stage_static():
    names = [(g, inst.name, len(inst.vessels)) for g, inst in all_instances()]
    jobs = [(name, s) for _, name, _ in names for s in CONFIG["alns_seeds"]]
    with ProcessPoolExecutor(CONFIG["workers"]) as pool:
        runs = list(pool.map(_alns_job, jobs))
    rows = []
    for group, name, n in names:
        inst = load(name)
        base = fcfs(inst)
        assert not violations(inst, base)
        t = time.perf_counter()
        mip = solve_mip(inst, time_limit=CONFIG["mip_time_limit_s"])
        mip_s = time.perf_counter() - t
        assert mip["schedule"] is not None and not violations(inst, mip["schedule"])
        costs = [c for nm, _, c, _ in runs if nm == name]
        secs = [s for nm, _, _, s in runs if nm == name]
        m, half = mean_ci(costs)
        ref = evaluate(inst, mip["schedule"])["cost"]
        row = {
            "instance": name, "group": group, "vessels": n, "horizon_h": inst.horizon,
            "fcfs_cost": evaluate(inst, base)["cost"],
            "mip_cost": ref, "mip_optimal": bool(mip["optimal"]),
            "mip_bound": round(mip["bound"], 2), "mip_seconds": round(mip_s, 1),
            "mip_binaries": mip["n_vars"],
            "alns_costs": costs, "alns_mean": round(m, 1), "alns_ci_half": round(half, 1),
            "alns_best": min(costs), "alns_seconds_mean": round(statistics.fmean(secs), 1),
        }
        if ref > 0:
            row["alns_gap_pct"] = round(100 * (m - ref) / ref, 1)
            row["alns_best_gap_pct"] = round(100 * (min(costs) - ref) / ref, 1)
            row["fcfs_gap_pct"] = round(100 * (row["fcfs_cost"] - ref) / ref, 1)
            row["mip_gap_to_bound_pct"] = round(100 * (ref - mip["bound"]) / ref, 1)
        if mip["bound"] > 0:
            row["alns_gap_to_bound_pct"] = round(100 * (m - mip["bound"]) / mip["bound"], 1)
        rows.append(row)
        print(row, flush=True)
    summary = []
    for g in CONFIG["groups"]:
        for n in g["sizes"]:
            rs = [r for r in rows if r["vessels"] == n and r["group"] == g["group"]]
            gp = [r for r in rs if "alns_gap_pct" in r]
            a, ah = mean_ci([r["alns_gap_pct"] for r in gp])
            f, fh = mean_ci([r["fcfs_gap_pct"] for r in gp])
            summary.append({
                "group": g["group"], "vessels": n, "instances": len(rs),
                "instances_with_positive_reference": len(gp),
                "mip_proven_optimal": sum(r["mip_optimal"] for r in rs),
                "mip_seconds_mean": round(statistics.fmean(r["mip_seconds"] for r in rs), 1),
                "mip_gap_to_bound_pct_max": max(r["mip_gap_to_bound_pct"] for r in gp),
                "alns_seconds_mean": round(statistics.fmean(r["alns_seconds_mean"] for r in rs), 1),
                "alns_gap_pct_mean": round(a, 1), "alns_gap_pct_ci_half": round(ah, 1),
                "alns_best_gap_pct_mean": round(statistics.fmean(r["alns_best_gap_pct"] for r in gp), 1),
                "alns_hits_reference": sum(r["alns_best"] <= r["mip_cost"] for r in rs),
                "alns_mean_beats_mip_incumbent": sum(r["alns_mean"] < r["mip_cost"] for r in rs),
                "alns_gap_to_bound_pct_mean": round(statistics.fmean(
                    r["alns_gap_to_bound_pct"] for r in rs if "alns_gap_to_bound_pct" in r), 1),
                "fcfs_gap_pct_mean": round(f, 1), "fcfs_gap_pct_ci_half": round(fh, 1),
                "alns_saving_vs_fcfs_pct": round(100 * (1 - sum(r["alns_mean"] for r in rs)
                                                        / sum(r["fcfs_cost"] for r in rs)), 1),
                "mip_saving_vs_fcfs_pct": round(100 * (1 - sum(r["mip_cost"] for r in rs)
                                                       / sum(r["fcfs_cost"] for r in rs)), 1),
            })
    dump(RES / "static.json", {"rows": rows, "summary": summary})


def stage_replan():
    rp = CONFIG["replan"]
    rows = []
    for seed in CONFIG["instance_seeds"]:
        inst = load(f"{rp['terminal']}_n{rp['size']:02d}_s{seed}")
        base = solve_mip(inst, time_limit=CONFIG["mip_time_limit_s"])
        baseline, c0 = base["schedule"], evaluate(inst, base["schedule"])["cost"]
        for kind in rp["kinds"]:
            for sc in rp["scenario_seeds"]:
                d = random_disruption(inst, baseline, kind, 100 * seed + sc)
                dinst, frozen, clamped = apply_disruption(inst, baseline, d)
                rs = right_shift(dinst, baseline, frozen, d.t0)
                assert not violations(dinst, rs, d.t0, frozen)
                row = {"instance": inst.name, "kind": kind, "scenario_seed": sc, "known_at_h": d.t0,
                       "hours": d.hours, "frozen_vessels": len(frozen), "clamped_hours": clamped,
                       "baseline_cost": c0, "baseline_optimal": bool(base["optimal"]),
                       "right_shift_extra_cost": evaluate(dinst, rs)["cost"] - c0,
                       "right_shift_shift_hours": stability(baseline, rs, frozen)["shift_hours"],
                       "replans": []}
                for lam in rp["shift_penalties"]:
                    out = replan(dinst, baseline, frozen, d.t0, lam, lam * rp["berth_change_hours"],
                                 "mip", time_limit=rp["mip_time_limit_s"])
                    assert not violations(dinst, out["schedule"], d.t0, frozen)
                    st = stability(baseline, out["schedule"], frozen)
                    row["replans"].append({
                        "shift_penalty": lam, "optimal": bool(out["optimal"]),
                        "extra_cost": evaluate(dinst, out["schedule"])["cost"] - c0, **st})
                heur = replan(dinst, baseline, frozen, d.t0, 1, rp["berth_change_hours"], "alns",
                              seed=0, iters=CONFIG["alns_iterations"])
                assert not violations(dinst, heur["schedule"], d.t0, frozen)
                exact = replan(dinst, baseline, frozen, d.t0, 1, rp["berth_change_hours"], "mip",
                               time_limit=rp["mip_time_limit_s"])
                row["alns_objective_at_penalty_1"] = round(heur["objective"], 1)
                row["mip_objective_at_penalty_1"] = round(exact["objective"], 1)
                rows.append(row)
                print(row, flush=True)
    summary = []
    for kind in rp["kinds"]:
        ks = [r for r in rows if r["kind"] == kind]
        m, h = mean_ci([r["right_shift_extra_cost"] for r in ks])
        entry = {"kind": kind, "scenarios": len(ks),
                 "clamped_scenarios": sum(r["clamped_hours"] > 0 for r in ks),
                 "right_shift_extra_cost_mean": round(m, 1), "right_shift_extra_cost_ci_half": round(h, 1),
                 "right_shift_shift_hours_mean": round(statistics.fmean(
                     r["right_shift_shift_hours"] for r in ks), 1),
                 "alns_matches_mip_at_penalty_1": sum(
                     r["alns_objective_at_penalty_1"] <= r["mip_objective_at_penalty_1"] + 1e-6 for r in ks),
                 "by_penalty": []}
        for i, lam in enumerate(rp["shift_penalties"]):
            m, h = mean_ci([r["replans"][i]["extra_cost"] for r in ks])
            entry["by_penalty"].append({
                "shift_penalty": lam,
                "all_optimal": all(r["replans"][i]["optimal"] for r in ks),
                "extra_cost_mean": round(m, 1), "extra_cost_ci_half": round(h, 1),
                "shift_hours_mean": round(statistics.fmean(r["replans"][i]["shift_hours"] for r in ks), 1),
                "berth_changes_mean": round(statistics.fmean(
                    r["replans"][i]["berth_changes"] for r in ks), 1)})
        summary.append(entry)
    dump(RES / "replan.json", {"rows": rows, "summary": summary})


def stage_brief():
    inst = load("small_n08_s1")
    sched = solve_mip(inst, time_limit=CONFIG["mip_time_limit_s"])["schedule"]
    text = template_brief(inst, sched)
    assert check_brief(text, inst, sched) == []
    dump(RES / "brief_example.json", {"instance": inst.name, "solver": "mip", "text": text,
                                      "schedule": {str(k): list(v) for k, v in sorted(sched.items())}})


if __name__ == "__main__":
    stages = sys.argv[1:] or ["instances", "static", "replan", "brief"]
    for s in stages:
        t0 = time.perf_counter()
        globals()[f"stage_{s}"]()
        print(f"stage {s} done in {time.perf_counter() - t0:.0f}s", flush=True)
