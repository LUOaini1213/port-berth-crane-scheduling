"""Repository-level checks: README numbers, results consistency, CI file, hygiene."""
import importlib.util
import json
import re
import statistics
import subprocess

import pytest
import yaml
from scipy import stats

from bcap.brief import check_brief
from bcap.core import Instance, evaluate, violations
from bcap.heuristics import fcfs
from helpers import ROOT

RES = ROOT / "results"
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w]|\.\d)")


def _numbers(obj, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(abs(float(obj)))
    elif isinstance(obj, str):
        for m in re.findall(r"\d+(?:\.\d+)?", obj):
            out.add(float(m))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numbers(v, out)


def result_numbers() -> set:
    out = set()
    for path in sorted(RES.glob("*.json")):
        _numbers(json.loads(path.read_text(encoding="utf-8")), out)
    return out


def readme_tokens(text: str) -> list:
    text = re.sub(r"```bash.*?```", " ", text, flags=re.S)     # commands, not results
    text = re.sub(r"`[^`\n]*`", " ", text)                     # paths and identifiers
    return NUM.findall(text)


def unsupported(tokens, values) -> list:
    bad = []
    for tok in tokens:
        d = len(tok.split(".")[1]) if "." in tok else 0
        if not any(f"{v:.{d}f}" == f"{float(tok):.{d}f}" for v in values):
            bad.append(tok)
    return bad


def _build_readme():
    spec = importlib.util.spec_from_file_location("build_readme", ROOT / "scripts" / "build_readme.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render()


def test_every_readme_number_is_in_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    tokens = readme_tokens(text)
    assert len(tokens) > 60
    assert unsupported(tokens, result_numbers()) == []


def test_readme_number_check_can_fail():
    values = result_numbers()
    assert unsupported(["987654.3"], values) == ["987654.3"]
    assert readme_tokens("gap 12.5 % and `x 99` v1 7") == ["12.5", "7"]
    assert unsupported(["12.50"], {12.5}) == [] and unsupported(["12.6"], {12.5}) == ["12.6"]


def test_readme_is_generated_and_has_required_top_line():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert text == _build_readme()
    assert text.splitlines()[2] == ("Personal project on generated instances; "
                                    "not a real terminal's data or system.")
    for word in ("## Glossary", "## Results", "## Limitations"):
        assert word in text


def test_static_results_are_consistent_with_code():
    static = json.loads((RES / "static.json").read_text(encoding="utf-8"))
    cfg = json.loads((RES / "config.json").read_text(encoding="utf-8"))
    assert len(static["rows"]) == sum(len(g["sizes"]) for g in cfg["groups"]) * len(cfg["instance_seeds"])
    for row in static["rows"]:
        inst = Instance.from_json((ROOT / "data" / "instances" / f"{row['instance']}.json")
                                  .read_text(encoding="utf-8"))
        assert evaluate(inst, fcfs(inst))["cost"] == row["fcfs_cost"]
        assert len(row["alns_costs"]) == len(cfg["alns_seeds"])
        assert row["alns_best"] == min(row["alns_costs"]) <= row["fcfs_cost"]
        assert row["mip_bound"] <= row["mip_cost"] + 1e-6
        if row["mip_optimal"]:
            assert row["mip_cost"] <= row["alns_best"]


def test_replan_results_are_internally_consistent():
    rep = json.loads((RES / "replan.json").read_text(encoding="utf-8"))
    for row in rep["rows"]:
        costs = [p["extra_cost"] for p in row["replans"]]
        if all(p["optimal"] for p in row["replans"]):
            assert costs == sorted(costs)                      # more stability never costs less
            assert costs[0] <= row["right_shift_extra_cost"]
        assert row["mip_objective_at_penalty_1"] <= row["alns_objective_at_penalty_1"] + 1e-6


def _close(shown, exact):
    """`shown` is `exact` rounded to one decimal (rows are rounded too, hence the slack)."""
    assert shown == pytest.approx(exact, abs=0.1), (shown, exact)


def _half(xs):
    return stats.t.ppf(0.975, len(xs) - 1) * statistics.stdev(xs) / len(xs) ** 0.5


def test_static_summary_follows_from_the_rows():
    """The README prints the summary block; recompute it from the raw costs."""
    static = json.loads((RES / "static.json").read_text(encoding="utf-8"))
    assert [s["vessels"] for s in static["summary"]] == sorted({r["vessels"] for r in static["rows"]})
    for s in static["summary"]:
        rows = [r for r in static["rows"] if r["vessels"] == s["vessels"]]
        mip, bound = [r["mip_cost"] for r in rows], [r["mip_bound"] for r in rows]
        fcfs_costs = [r["fcfs_cost"] for r in rows]
        mean = [statistics.fmean(r["alns_costs"]) for r in rows]
        gap = [100 * (m - c) / c for m, c in zip(mean, mip)]
        fgap = [100 * (f - c) / c for f, c in zip(fcfs_costs, mip)]
        _close(s["alns_gap_pct_mean"], statistics.fmean(gap))
        _close(s["alns_gap_pct_ci_half"], _half(gap))
        _close(s["fcfs_gap_pct_mean"], statistics.fmean(fgap))
        _close(s["fcfs_gap_pct_ci_half"], _half(fgap))
        _close(s["alns_best_gap_pct_mean"], statistics.fmean(
            100 * (min(r["alns_costs"]) - r["mip_cost"]) / r["mip_cost"] for r in rows))
        _close(s["alns_gap_to_bound_pct_mean"], statistics.fmean(100 * (m - b) / b for m, b in zip(mean, bound)))
        _close(s["mip_gap_to_bound_pct_max"], max(100 * (c - b) / c for c, b in zip(mip, bound)))
        _close(s["mip_saving_vs_fcfs_pct"], 100 * (1 - sum(mip) / sum(fcfs_costs)))
        _close(s["alns_saving_vs_fcfs_pct"], 100 * (1 - sum(mean) / sum(fcfs_costs)))
        assert s["instances"] == len(rows)
        assert s["mip_proven_optimal"] == sum(r["mip_optimal"] for r in rows)
        assert s["alns_hits_reference"] == sum(min(r["alns_costs"]) <= r["mip_cost"] for r in rows)
        assert s["alns_mean_beats_mip_incumbent"] == sum(m < c for m, c in zip(mean, mip))


def test_replan_summary_follows_from_the_rows():
    rep = json.loads((RES / "replan.json").read_text(encoding="utf-8"))
    assert sorted(e["kind"] for e in rep["summary"]) == sorted({r["kind"] for r in rep["rows"]})
    for e in rep["summary"]:
        rows = [r for r in rep["rows"] if r["kind"] == e["kind"]]
        assert e["scenarios"] == len(rows)
        assert e["clamped_scenarios"] == sum(r["clamped_hours"] > 0 for r in rows)
        assert e["alns_matches_mip_at_penalty_1"] == sum(
            r["alns_objective_at_penalty_1"] <= r["mip_objective_at_penalty_1"] + 1e-6 for r in rows)
        shift = [r["right_shift_extra_cost"] for r in rows]
        _close(e["right_shift_extra_cost_mean"], statistics.fmean(shift))
        _close(e["right_shift_extra_cost_ci_half"], _half(shift))
        _close(e["right_shift_shift_hours_mean"], statistics.fmean(r["right_shift_shift_hours"] for r in rows))
        for p in e["by_penalty"]:
            at = [q for r in rows for q in r["replans"] if q["shift_penalty"] == p["shift_penalty"]]
            assert len(at) == len(rows) and p["all_optimal"] == all(q["optimal"] for q in at)
            extra = [q["extra_cost"] for q in at]
            _close(p["extra_cost_mean"], statistics.fmean(extra))
            _close(p["extra_cost_ci_half"], _half(extra))
            _close(p["shift_hours_mean"], statistics.fmean(q["shift_hours"] for q in at))
            _close(p["berth_changes_mean"], statistics.fmean(q["berth_changes"] for q in at))


def test_slower_run_record_matches_the_committed_results():
    slow = json.loads((RES / "rerun_check.json").read_text(encoding="utf-8"))["slower_run"]
    rows = {(r["instance"], r["kind"], r["scenario_seed"]): r
            for r in json.loads((RES / "replan.json").read_text(encoding="utf-8"))["rows"]}
    assert slow["replans"] == sum(len(r["replans"]) for r in rows.values())
    assert slow["replans_different"] == len(slow["differences"])
    assert not {d["instance"] for d in slow["differences"]} & set(slow["instances_identical"])
    assert {k[0] for k in rows} == {d["instance"] for d in slow["differences"]} | set(slow["instances_identical"])
    for d in slow["differences"]:
        row = rows[d["instance"], d["kind"], d["scenario_seed"]]
        entry = next(p for p in row["replans"] if p["shift_penalty"] == d["shift_penalty"])
        assert (entry["extra_cost"], entry["optimal"]) == (d["committed_extra_cost"], d["committed_optimal"])
    worst = max(slow["differences"], key=lambda d: d["rerun_extra_cost"] - d["committed_extra_cost"])
    row = rows[worst["instance"], worst["kind"], worst["scenario_seed"]]
    assert worst["rerun_extra_cost"] > row["right_shift_extra_cost"]       # the README says so
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for d in slow["differences"]:                                          # none left out of the README
        if d["instance"] != slow["baseline"]["instance"]:
            assert f"{d['rerun_extra_cost']} instead of {d['committed_extra_cost']}" in text


def test_llm_summaries_follow_from_the_rows_and_repeats_are_disclosed():
    v1 = json.loads((RES / "llm_brief_v1.json").read_text(encoding="utf-8"))
    runs = [v1] + json.loads((RES / "llm_brief.json").read_text(encoding="utf-8"))["runs"]
    for run in runs:
        rows = run["rows"]
        assert run["schedules"] == len(rows)
        assert run["accepted_first_try"] == sum(r["attempts"][0]["accepted"] for r in rows)
        assert run["accepted_after_retry"] == sum(
            len(r["attempts"]) == 2 and r["attempts"][1]["accepted"] for r in rows)
        assert run["fell_back"] == sum(not r["attempts"][-1]["accepted"] for r in rows)
        assert run["final_check_passed"] == sum(not r["final_check_errors"] for r in rows)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "not independent trials" in text
    for run in runs[1:]:
        first, retry = (len({r["attempts"][k]["raw"] for r in run["rows"] if len(r["attempts"]) > k})
                        for k in (0, 1))
        assert (f"| `{run['model']}` | {run['decoding']} | {first}, {retry} | "
                f"{run['accepted_first_try']} of {run['schedules']} |") in text


def test_first_screen_states_results_and_limits():
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    top = "\n".join(lines[:lines.index("## What it does")])
    static = json.loads((RES / "static.json").read_text(encoding="utf-8"))
    last = static["summary"][-1]
    proven = sum(r["mip_optimal"] for r in static["rows"])
    assert f"proved optimality on {proven} of {len(static['rows'])} instances" in top
    assert f"{last['alns_gap_pct_mean']} ± {last['alns_gap_pct_ci_half']} % at {last['vessels']}" in top
    assert "Main limits: generated data only" in top
    assert "that hit a time limit can come out differently" in top


def test_committed_brief_example_passes_check():
    ex = json.loads((RES / "brief_example.json").read_text(encoding="utf-8"))
    inst = Instance.from_json((ROOT / "data" / "instances" / f"{ex['instance']}.json")
                              .read_text(encoding="utf-8"))
    sched = {int(k): tuple(v) for k, v in ex["schedule"].items()}
    assert violations(inst, sched) == []
    assert check_brief(ex["text"], inst, sched) == []


def test_ci_workflow_parses_and_runs_pytest_offline():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    steps = wf["jobs"]["test"]["steps"]
    runs = " ".join(s.get("run", "") for s in steps)
    assert "pytest" in runs and "requirements.txt" in runs
    assert "ollama" not in json.dumps(wf).lower()


def test_requirements_are_pinned_and_licence_is_mit():
    lines = [ln for ln in (ROOT / "requirements.txt").read_text().split() if ln]
    assert lines and all("==" in ln for ln in lines)
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")


def test_no_absolute_local_paths_in_tracked_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
        files = [ROOT / f for f in out.stdout.split()]
    except (OSError, subprocess.CalledProcessError):
        files = []
    files = files or [p for p in ROOT.rglob("*") if p.is_file() and ".venv" not in p.parts
                      and ".git" not in p.parts and "__pycache__" not in p.parts]
    pattern = re.compile(r"[A-Za-z]:[\\/]+U[s]ers|/U[s]ers/|/home/[a-z]")   # [s]: never matches itself
    for path in files:
        if path.exists() and path.suffix in {".py", ".md", ".json", ".yml", ".txt", ".toml"}:
            assert not pattern.search(path.read_text(encoding="utf-8")), path.name


def test_config_copies_of_model_constants_match_code():
    from bcap.core import Instance as I
    from bcap.generator import CLASSES, TERMINALS
    cfg = json.loads((RES / "config.json").read_text(encoding="utf-8"))
    gen, cost, dis = cfg["generator"], cfg["cost"], cfg["disruption"]
    assert [(c["name"], c["share_pct"] / 100, *c["length_m"], *c["workload_crane_hours"], *c["cranes"],
             c["weight"]) for c in gen["classes"]] == [tuple(c) for c in CLASSES]
    assert {k: (tuple(t["berth_lengths_m"]), t["cranes"]) for k, t in gen["terminals"].items()} == \
        {k: (t["berth_lengths"], t["cranes"]) for k, t in TERMINALS.items()}
    assert (cost["interference_exponent"], cost["wait_per_weighted_hour"], cost["late_per_weighted_hour"],
            cost["per_berth_of_distance"]) == (I.interference, I.c_wait, I.c_late, I.c_berth)
    assert dis == {"delay_hours": [4, 12], "notice_hours": 4, "breakdown_hours": [12, 24],
                   "cranes_lost": 1}


def test_source_needs_no_llm_client_library():
    text = " ".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
    assert "import ollama" not in text and "openai" not in text.lower()
