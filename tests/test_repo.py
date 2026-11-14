"""Repository-level checks: README numbers, results consistency, CI file, hygiene."""
import importlib.util
import json
import re
import subprocess

import yaml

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
    assert text.splitlines()[2] == ("Personal project on benchmark/generated instances; "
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
