"""Plain-language shift brief for a schedule, with a deterministic number check.

The narrative is written with placeholders such as {wait_hours}; the code fills
them from the KPIs, so a language model never types a number itself. The final
text is then checked again: every number in the narrative must be a KPI value
and every line of the berth plan must equal the schedule.
"""
from __future__ import annotations

import json
import re
import urllib.request

from .core import Instance, evaluate

PLAN_HEADER = "Berth plan:"
LINE = re.compile(r"^V(\d+) \| berth (\d+) \| start h(\d+) \| end h(\d+) \| (\d+) cranes?$")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
PLACEHOLDER = re.compile(r"\{(\w+)\}")

TEMPLATE = (
    "This plan covers {vessels} vessels on {berths} berths and finishes at hour {makespan}. "
    "Vessels wait {wait_hours} hours in total before berthing. "
    "{late_vessels} vessels leave after their requested departure, {late_hours} hours late in total. "
    "Berth occupancy is {berth_occupancy_pct} percent and crane utilisation is "
    "{crane_utilisation_pct} percent. The weighted plan cost is {cost}."
)

PROMPT = (
    "You write a short shift brief for a container terminal berth planner.\n"
    "Write 3 to 5 plain sentences about the plan using these fields:\n{fields}\n"
    "Rules: never type a digit. Wherever a value is needed write the field name in "
    "curly braces, exactly like {{wait_hours}}. Use at least four different fields. "
    "No lists, no headings, no advice that is not supported by the fields."
)


def kpi_values(inst: Instance, sched: dict) -> dict:
    k = evaluate(inst, sched)
    out = {"vessels": len(inst.vessels), "berths": len(inst.berth_lengths)}
    for key in ("makespan", "wait_hours", "late_vessels", "late_hours",
                "berth_occupancy_pct", "crane_utilisation_pct", "cost"):
        out[key] = k[key]
    return {key: str(val) for key, val in out.items()}


def plan_lines(inst: Instance, sched: dict) -> list:
    out = []
    for v in sorted(inst.vessels, key=lambda v: (sched[v.id][1], v.id)):
        b, s, q = sched[v.id]
        out.append(f"V{v.id:02d} | berth {b + 1} | start h{s} | end h{s + inst.duration(v, q)} "
                   f"| {q} crane{'s' if q != 1 else ''}")
    return out


def fill(narrative: str, inst: Instance, sched: dict) -> str:
    """Validate a placeholder narrative and return the full brief. Raises ValueError."""
    values = kpi_values(inst, sched)
    if re.search(r"\d", narrative):
        raise ValueError("narrative contains a literal digit")
    names = PLACEHOLDER.findall(narrative)
    unknown = sorted(set(names) - set(values))
    if unknown:
        raise ValueError(f"unknown fields: {unknown}")
    if "{" in PLACEHOLDER.sub("", narrative) or "}" in PLACEHOLDER.sub("", narrative):
        raise ValueError("malformed placeholder")
    text = PLACEHOLDER.sub(lambda m: values[m.group(1)], narrative.strip())
    return text + "\n\n" + PLAN_HEADER + "\n" + "\n".join(plan_lines(inst, sched)) + "\n"


def template_brief(inst: Instance, sched: dict) -> str:
    return fill(TEMPLATE, inst, sched)


def check_brief(text: str, inst: Instance, sched: dict) -> list:
    """Return the list of mismatches between a brief and the schedule (empty == consistent)."""
    errors = []
    if PLAN_HEADER not in text:
        return ["berth plan section missing"]
    narrative, plan = text.split(PLAN_HEADER, 1)
    allowed = set(kpi_values(inst, sched).values())
    for num in NUMBER.findall(narrative):
        if num not in allowed:
            errors.append(f"number {num} in the narrative is not a KPI of this schedule")
    seen = {}
    for line in [ln.strip() for ln in plan.strip().splitlines() if ln.strip()]:
        m = LINE.match(line)
        if not m:
            errors.append(f"unreadable plan line: {line}")
            continue
        vid, b, s, e, q = (int(x) for x in m.groups())
        seen[vid] = (b - 1, s, e, q)
    for v in inst.vessels:
        b, s, q = sched[v.id]
        want = (b, s, s + inst.duration(v, q), q)
        if seen.get(v.id) != want:
            errors.append(f"vessel {v.id}: brief says {seen.get(v.id)}, schedule says {want}")
    for vid in sorted(set(seen) - {v.id for v in inst.vessels}):
        errors.append(f"vessel {vid} is not in the schedule")
    return errors


def ollama_narrative(inst: Instance, sched: dict, model: str, host: str = "http://127.0.0.1:11434",
                     timeout: float = 120.0, seed: int = 0) -> str:
    """Ask a local Ollama model for a placeholder narrative (optional; not used in tests or CI)."""
    fields = "\n".join(f"- {k}" for k in kpi_values(inst, sched))
    body = json.dumps({"model": model, "prompt": PROMPT.format(fields=fields), "stream": False,
                       "options": {"temperature": 0, "seed": seed}}).encode("utf-8")
    req = urllib.request.Request(host + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))["response"].strip()
