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

# Rules added after the first local-model run (see README): numbers written as words, names that
# are not in the schedule, and fields placed next to words that describe something else.
NUMBER_WORDS = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
    r"ninety|hundred|thousand|dozen|half|twice|single|double|triple)\b", re.I)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?:;])\s+|\n+")
WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")
ANCHORS = {
    "vessels": ("vessel", "ship", "call"),
    "berths": ("berth",),
    "makespan": ("makespan", "finish", "complet", "end", "last", "done"),
    "wait_hours": ("wait", "queu", "anchor", "idle"),
    "late_vessels": ("late", "delay", "behind", "overdue", "after", "miss"),
    "late_hours": ("late", "delay", "tardi", "overdue", "behind"),
    "berth_occupancy_pct": ("occupan", "occupied"),
    "crane_utilisation_pct": ("crane", "utilis", "utiliz"),
    "cost": ("cost",),
}
WINDOW_BEFORE, WINDOW_AFTER = 8, 3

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
# Second prompt, written after reading the first run's texts: it states the stricter rules.
PROMPT_V2 = PROMPT + (
    "\nAlso: never write a number as a word (no 'three', 'half', 'single'). Do not name any vessel, "
    "carrier or berth. Put every field right next to the words that say what it is, for example "
    "'vessels wait {{wait_hours}} hours' or 'crane utilisation is {{crane_utilisation_pct}} percent'. "
    "Start directly with the brief, no introduction."
)


def number_words(text: str) -> list:
    return sorted({m.lower() for m in NUMBER_WORDS.findall(text)})


def stray_names(text: str) -> list:
    """Capitalised words that do not start a sentence: vessel, carrier or berth names."""
    out = set()
    for sentence in SENTENCE_SPLIT.split(PLACEHOLDER.sub(" ", text)):
        words = WORD.findall(sentence)
        out.update(w.strip("'’-") for w in words[1:] if w[0].isupper() and not w.isupper())
    return sorted(out)


def misplaced_fields(narrative: str) -> list:
    """Fields with no word that names them among the nearby words."""
    bad = []
    for m in PLACEHOLDER.finditer(narrative):
        stems = ANCHORS.get(m.group(1), ())
        before = WORD.findall(PLACEHOLDER.sub(" ", narrative[:m.start()]))[-WINDOW_BEFORE:]
        after = WORD.findall(PLACEHOLDER.sub(" ", narrative[m.end():]))[:WINDOW_AFTER]
        near = [w.lower() for w in before + after]
        if stems and not any(w.startswith(st) for w in near for st in stems):
            bad.append(m.group(1))
    return bad


def narrative_schema(names) -> dict:
    """JSON schema for constrained decoding: no digits and no braces except known placeholders."""
    alternatives = "|".join(sorted(names))
    pattern = "^([^0-9{}]|\\{(" + alternatives + ")\\})+$"
    return {"type": "object", "properties": {"narrative": {"type": "string", "pattern": pattern}},
            "required": ["narrative"]}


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
    words = number_words(narrative)
    if words:
        raise ValueError(f"number words: {words}")
    names = stray_names(narrative)
    if names:
        raise ValueError(f"names not in the schedule: {names}")
    off = misplaced_fields(narrative)
    if off:
        raise ValueError(f"field not next to a matching word: {off}")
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
    for word in number_words(narrative):
        errors.append(f"number word '{word}' in the narrative")
    for name in stray_names(narrative):
        errors.append(f"name '{name}' in the narrative is not part of the schedule")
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
                     timeout: float = 300.0, seed: int = 0, temperature: float = 0.0,
                     prompt: str = PROMPT, constrained: bool = False, think=None, feedback=None) -> str:
    """Ask a local Ollama model for a placeholder narrative (optional; not used in tests or CI).

    constrained: decode against `narrative_schema`, so digits and unknown fields cannot be produced.
    feedback: the reason the previous attempt was rejected, passed back to the model on a retry.
    """
    values = kpi_values(inst, sched)
    text = prompt.format(fields="\n".join(f"- {k}" for k in values))
    if feedback:
        text += f"\nYour previous answer was rejected ({feedback}). Write it again and follow every rule."
    if constrained:
        text += "\nReturn JSON with one key, narrative."
    body = {"model": model, "prompt": text, "stream": False,
            "options": {"temperature": temperature, "seed": seed}}
    if constrained:
        body["format"] = narrative_schema(values)
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(host + "/api/generate", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))["response"].strip()
    if not constrained:
        return out
    try:
        return str(json.loads(out)["narrative"]).strip()
    except (ValueError, KeyError, TypeError):
        return out
