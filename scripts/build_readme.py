"""Render README.md from results/*.json. Usage: python scripts/build_readme.py"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"



def _llm_reasons(llm: dict) -> str:
    """One sentence on why narratives were rejected, computed from the stored attempts."""
    rejected = [a for r in llm["rows"] for a in r["attempts"] if not a["accepted"]]
    if not rejected:
        return ""
    unknown = [a for a in rejected if a.get("reason", "").startswith("unknown fields")]
    text = f"{len(unknown)} of the {len(rejected)} rejected attempts used placeholder names that are not KPI fields"
    if unknown:
        first = unknown[0]["reason"].split("[", 1)[-1].split(",")[0].strip(" '\"]")
        text += f" (for example `{{{first}}}`)"
    tail = (", so with this model every brief fell back to the template. "
            if llm["fell_back"] == llm["schedules"] else ". ")
    return text + tail


def _distinct(rows: list, attempt: int) -> int:
    """Number of different texts the model returned at one attempt (0 if there was no such attempt)."""
    return len({r["attempts"][attempt]["raw"] for r in rows if len(r["attempts"]) > attempt})


def _replan_savings(rows: list, kind: str, penalty) -> tuple:
    """Scenarios in which re-optimising at `penalty` was cheaper than / equal to / dearer than right-shift
    repair, and the median saving over the scenarios."""
    saved = [r["right_shift_extra_cost"] - p["extra_cost"] for r in rows if r["kind"] == kind
             for p in r["replans"] if p["shift_penalty"] == penalty]
    return sum(x > 0 for x in saved), sum(x == 0 for x in saved), sum(x < 0 for x in saved), statistics.median(saved)


def _in_short(cfg: dict, static: dict, rep: dict) -> list:
    """First-screen summary; every number is read from results/."""
    summ, pen = static["summary"], cfg["replan"]["shift_penalties"][1]
    first, last = summ[0], summ[-1]
    mip = [s["mip_saving_vs_fcfs_pct"] for s in summ]
    heur = [s["alns_saving_vs_fcfs_pct"] for s in summ]
    parts = []
    for e in rep["summary"]:
        at = next(p for p in e["by_penalty"] if p["shift_penalty"] == pen)
        better, equal, _, _ = _replan_savings(rep["rows"], e["kind"], pen)
        parts.append(f"{_f(at['extra_cost_mean'])} against {_f(e['right_shift_extra_cost_mean'])} after a {e['kind']} "
                     f"(cheaper in {better} of {e['scenarios']} scenarios, equal in {equal})")
    return [
        "In short:",
        "",
        "- Built: an exact MIP, an ALNS heuristic and a first-come-first-served (FCFS) rule for berth and crane "
        "planning, plus re-planning after a disruption.",
        f"- Exact against heuristic: the MIP proved optimality on {sum(s['mip_proven_optimal'] for s in summ)} of "
        f"{len(static['rows'])} instances. The mean ALNS gap to the MIP plan is "
        f"{_pm(first['alns_gap_pct_mean'], first['alns_gap_pct_ci_half'])} % at {first['vessels']} vessels and "
        f"{_pm(last['alns_gap_pct_mean'], last['alns_gap_pct_ci_half'])} % at {last['vessels']}, where the MIP "
        f"plan is itself proven optimal on only {last['mip_proven_optimal']} of {last['instances']} instances.",
        f"- Against FCFS, summed cost falls by {_f(min(mip))} to {_f(max(mip))} % with the MIP and by "
        f"{_f(min(heur))} to {_f(max(heur))} % with the ALNS, depending on size.",
        "- Mean extra cost of a disruption, re-optimising with a small stability penalty against only pushing "
        f"starts later: {'; '.join(parts)}.",
        f"- Main limits: generated data only, {len(cfg['instance_seeds'])} instances per size (hence the wide "
        "intervals), cranes pooled per hour without positions, single disruptions. At the largest size neither "
        "method is shown to be close to optimal. MIP runs and re-plans that hit a time limit can come out "
        "differently, and worse, on a slower machine or with other package versions.",
        "",
    ]


def _load(name: str):
    path = RES / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _f(x) -> str:
    """One decimal; adding 0.0 turns a negative zero into 0.0."""
    return f"{x + 0.0:.1f}"


def _pm(mean, half) -> str:
    return f"{_f(mean)} ± {_f(half)}"


def _static_reading(summary: list, rows: list) -> str:
    first, last = summary[0], summary[-1]
    proven = [s for s in summary if s["mip_proven_optimal"] == s["instances"]]
    out = (f"Reading: the MIP proved optimality on every instance up to {proven[-1]['vessels']} vessels. "
           f"The mean ALNS gap to the MIP grows from {_f(first['alns_gap_pct_mean'])} % at {first['vessels']} "
           f"vessels to {_f(last['alns_gap_pct_mean'])} % at {last['vessels']} vessels, and its confidence "
           "interval widens with size. ")
    if all(s["alns_gap_pct_mean"] <= s["alns_gap_pct_ci_half"] for s in summary):
        out += (f"With {first['instances']} instances per size every one of these intervals includes zero, so the growth "
                "is a pattern in the means, not an established trend; the larger sizes also use the larger terminal. ")
    if last["mip_proven_optimal"] < last["instances"]:
        out += (f"At {last['vessels']} vessels the MIP proved optimality on only {last['mip_proven_optimal']} of "
                f"{last['instances']} instances within the limit and its worst remaining gap to its own bound was "
                f"{_f(last['mip_gap_to_bound_pct_max'])} %. The ALNS mean beat the MIP incumbent on "
                f"{last['alns_mean_beats_mip_incumbent']} of the {last['instances']} instances, but the ALNS mean is "
                f"{_f(last['alns_gap_to_bound_pct_mean'])} % above the MIP lower bound on average, so at that size "
                "neither method is shown to be close to optimal. ")
    out += "The ALNS starts from the FCFS plan and never returns a worse one. "
    if all(r["mip_cost"] <= r["fcfs_cost"] for r in rows):
        out += "The MIP plan was also no worse than FCFS on every instance. "
    out += ("The FCFS gap in percent is inflated by instances whose "
            "optimal cost is very small; the saving on summed cost above is the steadier comparison. "
            "Per-instance rows, seeds and bounds are in the results file.")
    return out


def render() -> str:
    cfg, static, rep = _load("config.json"), _load("static.json"), _load("replan.json")
    brief, mut = _load("brief_example.json"), _load("mutation.json")
    llm_v1, llm = _load("llm_brief_v1.json"), _load("llm_brief.json")
    gen, cost, dis, rp = cfg["generator"], cfg["cost"], cfg["disruption"], cfg["replan"]
    n_inst = sum(len(g["sizes"]) for g in cfg["groups"]) * len(cfg["instance_seeds"])
    L = []
    add = L.append
    add("# Berth allocation and quay crane assignment with disruption re-planning")
    add("")
    add("Personal project on generated instances; not a real terminal's data or system.")
    add("")
    add("All instances here come from the documented random generator in this repository. "
        "No public benchmark set and no real port data are used (see `docs/sources.md`).")
    add("")
    L.extend(_in_short(cfg, static, rep))
    add("## What it does")
    add("")
    add("- Plans which berth each vessel uses, when it starts, and how many quay cranes it gets.")
    add("- Solves small cases exactly with a mixed-integer program (HiGHS) and compares a "
        "first-come-first-served rule and an ALNS metaheuristic against it.")
    add("- Re-plans after a late vessel or a crane breakdown, with a penalty for changing the "
        "published plan, and reports what the disruption costs.")
    add("- Writes a plain-language shift brief whose numbers are checked against the schedule.")
    add("")
    add("## Glossary")
    add("")
    add("| Term | Meaning here |")
    add("|---|---|")
    add("| Berth | A stretch of quay where one vessel is moored and worked. |")
    add("| Quay crane (QC) | Ship-to-shore crane that loads and unloads containers. |")
    add("| BAP | Berth allocation problem: choose a berth and a berthing time for each vessel. |")
    add("| QCAP | Quay crane assignment problem: choose how many cranes serve each vessel. |")
    add("| ETA | Expected time of arrival; a vessel cannot berth earlier. |")
    add("| Handling time | Hours at berth; shorter with more cranes, with diminishing returns "
        "because neighbouring cranes interfere. |")
    add("| Waiting time | Hours between arrival and berthing. |")
    add("| Tardiness | Hours a vessel leaves after its requested departure time. |")
    add("| Preferred berth | Berth closest to the yard blocks holding the vessel's containers; "
        "berthing elsewhere means longer horizontal transport between quay and yard. |")
    add("| Yard | Storage area where containers are stacked between ship and gate. |")
    add("| Horizontal transport | Trucks or automated vehicles moving containers between quay and yard. |")
    add("| Berth occupancy | Share of berth-hours in use up to the last departure. |")
    add("| Crane utilisation | Share of available crane-hours in use up to the last departure. |")
    add("| FCFS | First come, first served. |")
    add("| ALNS | Adaptive large neighbourhood search: repeatedly remove some vessels from the plan "
        "and re-insert them, learning which removal and insertion rules work. |")
    add("| Right-shift repair | After a disruption keep berth, cranes and order; only push start times later. |")
    add("| Stability penalty | Cost for moving a vessel away from the published start time or berth. |")
    add("")
    add("## Model")
    add("")
    add("Discrete berths, hourly time steps, one crane count per vessel for its whole stay. "
        f"Handling time is workload / cranes^{cost['interference_exponent']} rounded up. Constraints: "
        "a vessel fits its berth, starts at or after arrival, one vessel per berth per hour, and the "
        "cranes in use never exceed the cranes available in that hour.")
    add("")
    add(f"Cost = priority weight × ({cost['wait_per_weighted_hour']} × waiting hours + "
        f"{cost['late_per_weighted_hour']} × tardiness hours) + "
        f"{cost['per_berth_of_distance']} × berths away from the preferred berth.")
    add("")
    add("- `src/bcap/mip.py`: time-indexed MIP, one binary per (vessel, berth, crane count, start hour).")
    add("- `src/bcap/heuristics.py`: FCFS rule and ALNS (random, worst and time-related removal; greedy, "
        "crane-priced, randomised and regret insertion; simulated-annealing acceptance).")
    add("- `src/bcap/replan.py`: disruptions, right-shift repair, re-optimisation.")
    add("- `src/bcap/brief.py`: shift brief and its number check.")
    add("")
    add("## Data")
    add("")
    add(f"{n_inst} generated instances are committed in `data/instances/` with their hashes in "
        "`data/instances/SHA256SUMS.json`; a test regenerates each one and compares.")
    add("")
    add("| Vessel class | Share % | Length m | Workload crane-hours | Cranes | Weight |")
    add("|---|---|---|---|---|---|")
    for c in gen["classes"]:
        add(f"| {c['name']} | {c['share_pct']} | {c['length_m'][0]} to {c['length_m'][1]} | "
            f"{c['workload_crane_hours'][0]} to {c['workload_crane_hours'][1]} | "
            f"{c['cranes'][0]} to {c['cranes'][1]} | {c['weight']} |")
    add("")
    for name, t in gen["terminals"].items():
        sizes = [n for g in cfg["groups"] if g["terminal"] == name for n in g["sizes"]]
        add(f"- Terminal `{name}` ({', '.join(str(n) for n in sizes)} vessels): berths of {', '.join(str(x) for x in t['berth_lengths_m'])} m, "
            f"{t['cranes']} cranes.")
    add(f"- Arrivals: exponential gaps sized for a crane load factor of {cfg['load_factor']}. "
        f"Requested departure: arrival + fastest handling time × a slack drawn from "
        f"{gen['due_slack_range'][0]} to {gen['due_slack_range'][1]}.")
    add("")
    add("## Results")
    add("")
    add(f"Each size has {len(cfg['instance_seeds'])} instances. ALNS is run with "
        f"{len(cfg['alns_seeds'])} seeds and {cfg['alns_iterations']} iterations per instance. "
        f"The MIP has a {cfg['mip_time_limit_s']} s limit. Gaps are relative to the MIP solution, "
        "except the ALNS gap to the MIP bound, which is relative to that bound; "
        f"± is the half-width of a {cfg['confidence_level_pct']}% t-interval across instances "
        "(each instance contributes its mean over seeds). Source: `results/static.json`.")
    add("")
    add("| Vessels | MIP proven optimal | MIP mean s | MIP worst gap to bound % | FCFS gap % | "
        "ALNS mean gap % | ALNS best-of-seeds gap % | ALNS mean gap to MIP bound % | ALNS best ≤ MIP | "
        "ALNS mean s |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for s in static["summary"]:
        add(f"| {s['vessels']} | {s['mip_proven_optimal']} of {s['instances']} | {_f(s['mip_seconds_mean'])} | "
            f"{_f(s['mip_gap_to_bound_pct_max'])} | {_pm(s['fcfs_gap_pct_mean'], s['fcfs_gap_pct_ci_half'])} | "
            f"{_pm(s['alns_gap_pct_mean'], s['alns_gap_pct_ci_half'])} | {_f(s['alns_best_gap_pct_mean'])} | "
            f"{_f(s['alns_gap_to_bound_pct_mean'])} | {s['alns_hits_reference']} of {s['instances']} | "
            f"{_f(s['alns_seconds_mean'])} |")
    add("")
    add("Total cost saved against FCFS (sum over the instances of a size):")
    add("")
    add("| Vessels | MIP saving % | ALNS saving % |")
    add("|---|---|---|")
    for s in static["summary"]:
        add(f"| {s['vessels']} | {_f(s['mip_saving_vs_fcfs_pct'])} | {_f(s['alns_saving_vs_fcfs_pct'])} |")
    add("")
    add(_static_reading(static["summary"], static["rows"]))
    add("")
    add("### Disruption re-planning")
    add("")
    add(f"Baseline: the MIP plan of each {rp['size']}-vessel instance. Two disruption types, "
        f"{len(rp['scenario_seeds'])} random scenarios each per instance. Delay: one vessel arrives "
        f"{dis['delay_hours'][0]} to {dis['delay_hours'][1]} h late, known {dis['notice_hours']} h before its "
        f"original ETA. Breakdown: {dis['cranes_lost']} crane is out for {dis['breakdown_hours'][0]} to "
        f"{dis['breakdown_hours'][1]} h. Vessels already being worked are frozen. The re-plan is solved with "
        f"the MIP ({rp['mip_time_limit_s']} s limit) for the cost above plus a penalty per hour of start-time "
        f"change, with a berth change counted as {rp['berth_change_hours']} such hours. "
        "Extra cost = cost after the disruption minus the baseline cost (penalty not included). "
        "Source: `results/replan.json`.")
    add("")
    add("| Disruption | Scenarios | Policy | Extra cost | Start shift h | Berth changes |")
    add("|---|---|---|---|---|---|")
    for e in rep["summary"]:
        add(f"| {e['kind']} | {e['scenarios']} | right-shift repair | "
            f"{_pm(e['right_shift_extra_cost_mean'], e['right_shift_extra_cost_ci_half'])} | "
            f"{_f(e['right_shift_shift_hours_mean'])} | {_f(0)} |")
        for p in e["by_penalty"]:
            add(f"| {e['kind']} | {e['scenarios']} | re-optimise, penalty {p['shift_penalty']} | "
                f"{_pm(p['extra_cost_mean'], p['extra_cost_ci_half'])} | {_f(p['shift_hours_mean'])} | "
                f"{_f(p['berth_changes_mean'])} |")
    add("")
    for e in rep["summary"]:
        add(f"- {e['kind']}: ALNS re-planning reached the MIP objective at penalty "
            f"{rp['shift_penalties'][1]} in {e['alns_matches_mip_at_penalty_1']} of {e['scenarios']} scenarios; "
            f"the crane loss had to be clamped to cranes already committed in {e['clamped_scenarios']} scenarios.")
    add("")
    pen = rp["shift_penalties"][1]
    for e in rep["summary"]:
        better, equal, worse, median = _replan_savings(rep["rows"], e["kind"], pen)
        add(f"- {e['kind']}: re-optimising at penalty {pen} was cheaper than right-shift repair in {better} of "
            f"{e['scenarios']} scenarios, equal in {equal} and dearer in {worse}; the median saving "
            f"was {_f(median)}.")
    add("")
    if all(r["baseline_optimal"] for r in rep["rows"]):
        add("Every baseline plan was proven optimal by the MIP in the run reported here.")
        add("")
    rr = _load("rerun_check.json")
    if rr:
        line = (f"Re-run check ({rr['date']}): `{rr['command']}` was run again from the same code. "
                + ("The summary table above came out identical. " if rr["summary_identical"] else
                   "The summary table above came out different. "))
        for d in rr["differences"]:
            line += (f"The only difference: for `{d['instance']}` the field `{d['field']}` went from "
                     f"{str(d['committed']).lower()} to {str(d['rerun']).lower()} ({d['note']}). ")
        add(line + "Source: `results/rerun_check.json`.")
        add("")
        slow = rr.get("slower_run")
        if slow:
            b = slow["baseline"]
            worst = max(slow["differences"], key=lambda d: d["rerun_extra_cost"] - d["committed_extra_cost"])
            others = [d for d in slow["differences"] if d is not worst and d["instance"] != b["instance"]]
            add(f"This table does depend on machine speed. In a slower run ({slow['date']}, other jobs running) "
                f"{slow['replans_different']} of the {slow['replans']} MIP re-plans came out different. For "
                f"`{b['instance']}` the time limit stopped the baseline at cost {b['rerun_cost']} instead of "
                f"{b['committed_cost']}; breakdown times are drawn from the baseline plan's length, so its scenarios "
                f"changed too. For `{worst['instance']}` one {worst['kind']} re-plan at penalty {worst['shift_penalty']} "
                f"hit its time limit with an extra cost of {worst['rerun_extra_cost']} instead of "
                f"{worst['committed_extra_cost']}, worse than right-shift repair: a time-limited re-plan is not "
                "guaranteed to be good. " + "".join(
                    f"Another `{d['instance']}` {d['kind']} re-plan, at penalty {d['shift_penalty']}, ended at "
                    f"{d['rerun_extra_cost']} instead of {d['committed_extra_cost']}. " for d in others)
                + f"The other {len(slow['instances_identical'])} instances were identical. Same source file.")
            add("")
    add("Extra cost can be negative after a delay: waiting is counted from the vessel's new arrival time, so a "
        "vessel that would have waited at anchor anyway records fewer waiting hours. Scenarios from the same "
        "instance share a baseline, so the intervals treat them as more independent than they are.")
    add("")
    add("## Shift brief")
    add("")
    add(f"Template brief for the MIP plan of `{brief['instance']}` (`results/brief_example.json`). "
        "Narrative numbers are filled from the KPIs through named placeholders, then the finished text "
        "is checked: every narrative number must be a KPI value and every plan line must equal the schedule.")
    add("")
    add("```text")
    add(brief["text"].rstrip("\n"))
    add("```")
    add("")
    if llm_v1:
        add(f"Local language model, first run (optional, Ollama `{llm_v1['model']}`, not used in tests or CI): "
            f"for {llm_v1['schedules']} schedules the model was asked to write the narrative with placeholders "
            "only, with the original prompt and only the first two rules (no digits, no unknown fields); the "
            "retry repeated the same request at `temperature=0`. "
            f"{llm_v1['accepted_first_try']} narratives passed at the first attempt, "
            f"{llm_v1['accepted_after_retry']} after the retry, and {llm_v1['fell_back']} fell back to the "
            f"template. {llm_v1['final_check_passed']} of {llm_v1['schedules']} final briefs passed the number "
            "check. " + _llm_reasons(llm_v1) + "Source: `results/llm_brief_v1.json`.")
        add("")
        add("These counts are not independent trials. The prompt lists only the field names, never the values, so "
            f"all {llm_v1['schedules']} schedules sent the model the same request: the first run returned "
            f"{_distinct(llm_v1['rows'], 0)} different texts at the first attempt and "
            f"{_distinct(llm_v1['rows'], 1)} at the retry. The same holds for the second round below, where the "
            "column \"Different texts\" gives the count per attempt.")
        add("")
        add("Reading those texts, and a few probe answers, showed more failure kinds that the first two rules "
            "cannot see: numbers written as words, invented vessel and carrier names, and a field put where a "
            "different quantity belongs (a makespan filled with the late hours). Three rules were then added to "
            "`fill`: no number words, no capitalised names inside a sentence, and every field within eight words "
            "before or three words after a word that names it. `check_brief` repeats the first two on the finished "
            "text; it cannot repeat the third, because the placeholders are gone by then. The prompt now states these "
            "rules, a retry passes the rejection reason back to the model at `temperature=0.7`, and an option "
            "constrains decoding with a JSON schema whose pattern allows no digits and no unknown fields. All of "
            "this was designed after seeing the first run, so the table below is a second round, not a blind "
            "result. Each configuration was run once.")
        add("")
    if llm and llm.get("runs"):
        add("| Model | Decoding | Different texts (first try, retry) | Passed at first try | Passed after retry | Fell back to template "
            "| Final check passed | Rejection reasons (attempts) |")
        add("|---|---|---|---|---|---|---|---|")
        for r in llm["runs"]:
            reasons = "; ".join(f"{k}: {v}" for k, v in sorted(r["rejection_reasons"].items(),
                                                                key=lambda kv: (-kv[1], kv[0]))) or "none"
            add(f"| `{r['model']}` | {r['decoding']} | {_distinct(r['rows'], 0)}, {_distinct(r['rows'], 1)} | "
                f"{r['accepted_first_try']} of {r['schedules']} | "
                f"{r['accepted_after_retry']} | {r['fell_back']} | {r['final_check_passed']} of "
                f"{r['schedules']} | {reasons} |")
        add("")
        for r in llm["runs"]:
            a = r.get("audit") or {}
            if a.get("accepted"):
                add("")
                add(f"Reading the {a['accepted']} accepted narratives of `{r['model']}` ({r['decoding']}) after the "
                    f"run (different texts among them: {_distinct(r['rows'], 0)}): "
                    f"{a['calls_a_total_an_average']} of them call a total an average (for example \"average wait "
                    "times\" for the total waiting hours). No rule catches this, so passing the rules does not make a "
                    "narrative correct. The count is now computed by `audit` in `scripts/llm_brief.py`.")
        add("")
        add("The field-position rule also rejects some acceptable sentences: a narrative that wrote that the late "
            "vessels \"are expected to contribute\" the late hours was rejected because no word naming late vessels "
            "sits close enough to the field. The template therefore stays the default brief; a model narrative "
            "would need a person or a stronger check before use. Every final brief is either an accepted narrative "
            "or the template, and both are checked. Source: `results/llm_brief.json`.")
    if not llm_v1 and not llm:
        add("No language model was run for this README. `scripts/llm_brief.py` can ask a local Ollama model "
            "for a narrative that uses placeholders only, then applies the same checks; the tests drive that path "
            "with a fake model, and CI never needs a model.")
    add("")
    add("## Tests")
    add("")
    add("`pytest` runs offline. It includes brute-force optimality checks on a hand-made instance, "
        "a check that every number in this README appears in `results/`, and a check that this file "
        "is what `scripts/build_readme.py` produces.")
    if mut:
        add("")
        add(f"Mutation testing (`scripts/mutation_test.py`): {mut['total']} planted bugs, each run against the "
            "whole suite in a scratch copy. Before scoring, the harness plants a control bug (every plan costs the "
            "same constant) and stops if the suite does not fail on it. "
            f"First run: {mut['first_run_killed']} of {mut['first_run_total']} killed. After adding tests aimed at "
            "the survivors"
            + (f", and {mut['total'] - mut['first_run_total']} more bugs for the stricter brief rules"
               if mut["total"] > mut["first_run_total"] else "")
            + f": {mut['killed']} of {mut['total']} killed. Source: `results/mutation.json`.")
        if mut["survivors"]:
            add("")
            add("Still surviving: " + "; ".join(mut["survivors"]) + ".")
    add("")
    add("## Reproduce")
    add("")
    add("```bash")
    add("python -m venv .venv")
    add(".venv/bin/pip install -r requirements.txt    # Windows: .venv\\Scripts\\pip")
    add(".venv/bin/python -m pytest")
    add(".venv/bin/python scripts/run_experiments.py  # rewrites data/instances and results")
    add(".venv/bin/python scripts/mutation_test.py")
    add(".venv/bin/python scripts/build_readme.py")
    add("```")
    add("")
    add("MIP runs that stop at the time limit depend on machine speed, so those rows, and the "
        "re-planning scenarios built on such a plan, can differ on another machine; instances, FCFS and ALNS costs are deterministic for the pinned versions.")
    add("")
    add("## Limitations")
    add("")
    add("- Synthetic instances only; distributions are assumptions, not calibrated to any terminal.")
    add("- Discrete berths and whole hours. No continuous quay, no tides or draft, no vessel-specific "
        "crane reach.")
    add("- Cranes are a pooled count per hour: crane positions, non-crossing and travel are ignored, "
        "and a vessel keeps one crane count for its whole stay.")
    add("- Yard and horizontal transport appear only through the preferred-berth distance cost.")
    add("- Deterministic handling times; disruptions are single events re-planned once, not a rolling "
        "or stochastic study.")
    add("- A breakdown never takes a crane from a vessel already being worked (capacity is clamped instead).")
    add("- The ALNS is weaker than the MIP wherever the MIP finishes. At the largest size the MIP often stops at "
        "its time limit, and sizes beyond that were not studied.")
    add("- Time-limited MIP rows depend on machine speed and load; the experiments ran on one machine while other "
        "jobs were running.")
    add("- Confidence intervals rest on few instances per size and are wide.")
    add("- The brief rules are heuristics: they reject numbers that are not schedule values, number words, "
        "capitalised names inside a sentence and fields far from a word naming them; they do not prove the "
        "wording is right.")
    add("")
    add("## Sources and licence")
    add("")
    add("Literature and data sets consulted, with what could not be verified: `docs/sources.md`. "
        "Code and generated instances are under the MIT licence (`LICENSE`).")
    add("")
    return "\n".join(L)


if __name__ == "__main__":
    (ROOT / "README.md").write_text(render(), encoding="utf-8", newline="\n")
    print("README.md written")
