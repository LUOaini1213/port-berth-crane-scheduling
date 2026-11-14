"""Plant one bug at a time in a temporary copy of the repo and check that pytest fails.

Usage: python scripts/mutation_test.py            (writes results/mutation.json)
The first recorded run is kept in the file as first_run_*; later runs update the final counts.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C, H, M, R, B, G = ("src/bcap/core.py", "src/bcap/heuristics.py", "src/bcap/mip.py",
                    "src/bcap/replan.py", "src/bcap/brief.py", "src/bcap/generator.py")
S = "scripts/llm_brief.py"

MUTANTS = [
    (C, "v.workload / q ** self.interference", "v.workload / q", "no crane interference"),
    (C, "if v.length <= L]", "if v.length < L]", "berth length off by one"),
    (C, "late = max(0, end - v.due)", "late = max(0, start - v.due)", "tardiness from start time"),
    (C, '"wait": v.weight * inst.c_wait * wait', '"wait": inst.c_wait * wait', "waiting cost ignores weight"),
    (C, "inst.c_berth * abs(berth - v.pref_berth),", "inst.c_berth * (berth - v.pref_berth),",
     "signed berth distance"),
    (C, "            if s < v.arrival:", "            if s < v.arrival - 1:", "arrival check off by one"),
    (C, "if (occ > 1).any():", "if (occ > 2).any():", "berth double-booking tolerated"),
    (C, "over = used > np.asarray(inst.cranes)", "over = used > np.asarray(inst.cranes) + 1",
     "crane capacity check off by one"),
    (C, "        used[s:e] += q", "        used[s:e] += 1", "crane check counts vessels not cranes"),
    (C, "            cost[t + p > T] = INF", "            cost[t + p > T + 1] = INF", "horizon off by one"),
    (C, "self.c_shift * np.abs(t - s0)", "self.c_shift * (t - s0)", "earlier starts rewarded"),
    (C, "cost[t < max(v.arrival, self.earliest)] = INF", "cost[t < v.arrival] = INF",
     "re-plan may change the past"),
    (C, "np.cumsum(self.free < q)", "np.cumsum(self.free < q - 1)", "one crane too few required"),
    (C, "        self.free[s:e] += q", "        self.free[s:e] += 0", "removed vessel keeps cranes"),
    (C, 'n_late += c["late_h"] > 0', 'n_late += c["late_h"] >= 0', "every vessel counted late"),
    (C, "busy_berth_h / (span * len(inst.berth_lengths))", "busy_berth_h / span", "occupancy per berth dropped"),
    (H, "key=lambda v: (v.arrival, v.id)):", "key=lambda v: (-v.arrival, v.id)):", "FCFS order reversed"),
    (H, "movable = [v for v in inst.vessels if v.id not in cm.frozen]\n    board", "movable = list(inst.vessels)\n    board",
     "ALNS moves frozen vessels"),
    (H, "if new < best_cost - 1e-9:", "if new > best_cost + 1e-9:", "ALNS keeps worse as best"),
    (H, "if bias else opts[0]", "if bias else opts[-1]", "greedy insert takes worst option"),
    (M, "                        vals.append(q)", "                        vals.append(1)",
     "MIP crane rows count vessels"),
    (M, "lo = np.concatenate((np.ones(n),", "lo = np.concatenate((np.zeros(n),", "MIP may skip vessels"),
    (M, "for h in range(t, t + p):", "for h in range(t, t + p - 1):", "MIP frees berth an hour early"),
    (M, "hi = np.concatenate((np.ones(n), np.ones(B * T),", "hi = np.concatenate((np.ones(n), 2 * np.ones(B * T),",
     "MIP allows two vessels per berth"),
    (R, "baseline.items() if s < d.t0)", "baseline.items() if s <= d.t0)", "frozen set off by one"),
    (R, "arrival=v.arrival + d.hours", "arrival=v.arrival - d.hours", "delay applied backwards"),
    (R, "cranes[t] = max(want, int(held[t]))", "cranes[t] = want", "breakdown clamp removed"),
    (R, "ok[:max(s0, v.arrival, t0)] = False", "ok[:max(v.arrival, t0)] = False", "right-shift may start earlier"),
    (R, "sched[v][0] != baseline[v][0]", "sched[v][0] == baseline[v][0]", "berth changes inverted"),
    (R, "frozen, earliest=t0)", "frozen, earliest=0)", "re-plan ignores the current time"),
    (R, "4 + int(rng.random() * 9))", "4 + int(rng.random() * 20))", "delay range widened"),
    (R, "range(d.t0, min(out.horizon, d.t0 + d.hours))", "range(d.t0, min(out.horizon, d.t0 + d.hours + 1))",
     "breakdown lasts an hour longer"),
    (B, "        if num not in allowed:", "        if False:", "narrative numbers unchecked"),
    (B, "if seen.get(v.id) != want:", "if seen.get(v.id) is None:", "plan lines not compared"),
    (B, 'if re.search(r"\\d", narrative):', "if False:", "literal digits allowed"),
    (B, "berth {b + 1} |", "berth {b} |", "berth label off by one"),
    (B, "for vid in sorted(set(seen) - {v.id for v in inst.vessels}):", "for vid in []:",
     "unknown vessels in brief accepted"),
    (G, "probe.duration(v, qmax)))", "probe.duration(v, qmin)))", "due time from slowest handling"),
    (G, "t += -math.log(1.0 - rng.random()) * mean_gap", "t += mean_gap", "arrivals evenly spaced"),
    # added with the stricter brief rules (second LLM round)
    (B, "    words = number_words(narrative)\n    if words:", "    words = number_words(narrative)\n    if False:",
     "number words allowed in a narrative"),
    (B, "    names = stray_names(narrative)\n    if names:", "    names = stray_names(narrative)\n    if False:",
     "invented names allowed in a narrative"),
    (B, "if stems and not any(w.startswith(st) for w in near for st in stems):", "if False:",
     "fields accepted anywhere"),
    (B, "WINDOW_BEFORE, WINDOW_AFTER = 8, 3", "WINDOW_BEFORE, WINDOW_AFTER = 80, 30", "anchor window widened"),
    (B, "if w[0].isupper() and not w.isupper())", "if w[0].isupper())", "acronyms counted as names"),
    (B, 'alternatives = "|".join(sorted(names))', 'alternatives = r"\\w+"', "schema allows any field name"),
    (B, "    for word in number_words(narrative):", "    for word in []:", "final check ignores number words"),
    (B, "    for name in stray_names(narrative):", "    for name in []:", "final check ignores names"),
    (S, "raw = narrator(inst, sched, attempt, feedback)", "raw = narrator(inst, sched, attempt, None)",
     "retry gets no rejection reason"),
    (S, 'r["final_text"].split("Berth plan:")[0])]', 'r["final_text"])]', "audit reads the plan lines too"),
]


# Control: an obviously wrong cost. If the harness does not see the suite fail on this,
# the harness itself is broken and no score is reported.
CONTROL = (C, '"cost": tot["wait"] + tot["late"] + tot["berth"],', '"cost": -1,', "control: cost always -1")


def plant(work: Path, rel: str, old: str, new: str) -> str:
    """Write the mutant into the copy; return the original source."""
    path = work / rel
    src = path.read_text(encoding="utf-8")
    if src.count(old) != 1:
        raise SystemExit(f"pattern found {src.count(old)} times in {rel}: {old!r}; aborting")
    path.write_text(src.replace(old, new), encoding="utf-8", newline="\n")
    return src


def run_pytest(folder: Path) -> bool:
    """True if the suite passes in `folder`."""
    proc = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q"], cwd=folder,
                          capture_output=True, text=True, timeout=900)
    return proc.returncode == 0


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="bcap_mut_"))
    try:
        work = tmp / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__",
                                                                  ".pytest_cache"))
        if not run_pytest(work):
            print("baseline test suite fails; aborting")
            return 2
        src = plant(work, *CONTROL[:3])
        control_killed = not run_pytest(work)
        (work / CONTROL[0]).write_text(src, encoding="utf-8", newline="\n")
        if not control_killed or not run_pytest(work):
            print("control mutant was not detected or the restore failed; harness broken, aborting")
            return 2
        print("control mutant killed; baseline passes again", flush=True)
        rows = []
        for i, (rel, old, new, what) in enumerate(MUTANTS, 1):
            path = work / rel
            src = plant(work, rel, old, new)
            try:
                killed = not run_pytest(work)
            except subprocess.TimeoutExpired:
                killed = True
            finally:
                path.write_text(src, encoding="utf-8", newline="\n")
            rows.append({"id": i, "file": rel, "bug": what, "killed": killed})
            print(f"{i:2d} {'killed  ' if killed else 'SURVIVED'} {rel}: {what}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out_path = ROOT / "results" / "mutation.json"
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    killed = sum(r["killed"] for r in rows)
    out = {
        "total": len(rows), "killed": killed, "control_killed": control_killed,
        "survivors": [r["bug"] for r in rows if not r["killed"]],
        "first_run_total": prev.get("first_run_total", len(rows)),
        "first_run_killed": prev.get("first_run_killed", killed),
        "first_run_survivors": prev.get("first_run_survivors", [r["bug"] for r in rows if not r["killed"]]),
        "mutants": rows,
    }
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"killed {killed} of {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
