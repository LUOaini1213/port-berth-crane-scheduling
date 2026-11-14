"""Optional: ask a local Ollama model for shift-brief narratives and check them.

Usage: python scripts/llm_brief.py MODEL [--constrained] [--no-think]
    (needs a running local Ollama; adds or replaces this configuration in results/llm_brief.json)
Not used by CI. The tests drive `brief_row` with a fake model instead of a real one.

The model only writes placeholder text; `fill` inserts the numbers and rejects literal digits,
unknown fields, numbers written as words, names that are not in the schedule and fields that sit
far from a word naming them. A rejected narrative gets one retry at a higher temperature with the
rejection reason passed back to the model; if that also fails the brief falls back to the template.
--constrained decodes against a JSON schema whose pattern allows no digits and no unknown fields.

The first run (gemma3:4b, original prompt, first two rules only, retry at temperature 0) is kept
unchanged in results/llm_brief_v1.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcap.brief import PROMPT_V2, check_brief, fill, ollama_narrative, template_brief  # noqa: E402
from bcap.core import Instance  # noqa: E402
from bcap.heuristics import fcfs  # noqa: E402
from bcap.mip import solve_mip  # noqa: E402

NAMES = [f"small_n08_s{s}" for s in range(1, 6)]
OUT = ROOT / "results" / "llm_brief.json"
# Found by reading the accepted texts after the second round: every KPI field is a total, so a narrative
# that calls one an average is wrong even though it passes every rule in `fill`.
TOTALS_AS_AVERAGE = re.compile(r"\b(average|mean|per vessel|each vessel)\b", re.I)


def brief_row(inst: Instance, sched: dict, narrator) -> dict:
    """narrator(inst, sched, attempt, feedback) -> placeholder narrative. Returns the record for one schedule."""
    row = {"attempts": []}
    text = None
    feedback = None
    for attempt in (0, 1):
        raw = narrator(inst, sched, attempt, feedback)
        try:
            text = fill(raw, inst, sched)
            row["attempts"].append({"attempt": attempt, "raw": raw, "accepted": True})
            break
        except ValueError as e:
            feedback = str(e)
            row["attempts"].append({"attempt": attempt, "raw": raw, "accepted": False, "reason": feedback})
    row["fell_back"] = text is None
    text = text or template_brief(inst, sched)
    row["final_check_errors"] = check_brief(text, inst, sched)
    row["final_text"] = text
    return row


def audit(rows: list) -> dict:
    accepted = [r for r in rows if not r["fell_back"]]
    wrong = [r for r in accepted if TOTALS_AS_AVERAGE.search(r["final_text"].split("Berth plan:")[0])]
    return {"accepted": len(accepted), "calls_a_total_an_average": len(wrong)}


def reason_kind(reason: str) -> str:
    return reason.split(":", 1)[0].strip()


def summarise(model: str, rows: list, decoding: str = "free") -> dict:
    reasons = Counter(reason_kind(a["reason"]) for r in rows for a in r["attempts"] if not a["accepted"])
    return {
        "model": model, "decoding": decoding, "schedules": len(rows),
        "accepted_first_try": sum(r["attempts"][0]["accepted"] for r in rows),
        "accepted_after_retry": sum(len(r["attempts"]) == 2 and r["attempts"][1]["accepted"] for r in rows),
        "fell_back": sum(r["fell_back"] for r in rows),
        "final_check_passed": sum(not r["final_check_errors"] for r in rows),
        "rejection_reasons": dict(sorted(reasons.items())),
        "audit": audit(rows),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--no-think", action="store_true", help="send think=false (for models that think by default)")
    args = ap.parse_args()
    think = False if args.no_think else None

    def narrator(inst, sched, attempt, feedback):
        return ollama_narrative(inst, sched, args.model, seed=attempt, temperature=0.0 if attempt == 0 else 0.7,
                                prompt=PROMPT_V2, constrained=args.constrained, think=think, feedback=feedback)

    rows = []
    for name in NAMES:
        inst = Instance.from_json((ROOT / "data" / "instances" / f"{name}.json").read_text(encoding="utf-8"))
        for solver, sched in (("fcfs", fcfs(inst)), ("mip", solve_mip(inst, time_limit=60)["schedule"])):
            row = {"instance": name, "solver": solver, **brief_row(inst, sched, narrator)}
            rows.append(row)
            print(name, solver, [a["accepted"] for a in row["attempts"]], flush=True)
    run = summarise(args.model, rows, "constrained" if args.constrained else "free")
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"runs": []}
    data["runs"] = [r for r in data["runs"] if (r["model"], r["decoding"]) != (run["model"], run["decoding"])]
    data["runs"].append(run)
    data["runs"].sort(key=lambda r: (r["model"], r["decoding"]))
    OUT.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
