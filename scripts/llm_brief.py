"""Optional: ask a local Ollama model for shift-brief narratives and check them.

Usage: python scripts/llm_brief.py MODEL      (needs a running local Ollama; writes results/llm_brief.json)
Not used by CI. The tests drive `brief_row` with a fake model instead of a real one.
The model only writes placeholder text; `fill` inserts the numbers and rejects literal digits or
unknown fields, and `check_brief` re-checks the finished brief. A rejected narrative gets one
retry with another sampling seed, then the brief falls back to the template.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcap.brief import check_brief, fill, ollama_narrative, template_brief  # noqa: E402
from bcap.core import Instance  # noqa: E402
from bcap.heuristics import fcfs  # noqa: E402
from bcap.mip import solve_mip  # noqa: E402

NAMES = [f"small_n08_s{s}" for s in range(1, 6)]


def brief_row(inst: Instance, sched: dict, narrator) -> dict:
    """narrator(inst, sched, seed) -> placeholder narrative. Returns the record for one schedule."""
    row = {"attempts": []}
    text = None
    for seed in (0, 1):
        raw = narrator(inst, sched, seed)
        try:
            text = fill(raw, inst, sched)
            row["attempts"].append({"seed": seed, "raw": raw, "accepted": True})
            break
        except ValueError as e:
            row["attempts"].append({"seed": seed, "raw": raw, "accepted": False, "reason": str(e)})
    row["fell_back"] = text is None
    text = text or template_brief(inst, sched)
    row["final_check_errors"] = check_brief(text, inst, sched)
    row["final_text"] = text
    return row


def summarise(model: str, rows: list) -> dict:
    return {
        "model": model, "schedules": len(rows),
        "accepted_first_try": sum(r["attempts"][0]["accepted"] for r in rows),
        "accepted_after_retry": sum(len(r["attempts"]) == 2 and r["attempts"][1]["accepted"] for r in rows),
        "fell_back": sum(r["fell_back"] for r in rows),
        "final_check_passed": sum(not r["final_check_errors"] for r in rows),
        "rows": rows,
    }


def main(model: str) -> None:
    def narrator(inst, sched, seed):
        return ollama_narrative(inst, sched, model, seed=seed)

    rows = []
    for name in NAMES:
        inst = Instance.from_json((ROOT / "data" / "instances" / f"{name}.json").read_text(encoding="utf-8"))
        for solver, sched in (("fcfs", fcfs(inst)), ("mip", solve_mip(inst, time_limit=60)["schedule"])):
            row = {"instance": name, "solver": solver, **brief_row(inst, sched, narrator)}
            rows.append(row)
            print(name, solver, [a["accepted"] for a in row["attempts"]], flush=True)
    (ROOT / "results" / "llm_brief.json").write_text(json.dumps(summarise(model, rows), indent=1, sort_keys=True)
                                                    + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1])
