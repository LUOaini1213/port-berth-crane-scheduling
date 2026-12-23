# Berth allocation and quay crane assignment with disruption re-planning

Personal project on generated instances; not a real terminal's data or system.

All instances here come from the documented random generator in this repository. No public benchmark set and no real port data are used (see `docs/sources.md`).

In short:

- Built: an exact MIP, an ALNS heuristic and a first-come-first-served (FCFS) rule for berth and crane planning, plus re-planning after a disruption.
- Exact against heuristic: the MIP proved optimality on 21 of 25 instances. The mean ALNS gap to the MIP plan is 0.5 ± 1.4 % at 8 vessels and 25.7 ± 54.1 % at 40, where the MIP plan is itself proven optimal on only 2 of 5 instances.
- Against FCFS, summed cost falls by 13.9 to 48.1 % with the MIP and by 12.3 to 39.1 % with the ALNS, depending on size.
- Mean extra cost of a disruption, re-optimising with a small stability penalty against only pushing starts later: 16.4 against 65.2 after a delay (cheaper in 4 of 10 scenarios, equal in 6); 35.9 against 110.2 after a breakdown (cheaper in 6 of 10 scenarios, equal in 4).
- Main limits: generated data only, 5 instances per size (hence the wide intervals), cranes pooled per hour without positions, single disruptions. At the largest size neither method is shown to be close to optimal. MIP runs and re-plans that hit a time limit can come out differently, and worse, on a slower machine or with other package versions.

## What it does

- Plans which berth each vessel uses, when it starts, and how many quay cranes it gets.
- Solves small cases exactly with a mixed-integer program (HiGHS) and compares a first-come-first-served rule and an ALNS metaheuristic against it.
- Re-plans after a late vessel or a crane breakdown, with a penalty for changing the published plan, and reports what the disruption costs.
- Writes a plain-language shift brief whose numbers are checked against the schedule.

## Glossary

| Term | Meaning here |
|---|---|
| Berth | A stretch of quay where one vessel is moored and worked. |
| Quay crane (QC) | Ship-to-shore crane that loads and unloads containers. |
| BAP | Berth allocation problem: choose a berth and a berthing time for each vessel. |
| QCAP | Quay crane assignment problem: choose how many cranes serve each vessel. |
| ETA | Expected time of arrival; a vessel cannot berth earlier. |
| Handling time | Hours at berth; shorter with more cranes, with diminishing returns because neighbouring cranes interfere. |
| Waiting time | Hours between arrival and berthing. |
| Tardiness | Hours a vessel leaves after its requested departure time. |
| Preferred berth | Berth closest to the yard blocks holding the vessel's containers; berthing elsewhere means longer horizontal transport between quay and yard. |
| Yard | Storage area where containers are stacked between ship and gate. |
| Horizontal transport | Trucks or automated vehicles moving containers between quay and yard. |
| Berth occupancy | Share of berth-hours in use up to the last departure. |
| Crane utilisation | Share of available crane-hours in use up to the last departure. |
| FCFS | First come, first served. |
| ALNS | Adaptive large neighbourhood search: repeatedly remove some vessels from the plan and re-insert them, learning which removal and insertion rules work. |
| Right-shift repair | After a disruption keep berth, cranes and order; only push start times later. |
| Stability penalty | Cost for moving a vessel away from the published start time or berth. |

## Model

Discrete berths, hourly time steps, one crane count per vessel for its whole stay. Handling time is workload / cranes^0.9 rounded up. Constraints: a vessel fits its berth, starts at or after arrival, one vessel per berth per hour, and the cranes in use never exceed the cranes available in that hour.

Cost = priority weight × (1 × waiting hours + 3 × tardiness hours) + 2 × berths away from the preferred berth.

- `src/bcap/mip.py`: time-indexed MIP, one binary per (vessel, berth, crane count, start hour).
- `src/bcap/heuristics.py`: FCFS rule and ALNS (random, worst and time-related removal; greedy, crane-priced, randomised and regret insertion; simulated-annealing acceptance).
- `src/bcap/replan.py`: disruptions, right-shift repair, re-optimisation.
- `src/bcap/brief.py`: shift brief and its number check.

## Data

25 generated instances are committed in `data/instances/` with their hashes in `data/instances/SHA256SUMS.json`; a test regenerates each one and compares.

| Vessel class | Share % | Length m | Workload crane-hours | Cranes | Weight |
|---|---|---|---|---|---|
| feeder | 50 | 100 to 190 | 6 to 14 | 1 to 2 | 1 |
| medium | 30 | 200 to 290 | 15 to 30 | 1 to 3 | 2 |
| large | 20 | 300 to 390 | 30 to 54 | 2 to 4 | 3 |

- Terminal `large` (20, 40 vessels): berths of 200, 300, 400, 400 m, 7 cranes.
- Terminal `small` (8, 10, 12 vessels): berths of 200, 300, 400 m, 5 cranes.
- Arrivals: exponential gaps sized for a crane load factor of 0.8. Requested departure: arrival + fastest handling time × a slack drawn from 1.3 to 2.0.

## Results

Each size has 5 instances. ALNS is run with 5 seeds and 6000 iterations per instance. The MIP has a 120 s limit. Gaps are relative to the MIP solution, except the ALNS gap to the MIP bound, which is relative to that bound; ± is the half-width of a 95% t-interval across instances (each instance contributes its mean over seeds). Source: `results/static.json`.

| Vessels | MIP proven optimal | MIP mean s | MIP worst gap to bound % | FCFS gap % | ALNS mean gap % | ALNS best-of-seeds gap % | ALNS mean gap to MIP bound % | ALNS best ≤ MIP | ALNS mean s |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 5 of 5 | 11.1 | 0.0 | 135.3 ± 227.8 | 0.5 ± 1.4 | 0.5 | 0.5 | 4 of 5 | 13.7 |
| 10 | 5 of 5 | 8.3 | 0.0 | 83.2 ± 90.5 | 1.4 ± 2.9 | 0.8 | 1.4 | 3 of 5 | 12.8 |
| 12 | 5 of 5 | 21.7 | 0.0 | 91.9 ± 83.7 | 5.5 ± 10.6 | 4.7 | 5.5 | 3 of 5 | 11.4 |
| 20 | 4 of 5 | 49.4 | 2.4 | 120.2 ± 95.1 | 10.8 ± 12.9 | 6.5 | 11.4 | 2 of 5 | 22.2 |
| 40 | 2 of 5 | 83.0 | 50.7 | 85.3 ± 71.4 | 25.7 ± 54.1 | 15.7 | 54.2 | 3 of 5 | 22.2 |

Total cost saved against FCFS (sum over the instances of a size):

| Vessels | MIP saving % | ALNS saving % |
|---|---|---|
| 8 | 13.9 | 12.3 |
| 10 | 16.5 | 14.5 |
| 12 | 21.5 | 18.2 |
| 20 | 48.1 | 39.1 |
| 40 | 31.3 | 30.7 |

Reading: the MIP proved optimality on every instance up to 12 vessels. The mean ALNS gap to the MIP grows from 0.5 % at 8 vessels to 25.7 % at 40 vessels, and its confidence interval widens with size. With 5 instances per size every one of these intervals includes zero, so the growth is a pattern in the means, not an established trend; the larger sizes also use the larger terminal. At 40 vessels the MIP proved optimality on only 2 of 5 instances within the limit and its worst remaining gap to its own bound was 50.7 %. The ALNS mean beat the MIP incumbent on 1 of the 5 instances, but the ALNS mean is 54.2 % above the MIP lower bound on average, so at that size neither method is shown to be close to optimal. The ALNS starts from the FCFS plan and never returns a worse one. The MIP plan was also no worse than FCFS on every instance. The FCFS gap in percent is inflated by instances whose optimal cost is very small; the saving on summed cost above is the steadier comparison. Per-instance rows, seeds and bounds are in the results file.

### Disruption re-planning

Baseline: the MIP plan of each 20-vessel instance. Two disruption types, 2 random scenarios each per instance. Delay: one vessel arrives 4 to 12 h late, known 4 h before its original ETA. Breakdown: 1 crane is out for 12 to 24 h. Vessels already being worked are frozen. The re-plan is solved with the MIP (60 s limit) for the cost above plus a penalty per hour of start-time change, with a berth change counted as 4 such hours. Extra cost = cost after the disruption minus the baseline cost (penalty not included). Source: `results/replan.json`.

| Disruption | Scenarios | Policy | Extra cost | Start shift h | Berth changes |
|---|---|---|---|---|---|
| delay | 10 | right-shift repair | 65.2 ± 79.6 | 13.3 | 0.0 |
| delay | 10 | re-optimise, penalty 0 | 13.5 ± 14.8 | 13.6 | 2.4 |
| delay | 10 | re-optimise, penalty 1 | 16.4 ± 16.1 | 9.6 | 0.1 |
| delay | 10 | re-optimise, penalty 3 | 16.9 ± 16.1 | 9.3 | 0.1 |
| breakdown | 10 | right-shift repair | 110.2 ± 83.9 | 17.7 | 0.0 |
| breakdown | 10 | re-optimise, penalty 0 | 31.0 ± 25.1 | 20.7 | 3.6 |
| breakdown | 10 | re-optimise, penalty 1 | 35.9 ± 27.9 | 8.0 | 0.5 |
| breakdown | 10 | re-optimise, penalty 3 | 40.8 ± 32.9 | 6.7 | 0.2 |

- delay: ALNS re-planning reached the MIP objective at penalty 1 in 7 of 10 scenarios; the crane loss had to be clamped to cranes already committed in 0 scenarios.
- breakdown: ALNS re-planning reached the MIP objective at penalty 1 in 7 of 10 scenarios; the crane loss had to be clamped to cranes already committed in 6 scenarios.

- delay: re-optimising at penalty 1 was cheaper than right-shift repair in 4 of 10 scenarios, equal in 6 and dearer in 0; the median saving was 0.0.
- breakdown: re-optimising at penalty 1 was cheaper than right-shift repair in 6 of 10 scenarios, equal in 4 and dearer in 0; the median saving was 45.0.

Every baseline plan was proven optimal by the MIP in the run reported here.

Re-run check (2026-11-15): `python scripts/run_experiments.py replan` was run again from the same code. The summary table above came out identical. The only difference: for `large_n20_s4` the field `baseline_optimal` went from true to false (same baseline cost 1048; in the re-run the MIP stopped at the 120 s limit before proving optimality). Source: `results/rerun_check.json`.

This table does depend on machine speed. In a slower run (2026-12-23, other jobs running) 12 of the 60 MIP re-plans came out different. For `large_n20_s4` the time limit stopped the baseline at cost 1050 instead of 1048; breakdown times are drawn from the baseline plan's length, so its scenarios changed too. For `large_n20_s1` one delay re-plan at penalty 3 hit its time limit with an extra cost of 454 instead of 50, worse than right-shift repair: a time-limited re-plan is not guaranteed to be good. Another `large_n20_s1` delay re-plan, at penalty 0, ended at 47 instead of 45. The other 3 instances were identical. Same source file.

Extra cost can be negative after a delay: waiting is counted from the vessel's new arrival time, so a vessel that would have waited at anchor anyway records fewer waiting hours. Scenarios from the same instance share a baseline, so the intervals treat them as more independent than they are.

## Shift brief

Template brief for the MIP plan of `small_n08_s1` (`results/brief_example.json`). Narrative numbers are filled from the KPIs through named placeholders, then the finished text is checked: every narrative number must be a KPI value and every plan line must equal the schedule.

```text
This plan covers 8 vessels on 3 berths and finishes at hour 51. Vessels wait 34 hours in total before berthing. 4 vessels leave after their requested departure, 18 hours late in total. Berth occupancy is 55.6 percent and crane utilisation is 68.2 percent. The weighted plan cost is 189.

Berth plan:
V00 | berth 2 | start h9 | end h14 | 2 cranes
V01 | berth 2 | start h17 | end h23 | 3 cranes
V03 | berth 3 | start h17 | end h41 | 2 cranes
V04 | berth 2 | start h23 | end h27 | 2 cranes
V05 | berth 1 | start h23 | end h33 | 1 crane
V02 | berth 2 | start h27 | end h41 | 2 cranes
V07 | berth 1 | start h33 | end h45 | 1 crane
V06 | berth 3 | start h41 | end h51 | 4 cranes
```

Local language model, first run (optional, Ollama `gemma3:4b`, not used in tests or CI): for 10 schedules the model was asked to write the narrative with placeholders only, with the original prompt and only the first two rules (no digits, no unknown fields); the retry repeated the same request at `temperature=0`. 0 narratives passed at the first attempt, 0 after the retry, and 10 fell back to the template. 10 of 10 final briefs passed the number check. 20 of the 20 rejected attempts used placeholder names that are not KPI fields (for example `{Alpha}`), so with this model every brief fell back to the template. Source: `results/llm_brief_v1.json`.

These counts are not independent trials. The prompt lists only the field names, never the values, so all 10 schedules sent the model the same request: the first run returned 2 different texts at the first attempt and 1 at the retry. The same holds for the second round below, where the column "Different texts" gives the count per attempt.

Reading those texts, and a few probe answers, showed more failure kinds that the first two rules cannot see: numbers written as words, invented vessel and carrier names, and a field put where a different quantity belongs (a makespan filled with the late hours). Three rules were then added to `fill`: no number words, no capitalised names inside a sentence, and every field within eight words before or three words after a word that names it. `check_brief` repeats the first two on the finished text; it cannot repeat the third, because the placeholders are gone by then. The prompt now states these rules, a retry passes the rejection reason back to the model at `temperature=0.7`, and an option constrains decoding with a JSON schema whose pattern allows no digits and no unknown fields. All of this was designed after seeing the first run, so the table below is a second round, not a blind result. Each configuration was run once.

| Model | Decoding | Different texts (first try, retry) | Passed at first try | Passed after retry | Fell back to template | Final check passed | Rejection reasons (attempts) |
|---|---|---|---|---|---|---|---|
| `gemma3:4b` | constrained | 1, 1 | 0 of 10 | 0 | 10 | 10 of 10 | field not next to a matching word: 20 |
| `gemma3:4b` | free | 1, 1 | 0 of 10 | 0 | 10 | 10 of 10 | field not next to a matching word: 20 |
| `qwen3.5:4b` | constrained | 1, 0 | 10 of 10 | 0 | 0 | 10 of 10 | none |
| `qwen3.5:4b` | free | 1, 1 | 0 of 10 | 0 | 10 | 10 of 10 | field not next to a matching word: 10; number words: 10 |


Reading the 10 accepted narratives of `qwen3.5:4b` (constrained) after the run (different texts among them: 1): 10 of them call a total an average (for example "average wait times" for the total waiting hours). No rule catches this, so passing the rules does not make a narrative correct. The count is now computed by `audit` in `scripts/llm_brief.py`.

The field-position rule also rejects some acceptable sentences: a narrative that wrote that the late vessels "are expected to contribute" the late hours was rejected because no word naming late vessels sits close enough to the field. The template therefore stays the default brief; a model narrative would need a person or a stronger check before use. Every final brief is either an accepted narrative or the template, and both are checked. Source: `results/llm_brief.json`.

## Tests

`pytest` runs offline. It includes brute-force optimality checks on a hand-made instance, a check that every number in this README appears in `results/`, and a check that this file is what `scripts/build_readme.py` produces.

Mutation testing (`scripts/mutation_test.py`): 49 planted bugs, each run against the whole suite in a scratch copy. Before scoring, the harness plants a control bug (every plan costs the same constant) and stops if the suite does not fail on it. First run: 33 of 39 killed. After adding tests aimed at the survivors, and 10 more bugs for the stricter brief rules: 49 of 49 killed. Source: `results/mutation.json`.

## Reproduce

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt    # Windows: .venv\Scripts\pip
.venv/bin/python -m pytest
.venv/bin/python scripts/run_experiments.py  # rewrites data/instances and results
.venv/bin/python scripts/mutation_test.py
.venv/bin/python scripts/build_readme.py
```

MIP runs that stop at the time limit depend on machine speed, so those rows, and the re-planning scenarios built on such a plan, can differ on another machine; instances, FCFS and ALNS costs are deterministic for the pinned versions.

## Limitations

- Synthetic instances only; distributions are assumptions, not calibrated to any terminal.
- Discrete berths and whole hours. No continuous quay, no tides or draft, no vessel-specific crane reach.
- Cranes are a pooled count per hour: crane positions, non-crossing and travel are ignored, and a vessel keeps one crane count for its whole stay.
- Yard and horizontal transport appear only through the preferred-berth distance cost.
- Deterministic handling times; disruptions are single events re-planned once, not a rolling or stochastic study.
- A breakdown never takes a crane from a vessel already being worked (capacity is clamped instead).
- The ALNS is weaker than the MIP wherever the MIP finishes. At the largest size the MIP often stops at its time limit, and sizes beyond that were not studied.
- Time-limited MIP rows depend on machine speed and load; the experiments ran on one machine while other jobs were running.
- Confidence intervals rest on few instances per size and are wide.
- The brief rules are heuristics: they reject numbers that are not schedule values, number words, capitalised names inside a sentence and fields far from a word naming them; they do not prove the wording is right.

## Sources and licence

Literature and data sets consulted, with what could not be verified: `docs/sources.md`. Code and generated instances are under the MIT licence (`LICENSE`).
