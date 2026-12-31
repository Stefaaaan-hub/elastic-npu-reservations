"""Runs the case study: Table II, the counts of Section VI, and the data of Fig. 1.

    python scripts/evaluate.py [--missions 100] [--out results] [--workers 4]

Every method runs the same missions, once with random execution times ("uniform")
and once with every segment at its WCET ("wcet"). Runs in which servers use only
their budgets are audited. Writes evaluation.json and figure.json.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from npusim import audit
from npusim.drone import FRAME_US, PERIOD_US, SITUATIONS
from npusim.methods import LEVELS, METHODS, TABLES, build, uses_only_budgets

FIGURE_MISSION, FIGURE_CHANGE = 47, "approach"


def simulate(method: str, seed: int, exec_model: str):
    """Result, simulation, and execution log of one mission."""
    sim = build(method, seed, exec_model)
    sim.workload = log = audit.Log(sim.workload)
    return sim.run(), sim, log


def held(result, job, level: int) -> bool:
    """The function had at least the budget ``level`` from the release to the deadline."""
    changes = [(t, b) for t, s, b in result.budget_changes if s.startswith(f"{job.function}@npu")]
    at_release = [b for t, b in changes if t <= job.release_us][-1]
    later = [b for t, b in changes if job.release_us < t < job.deadline_us]
    return min([at_release, *later]) >= level


def count(jobs, done) -> list[int]:
    """[number of jobs for which ``done`` holds, number of jobs]"""
    jobs = list(jobs)
    return [sum(done(j) for j in jobs), len(jobs)]


def one(args) -> dict:
    method, seed, exec_model = args
    if uses_only_budgets(method):
        result, sim, log = simulate(method, seed, exec_model)
    else:
        sim = build(method, seed, exec_model)
        result, log = sim.run(), None
    hi = [j for j in result.jobs if j.hi]
    lo = [j for j in result.jobs if not j.hi]
    completed = lambda j: j.escalation_completed
    row = {"horizon_us": sim.horizon_us, "violations": len(result.violations),
           "npu_busy_us": sum(v for k, v in result.busy_us.items() if "@npu" in k),
           "hi_results": len(hi), "hi_late": sum(not j.on_time for j in hi),
           "escalations": {s: count((j for j in hi if j.escalated and j.situation == s), completed)
                           for s in SITUATIONS},
           "inspection_accuracy": st.mean(j.accuracy for j in lo if j.situation == "inspection")}
    if log is not None:
        esc = [j for j in hi if j.escalated and j.deadline_us <= sim.horizon_us]
        with_level = [held(result, j, LEVELS[j.function][1]) for j in esc]
        row["escalations_with_level"] = count((j for j, h in zip(esc, with_level) if h), completed)
        row["escalations_without_level"] = count((j for j, h in zip(esc, with_level) if not h),
                                                 completed)
        row["audit"] = {name: [c.checked, len(c.violations)] for name, c in
                        audit.check(sim, result, log, all_wcet=exec_model == "wcet").items()}
        release = {s.job.name: s.job.release_us for s in log.segments if s.job.function.hi}
        row["longest_response_us"] = max(log.first_result[name] - t for name, t in release.items()
                                         if name in log.first_result)
        row["changes_off_boundary"] = sum(t % PERIOD_US != 0 for t, _, _ in result.budget_changes)
    return row


def total(pairs) -> list[int]:
    first, second = zip(*pairs)
    return [sum(first), sum(second)]


def summarize(method: str, exec_model: str, rows: list[dict]) -> dict:
    per_situation = {s: total(r["escalations"][s] for r in rows) for s in SITUATIONS}
    per_mission = [total(r["escalations"].values()) for r in rows]
    done, all_ = total(per_mission)
    shares = [d / n for d, n in per_mission]
    out = {"method": method, "exec": exec_model, "missions": len(rows),
           "hours": sum(r["horizon_us"] for r in rows) / 3.6e9,
           "completed": {s: d / n for s, (d, n) in per_situation.items()},
           "completed_all": done / all_,
           "completed_all_ci95": 1.96 * st.stdev(shares) / math.sqrt(len(shares)),
           "escalations": {s: n for s, (_, n) in per_situation.items()},
           "inspection_accuracy": st.mean(r["inspection_accuracy"] for r in rows),
           "npu_load": sum(r["npu_busy_us"] for r in rows) / sum(r["horizon_us"] for r in rows)}
    out |= {k: sum(r[k] for r in rows) for k in ("hi_results", "hi_late", "violations")}
    if "audit" in rows[0]:
        out |= {k: total(r[k] for r in rows)
                for k in ("escalations_with_level", "escalations_without_level")}
        out["longest_response_us"] = max(r["longest_response_us"] for r in rows)
        out["changes_off_boundary"] = sum(r["changes_off_boundary"] for r in rows)
        out["audit"] = {name: total(r["audit"][name] for r in rows) for name in audit.CHECKS}
    return out


def figure_data() -> dict:
    """Budgets and escalations of one mission, and the NPU schedule around one change."""
    result, sim, log = simulate("elastic", FIGURE_MISSION, "uniform")
    change = next(p.start_us for p in sim.phases if p.situation == FIGURE_CHANGE)
    switch = min(t for t, _, _ in result.budget_changes if t >= change)
    shown = range(switch - FRAME_US, switch + FRAME_US)
    return {"mission": FIGURE_MISSION, "horizon_us": sim.horizon_us, "switch_us": switch,
            "levels_us": LEVELS,
            "phases": [[p.start_us, p.end_us, p.situation] for p in sim.phases],
            "budgets": [[t, s.split("@")[0], b] for t, s, b in result.budget_changes if "@npu" in s],
            "escalations": [[j.release_us, j.function, j.escalation_completed]
                            for j in result.jobs if j.escalated],
            "segments": sorted([s.start_us, s.end_us, s.job.function.name, s.network, s.index,
                                s.job.release_us]
                               for s in log.segments if s.resource == "npu0" and s.start_us in shown)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--missions", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "figure.json").write_text(json.dumps(figure_data()) + "\n")
    keys = [(m, e) for e in ("uniform", "wcet") for m in METHODS]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, [(m, k, e) for m, e in keys for k in range(a.missions)], chunksize=5))
    summary = [summarize(m, e, rows[i * a.missions:(i + 1) * a.missions])
               for i, (m, e) in enumerate(keys)]
    (a.out / "evaluation.json").write_text(
        json.dumps({"levels_us": LEVELS, "tables": TABLES, "rows": summary}, indent=1) + "\n")

    print(f"{'escalations completed (%)':33s}", *(f"{s:>10s}" for s in SITUATIONS), f"{'all':>8s}   late")
    for r in summary:
        print(f"{r['method']:24s} {r['exec']:8s}", *(f"{100 * r['completed'][s]:10.1f}" for s in SITUATIONS),
              f"{100 * r['completed_all']:8.1f} {r['hi_late']:6d} of {r['hi_results']}")


if __name__ == "__main__":
    main()
