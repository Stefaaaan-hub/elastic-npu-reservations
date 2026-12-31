"""Runs the case study: Table II, the counts of Section VI, and the data of Fig. 1.

    python scripts/evaluate.py [--missions 100] [--out results] [--workers 4]

Every method runs the same missions with the same escalations, once for each model
of the execution times: "uniform" (independent for every segment), "frame" (one
random number per frame), and "wcet". Frames whose deadline lies beyond the end of
the mission are not counted. Runs in which servers use only their budgets are
audited. Writes evaluation.json and figure.json.

An escalation counts as guaranteed if its function holds the escalation level from
the release to the deadline, and as completed if its result is ready in time.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from npusim import audit
from npusim.budgets import equal_split, levels
from npusim.drone import FRAME_US, INSPECTION, SITUATIONS
from npusim.methods import (LEVELS, METHODS, TABLES, build, periods_per_frame,
                            uses_only_budgets)
from npusim.workload import EXEC_MODELS

FIGURE_MISSION, FIGURE_CHANGE = 63, "approach"
BEST_FIXED = "fixed, obstacle"          # of the partitionings that guarantee escalations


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
    jobs = [j for j in result.jobs if j.deadline_us <= sim.horizon_us]
    hi, lo = [j for j in jobs if j.hi], [j for j in jobs if not j.hi]
    escalations = [j for j in hi if j.escalated]
    completed = lambda j: j.escalation_completed
    per_situation = lambda done: {s: count((j for j in escalations if j.situation == s), done)
                                  for s in SITUATIONS}
    inspection = [j.accuracy for j in lo if j.situation == "inspection"]
    row = {"horizon_us": sim.horizon_us, "violations": len(result.violations),
           "npu_busy_us": sum(v for k, v in result.busy_us.items() if "@npu" in k),
           "hi_results": len(hi), "hi_late": sum(not j.on_time for j in hi),
           "completed": per_situation(completed),
           "inspection": [sum(inspection), len(inspection)]}
    if log is not None:
        level = {f: lv[-1] for f, lv in levels(periods=periods_per_frame(method)).items()}
        with_level = {j.name for j in jobs if held(result, j, level[j.function])}
        guaranteed = lambda j: j.name in with_level
        response = lambda jobs, k: max((log.results[j.name][k] - j.release_us for j in jobs), default=0)
        row |= {
            "guaranteed": per_situation(guaranteed),
            "escalations_with_level": count(filter(guaranteed, escalations), completed),
            "escalations_without_level": count((j for j in escalations if not guaranteed(j)), completed),
            "inspection_with_level": count(filter(guaranteed, lo), lambda j: j.on_time),
            "longest_response_us": {
                "first result": response((j for j in hi if j.on_time), 0),
                "escalation with level": response(
                    (j for j in escalations if guaranteed(j) and completed(j)), 1),
                "inspection with level": response((j for j in lo if guaranteed(j) and j.on_time), 0)},
            "changes_off_boundary": sum(t % sim.period_us != 0 for t, _, _ in result.budget_changes),
            "audit": {name: [c.checked, len(c.violations)] for name, c in
                      audit.check(sim, result, log, all_wcet=exec_model == "wcet").items()}}
    return row


def total(pairs) -> list:
    first, second = zip(*pairs)
    return [sum(first), sum(second)]


def share(pairs) -> dict[str, float]:
    """Share of the pooled counts of all missions, and half the width of its 95 %
    confidence interval. The missions are the independent samples of this ratio."""
    pairs = list(pairs)
    done, all_ = total(pairs)
    spread = st.stdev(d - done / all_ * n for d, n in pairs)
    return {"share": done / all_, "ci95": 1.96 * spread * math.sqrt(len(pairs)) / all_}


def summarize(method: str, exec_model: str, rows: list[dict]) -> dict:
    out = {"method": method, "exec": exec_model, "missions": len(rows),
           "hours": sum(r["horizon_us"] for r in rows) / 3.6e9}
    out |= {k: sum(r[k] for r in rows) for k in ("hi_results", "hi_late", "violations")}
    accuracy, frames = total(r["inspection"] for r in rows)
    out |= {"inspection_accuracy": accuracy / frames,
            "npu_load": sum(r["npu_busy_us"] for r in rows) / sum(r["horizon_us"] for r in rows)}
    for k in ("guaranteed", "completed"):
        if k in rows[0]:
            out[k] = {s: total(r[k][s] for r in rows) for s in SITUATIONS}
            out[k + "_all"] = share(total(r[k].values()) for r in rows)
    if "audit" in rows[0]:
        out |= {k: total(r[k] for r in rows) for k in
                ("escalations_with_level", "escalations_without_level", "inspection_with_level")}
        out["longest_response_us"] = {k: max(r["longest_response_us"][k] for r in rows)
                                      for k in rows[0]["longest_response_us"]}
        out["changes_off_boundary"] = sum(r["changes_off_boundary"] for r in rows)
        out["audit"] = {name: total(r["audit"][name] for r in rows) for name in audit.CHECKS}
    return out


def advantage(elastic: list[dict], fixed: list[dict], what: str) -> dict[str, float]:
    """Difference of the shares, elastic minus fixed. Both see the same escalations."""
    pairs = [(total(e[what].values()), total(f[what].values())) for e, f in zip(elastic, fixed)]
    assert all(e[1] == f[1] for e, f in pairs)
    return share((e[0] - f[0], e[1]) for e, f in pairs)


def figure_data() -> dict:
    """Budgets and escalations of one mission, and the NPU schedule around one change."""
    result, sim, log = simulate("elastic", FIGURE_MISSION, "uniform")
    change = next(p.start_us for p in sim.phases if p.situation == FIGURE_CHANGE)
    switch = min(t for t, _, _ in result.budget_changes if t >= change)
    shown = range(switch - FRAME_US, switch + FRAME_US)
    function = lambda server: server.split("@")[0]
    return {"mission": FIGURE_MISSION, "horizon_us": sim.horizon_us, "switch_us": switch,
            "levels_us": LEVELS,
            "phases": [[p.start_us, p.end_us, p.situation] for p in sim.phases],
            "budgets": [[t, function(s), b] for t, s, b in result.budget_changes if "@npu" in s],
            "escalations": [[j.release_us, j.function, j.escalation_completed]
                            for j in result.jobs if j.escalated],
            "segments": sorted([s.start_us, s.end_us, s.job.function.name, s.network, s.index,
                                s.job.release_us]
                               for s in log.segments if s.resource == "npu0" and s.start_us in shown),
            "suspensions": [[t, function(s), condition] for t, s, condition in result.suspensions
                            if t in shown]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--missions", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "figure.json").write_text(json.dumps(figure_data()) + "\n")
    keys = [(m, e) for e in EXEC_MODELS for m in METHODS]
    with ProcessPoolExecutor(a.workers) as pool:
        flat = list(pool.map(one, [(m, k, e) for m, e in keys for k in range(a.missions)], chunksize=5))
    rows = {key: flat[i * a.missions:(i + 1) * a.missions] for i, key in enumerate(keys)}
    summary = [summarize(m, e, rows[m, e]) for m, e in keys]
    difference = {e: {what: advantage(rows["elastic", e], rows[BEST_FIXED, e], what)
                      for what in ("guaranteed", "completed")} for e in EXEC_MODELS}
    (a.out / "evaluation.json").write_text(json.dumps(
        {"levels_us": LEVELS, "tables": TABLES, "equal_split_us": equal_split(), "rows": summary,
         "elastic_minus_best_fixed": difference}, indent=1) + "\n")

    print(f"{'escalations (%)':42s}", *(f"{s:>10s}" for s in SITUATIONS), f"{'all':>8s}   late")
    for r in summary:
        for k in ("guaranteed", "completed"):
            if k in r:
                print(f"{r['method']:22s} {r['exec']:8s} {k:10s}",
                      *(f"{100 * d / n:10.1f}" for d, n in r[k].values()),
                      f"{100 * r[k + '_all']['share']:8.1f} {r['hi_late']:6d} of {r['hi_results']}")


if __name__ == "__main__":
    main()
