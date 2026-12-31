"""What isolation is worth: the person detector runs its small network 20 times per frame.

    python scripts/fault.py [--missions 100] [--out results] [--workers 4]

Counts the guaranteed results of the obstacle detector that are on time (last
column of Table II) and its completed escalations. Writes fault.json.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from npusim.drone import FUNCTIONS, OBSTACLE, PERSON, SITUATIONS
from npusim.methods import METHODS, build

FACTOR = 20


def with_fault() -> list:
    """The functions, with the NPU segments of the person detector's small network repeated."""
    person = FUNCTIONS[PERSON]
    small, large = person.networks
    pre, *npu, post = small.segments
    faulty = replace(small, segments=(pre, *(npu * FACTOR), post))
    return [replace(person, networks=(faulty, large)),
            *(f for name, f in FUNCTIONS.items() if name != PERSON)]


def one(args) -> dict:
    method, seed = args
    sim = build(method, seed, functions=with_fault())
    jobs = [j for j in sim.run().jobs
            if j.function == OBSTACLE and j.deadline_us <= sim.horizon_us]
    esc = {s: [j.escalation_completed for j in jobs if j.escalated and j.situation == s]
           for s in SITUATIONS}
    return {"results": len(jobs), "late": sum(not j.on_time for j in jobs),
            "escalations": {s: [sum(done), len(done)] for s, done in esc.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--missions", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    methods = [m for m in METHODS if not m.endswith(" late")]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, [(m, k) for m in methods for k in range(a.missions)], chunksize=5))
    summary = []
    for i, m in enumerate(methods):
        rs = rows[i * a.missions:(i + 1) * a.missions]
        summary.append({"method": m, "results": sum(r["results"] for r in rs),
                        "late": sum(r["late"] for r in rs),
                        "escalations": {s: [sum(r["escalations"][s][i] for r in rs) for i in (0, 1)]
                                        for s in SITUATIONS}})
        print(summary[-1])
    (a.out / "fault.json").write_text(json.dumps(
        {"factor": FACTOR, "missions": a.missions, "rows": summary}, indent=1) + "\n")


if __name__ == "__main__":
    main()
