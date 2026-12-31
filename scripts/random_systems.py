"""Proposition 2 on random systems, with a scheduler of its own.

    python scripts/random_systems.py [--systems 240000] [--out results] [--workers 4]

Shares no code with npusim. Every system has a common server period, one to four
functions with random segment lists, one to three networks per frame, and
processing on the core before, between, and after the networks. Each function
gets the budget of equation (2) for the last result of its frame. Capacity that is
left goes to servers that always have work. If the budgets pass the capacity test,
no result may be late, whatever the order in which the servers are considered.

With --control core (budgets without the core time) or --control loss (budgets
with half of the loss L), the budgets are deliberately too small, and late results
must appear. Writes random_systems.json, except for the controls.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ORDERS = ("priority", "reverse", "random", "longest first")


def draw(r: random.Random, control: str | None):
    period, frames_n, xi = r.randint(200, 2000), r.randint(1, 5), r.choice((0, r.randint(1, 20)))
    functions = []
    for _ in range(r.randint(1, 4)):
        longest = r.randint(1, period // r.randint(3, 40))
        equal = r.random() < 0.3
        nets = [[longest if equal else r.randint(1, longest) for _ in range(r.randint(1, 14))]
                for _ in range(r.randint(1, 3))]
        core = [r.randint(0, period // 6) for _ in range(len(nets) + 1)]
        work = sum(sum(n) + (len(n) - 1) * xi for n in nets)
        loss = max(max(n) for n in nets) + xi
        demand = work + (0 if control == "core" else sum(core))
        budget = (loss // 2 if control == "loss" else loss) - (-demand // frames_n)
        functions.append({"nets": nets, "core": core, "budget": budget})
    return period, frames_n, xi, functions


def run(seed: int, control: str | None = None) -> list[bool] | None:
    """Whether each frame was late, or None if the capacity test fails."""
    r = random.Random(seed)
    period, periods, xi, functions = draw(r, control)
    rest = period - sum(f["budget"] for f in functions)
    if rest < 0:
        return None
    greedy = []                                             # (budget, segment length)
    while rest > 2 and len(greedy) < 3:
        b = rest if len(greedy) == 2 else r.randint(1, rest)
        greedy.append((b, r.randint(1, b)))
        rest -= b
    order, wcet, n = r.choice(ORDERS), r.random() < 0.5, len(functions)
    late = []
    for _ in range(3):                                      # three frames, each from its release on
        state = [{"net": 0, "seg": 0, "ready": f["core"][0]} for f in functions]
        last = None
        for k in range(periods):
            t, end = k * period, (k + 1) * period
            left = [f["budget"] for f in functions] + [b for b, _ in greedy]
            suspended = [False] * len(left)
            while t < end:
                waiting, wake = [], end
                for i, f in enumerate(functions):
                    s = state[i]
                    if suspended[i] or s["net"] == len(f["nets"]):
                        continue
                    if s["ready"] > t:
                        wake = min(wake, s["ready"])
                        continue
                    seg = f["nets"][s["net"]][s["seg"]]
                    waiting.append((i, seg, seg + (xi if s["seg"] and last != i else 0)))
                waiting += [(n + j, seg, seg + (xi if last != n + j else 0))
                            for j, (_, seg) in enumerate(greedy) if not suspended[n + j]]
                if order == "reverse":
                    waiting.reverse()
                elif order == "random":
                    r.shuffle(waiting)
                elif order == "longest first":
                    waiting.sort(key=lambda w: -w[2])
                for i, seg, need in waiting:
                    if need > left[i] or t + need > end:    # start rule
                        suspended[i] = True
                        continue
                    used = need if wcet else need - seg + r.randint(max(1, seg // 2), seg)
                    left[i] -= used
                    t += used
                    last = i
                    if i < n:
                        s, f = state[i], functions[i]
                        s["seg"] += 1
                        if s["seg"] == len(f["nets"][s["net"]]):
                            s["net"], s["seg"] = s["net"] + 1, 0
                            s["ready"] = t + f["core"][s["net"]]
                    break
                else:                                       # nobody may start now
                    t = wake
        late += [s["net"] < len(f["nets"]) or s["ready"] > periods * period
                 for s, f in zip(state, functions)]
    return late


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--systems", type=int, default=240_000, help="number of systems to draw")
    ap.add_argument("--control", choices=("core", "loss"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        results = pool.map(partial(run, control=a.control), range(a.systems), chunksize=1000)
        tested = [late for late in results if late is not None]
    summary = {"drawn": a.systems, "tested": len(tested), "results": sum(map(len, tested)),
               "late": sum(map(sum, tested))}
    print(summary)
    if a.control is None:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "random_systems.json").write_text(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
