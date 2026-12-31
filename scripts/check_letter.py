"""Compares every computed number in the letter with the results and the equations.

    python scripts/check_letter.py [--results results]

The numbers as printed in the letter are the second argument of ``check``. The
program prints one line per number and exits with 1 if one of them differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from npusim import budgets as b
from npusim.drone import (CASCADE, CLASSIFIERS, DELTA_US, INSPECTION, N, OBSTACLE, PERIOD_US,
                          PERSON, POST_US, PRE_US, SITUATIONS, WCET_FACTOR, XI_US)

differences = 0


def check(what: str, printed: str, computed: str) -> None:
    global differences
    differences += printed != computed
    print("ok     " if printed == computed else "DIFFERS", f"{what}: {printed}"
          + ("" if printed == computed else f" in the letter, {computed} computed"))


def num(x: float, digits: int = 1) -> str:
    """Rounded half up."""
    return f"{x + 1e-9:.{digits}f}"


def percent(x: float, digits: int = 1) -> str:
    text = num(100 * x, digits)
    return {"100.0": "100", "0.0": "0"}.get(text, text)


def ms(us: float, digits: int = 1) -> str:
    return num(us / 1000, digits)


def equations() -> None:
    lv, table = b.levels(), b.elastic_table()
    small, large = (n.npu_wcets for n in CASCADE)
    c1, c2, core = b.network_time(small), b.network_time(large), PRE_US + POST_US
    longest = max(small + large)
    check("Setup, overhead of the segments (%)", "4.8", num(100 * (sum(large) / (WCET_FACTOR * 15350) - 1)))
    check("Setup, longest segment within 1 ms", "True", str(longest <= DELTA_US))
    check("Setup, C1 of a detector (ms)", "11.80", ms(c1, 2))
    check("Setup, C2 of a detector (ms)", "20.42", ms(c2, 2))
    check("Setup, L of a detector (ms)", "1.04", ms(longest + XI_US, 2))
    minimum, escalation = lv[PERSON]
    assert lv[OBSTACLE] == lv[PERSON]
    check("Table I, minimum (ms)", "5.81", ms(minimum, 2))
    check("Table I, escalation level (ms)", "12.61", ms(escalation, 2))
    for net, printed, level in zip(CLASSIFIERS, ("2.79", "3.33", "3.64"), lv[INSPECTION][1:]):
        check(f"Table I, {net.name} (ms)", printed, ms(level, 2))
    check("Budgets, elastic share (ms)", "10.6", ms(PERIOD_US - 2 * minimum))
    check("Budgets, escalation level above the minimum (ms)", "6.8", ms(escalation - minimum))
    check("Budgets, minimum without synchronized cameras (ms)", "8.2",
          ms(b.budget(c1 + core, longest, N - 1)))
    check("Budgets, escalation level without synchronized cameras (ms)", "18.4",
          ms(b.budget(c1 + c2 + core, longest, N - 1)))
    combos = b.combinations(lv)
    check("Budgets, fixed partitionings", "[(0, 1, 3), (1, 0, 3)]", str(sorted(b.maximal(combos))))
    check("Table II, elastic share to", "obstacle, person, person, person",
          ", ".join(PERSON if table[s][0] else OBSTACLE for s in SITUATIONS))
    rates = b.escalation_rates()
    check("Budgets, upper limit of the importance ratio", "6.1", num(rates["transit"][1] / rates["transit"][0]))

    # assumed WCET factor, in hundredths
    by_factor = {f: b.elastic_table(f / 120) for f in range(100, 161)}
    same = [f for f, t in by_factor.items() if t == table]
    inspection_only = [f for f, t in by_factor.items() if t != table
                       and all(t[s] == table[s] for s in SITUATIONS if s != "inspection")]
    assert same + inspection_only == list(range(same[0], inspection_only[-1] + 1))
    check("Budgets, WCET factors with the same table", "1.04 to 1.20", f"{same[0] / 100:.2f} to {same[-1] / 100:.2f}")
    check("Budgets, largest factor that changes only inspection", "1.48", f"{inspection_only[-1] / 100:.2f}")
    check("Budgets, rate (4) with the table (%)", "74", percent(b.completion_rate(table), 0))
    check("Budgets, rate (4) with larger factors (%)", "67",
          percent(b.completion_rate(by_factor[inspection_only[0]]), 0))

    # equation (4), and the rates scaled around their means over a mission
    fixed = [t for name, t in b.tables().items() if name.startswith("fixed")]
    best_fixed = lambda r: max(b.completion_rate(t, r) for t in fixed)
    check("Comparison, prediction for the best fixed partitioning (%)", "54.3", percent(best_fixed(rates)))
    check("Comparison, prediction for the elastic table (%)", "74.2", percent(b.completion_rate(table)))
    time = b.mean_time()
    mean = [sum(time[s] * rates[s][k] for s in time) / sum(time.values()) for k in (0, 1)]
    worse = []
    for i in range(2001):
        c = i / 2000
        r = {s: tuple(mean[k] + c * (rates[s][k] - mean[k]) for k in (0, 1)) for s in time}
        t = {s: b.best(combos, lv, s, r[s]) for s in time}
        if best_fixed(r) > b.completion_rate(t, r) + 1e-9:
            worse.append(c)
    check("Comparison, variation of the rates below which fixed is better (%)", "20", percent(max(worse), 0))


def simulation(results: dict, fault: dict) -> None:
    rows = {(r["method"], r["exec"]): r for r in results["rows"]}
    faults = {r["method"]: r for r in fault["rows"]}
    uniform = lambda m: rows[m, "uniform"]
    for method, printed in (("fixed, person", "15.2 49.6 49.2 91.8 45.6 100"),
                            ("fixed, obstacle", "85.1 50.3 49.5 8.3 54.3 100"),
                            ("elastic", "85.1 49.7 49.2 91.8 73.6 100"),
                            ("two NPUs", "100 100 100 100 100 100"),
                            ("no servers", "100 100 100 100 100 0")):
        r, f = uniform(method), faults[method]
        values = [r["completed"][s] for s in SITUATIONS] + [r["completed_all"], 1 - f["late"] / f["results"]]
        check(f"Table II, {method} (%)", printed, " ".join(map(percent, values)))
    check("Setup, missions per method", "100", str(uniform("elastic")["missions"]))
    check("Setup, flight time (h)", "1.5", num(uniform("elastic")["hours"]))

    audited = [r for r in rows.values() if "audit" in r]
    check("Guarantees, audited runs", "1000", str(sum(r["missions"] for r in audited)))
    check("Guarantees, late results", "0", str(sum(r["hi_late"] for r in audited)))
    check("Guarantees, violations found by the audit", "0",
          str(sum(v for r in audited for _, v in r["audit"].values()) + sum(r["changes_off_boundary"] for r in audited)))
    check("Guarantees, audited segments (million)", "28.6", num(sum(r["audit"]["contiguous"][0] for r in audited) / 1e6))
    check("Guarantees, longest response time (ms)", "41.4", ms(max(r["longest_response_us"] for r in audited)))
    both = [rows["elastic", e] for e in ("uniform", "wcet")]
    for what, key, printed in (("with", "escalations_with_level", "46008 of 46008"),
                               ("without", "escalations_without_level", "53 of 16567")):
        done, all_ = (sum(r[key][i] for r in both) for i in (0, 1))
        check(f"Guarantees, completed escalations {what} the level", printed, f"{done} of {all_}")

    methods = ("fixed, person", "fixed, obstacle", "elastic", "two NPUs", "no servers")
    check("Comparison, largest confidence interval (points)", "1.1",
          num(100 * max(uniform(m)["completed_all_ci95"] for m in methods)))
    accuracy = lambda m: uniform(m)["inspection_accuracy"]
    check("Comparison, inspection accuracy within 0.2 points of 75.2 %", "True",
          str(all(abs(100 * accuracy(m) - 75.2) <= 0.2 for m in methods)))
    check("Comparison, late reports, completed (%)", "72.8", percent(uniform("elastic, 1 s late")["completed_all"]))
    check("Comparison, inspection accuracy (%)", "75.1", percent(accuracy("elastic")))
    check("Comparison, late reports, inspection accuracy (%)", "70.1", percent(accuracy("elastic, 1 s late")))
    check("Isolation, NPU load without servers (%)", "49", percent(uniform("no servers")["npu_load"], 0))
    idle = [rows[m + " + idle", "wcet"]["completed_all"] for m in ("fixed, person", "fixed, obstacle", "elastic")]
    check("Isolation, idle time, fixed partitionings (%)", "93 93", " ".join(percent(x, 0) for x in idle[:2]))
    check("Isolation, idle time, elastic table (%)", "99.5", percent(idle[2]))
    transit = lambda m: faults[m]["escalations"]["transit"]
    done, all_ = transit("elastic")
    check("Isolation, fault, escalations in transit, elastic (%)", "99.8", percent(done / all_))
    check("Isolation, fault, escalations in transit, fixed to person", "0", str(transit("fixed, person + idle")[0]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    folder = ap.parse_args().results
    load = lambda name: json.loads((folder / name).read_text())
    equations()
    simulation(load("evaluation.json"), load("fault.json"))
    systems = load("random_systems.json")
    check("Guarantees, random systems (thousand)", "169", num(systems["tested"] / 1000, 0))
    check("Guarantees, their results (million)", "1.1", num(systems["results"] / 1e6))
    check("Guarantees, late among them", "0", str(systems["late"]))
    print("\nnumbers that differ:", differences)
    sys.exit(differences > 0)


if __name__ == "__main__":
    main()
