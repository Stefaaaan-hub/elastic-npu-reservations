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
from npusim.drone import (CASCADE, CLASSIFIERS, DELTA_US, FRAME_US, INSPECTION, N, OBSTACLE, PERIOD_US,
                          PERSON, POST_US, PRE_US, SITUATIONS, STAY_ESCALATED, WCET_FACTOR, XI_US)
from npusim.methods import METHODS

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
    check("Setup, mean length of a burst of escalations (frames)", "3.3", num(1 / (1 - STAY_ESCALATED)))
    minimum, escalation = lv[PERSON]
    assert lv[OBSTACLE] == lv[PERSON]
    check("Table I, minimum (ms)", "5.81", ms(minimum, 2))
    check("Table I, escalation level (ms)", "12.61", ms(escalation, 2))
    for net, printed, level in zip(CLASSIFIERS, ("2.79", "3.33", "3.64"), lv[INSPECTION][1:]):
        check(f"Table I, {net.name} (ms)", printed, ms(level, 2))
    check("Budgets, elastic share (ms)", "10.6", ms(PERIOD_US - 2 * minimum))
    check("Budgets, escalation level above the minimum (ms)", "6.8", ms(escalation - minimum))
    check("Budgets, lower bound of two escalation levels per frame (ms)", "69.4", ms(2 * (c1 + c2 + core)))
    check("Budgets, frame period (ms)", "66.7", ms(FRAME_US))
    check("Budgets, minimum without synchronized cameras (ms)", "8.2",
          ms(b.budget(c1 + core, longest, N - 1)))
    check("Budgets, escalation level without synchronized cameras (ms)", "18.4",
          ms(b.budget(c1 + c2 + core, longest, N - 1)))
    combos = b.combinations(lv)
    check("Budgets, fixed partitionings", "[(0, 1, 3), (1, 0, 3)]", str(sorted(b.maximal(combos))))
    check("Table II, elastic favors", "obstacle, person, person, person",
          ", ".join(PERSON if table[s][0] else OBSTACLE for s in SITUATIONS))
    rates = b.escalation_rates()
    check("Budgets, upper limit of the ratio of the weights", "6.1", num(rates["transit"][1] / rates["transit"][0]))

    # assumed WCET factor, in hundredths
    by_factor = {f: b.elastic_table(f / 120) for f in range(100, 161)}
    same = [f for f, t in by_factor.items() if t == table]
    inspection_only = [f for f, t in by_factor.items() if t != table
                       and all(t[s] == table[s] for s in SITUATIONS if s != "inspection")]
    assert same + inspection_only == list(range(same[0], inspection_only[-1] + 1))
    check("Budgets, WCET factors with the same table", "1.04 to 1.20", f"{same[0] / 100:.2f} to {same[-1] / 100:.2f}")
    check("Budgets, largest factor that changes only inspection", "1.48", f"{inspection_only[-1] / 100:.2f}")
    check("Budgets, share (4) with the table (%)", "74", percent(b.guaranteed_share(table), 0))
    check("Budgets, share (4) with larger factors (%)", "67",
          percent(b.guaranteed_share(by_factor[inspection_only[0]]), 0))

    fixed = [t for name, t in b.tables().items() if name.startswith("fixed")]
    check("Comparison, prediction (4) for the elastic table (%)", "74.2", percent(b.guaranteed_share(table)))
    check("Comparison, prediction (4) for the best fixed partitioning (%)", "54.3",
          percent(max(map(b.guaranteed_share, fixed))))
    check("Comparison, equal budgets of the detectors (ms)", "28.9", ms(b.equal_split()[PERSON]))
    check("Comparison, escalation level with one server period per frame (ms)", "35.8",
          ms(b.levels(periods=1)[PERSON][1]))
    for n in (1, 2, 3, 4, 6):       # for every server period, not more than one escalation level fits
        assert all(sum(c[:2]) <= 1 for c in b.combinations(b.levels(periods=n), n))


def simulation(results: dict, fault: dict) -> None:
    rows = {(r["method"], r["exec"]): r for r in results["rows"]}
    faults = {r["method"]: r for r in fault["rows"]}
    uniform = lambda m: rows[m, "uniform"]
    completed = lambda m, e: rows[m, e]["completed_all"]["share"]
    for method, printed in (("fixed, person", "14.5 51.8 49.1 92.2 46.2 46.2 100"),
                            ("fixed, obstacle", "85.5 48.2 50.9 7.8 53.8 53.8 100"),
                            ("fixed, equal", "0 0 0 0 0 100 100"),
                            ("elastic", "85.2 51.8 49.1 92.2 73.9 74.0 100"),
                            ("two NPUs", "100 100 100 100 100 100 100")):
        r, f = uniform(method), faults[method]
        values = [done / all_ for done, all_ in (r["guaranteed"][s] for s in SITUATIONS)]
        values += [r["guaranteed_all"]["share"], completed(method, "uniform"), 1 - f["late"] / f["results"]]
        check(f"Table II, {method} (%)", printed, " ".join(map(percent, values)))
    f = faults["no servers"]
    check("Table II, no servers, completed and on time in fault (%)", "100 0",
          " ".join(map(percent, (completed("no servers", "uniform"), 1 - f["late"] / f["results"]))))
    check("Setup, missions per method", "100", str(uniform("elastic")["missions"]))
    check("Setup, flight time (h)", "1.5", num(uniform("elastic")["hours"]))

    audited = [r for r in rows.values() if "audit" in r]
    longest = lambda *kinds: ms(max(r["longest_response_us"][k] for r in audited for k in kinds))
    check("Guarantees, audited runs", "1800", str(sum(r["missions"] for r in audited)))
    check("Guarantees, late results", "0", str(sum(r["hi_late"] for r in rows.values() if r["method"] != "no servers")))
    check("Guarantees, longest response time of first results (ms)", "43.2", longest("first result"))
    check("Guarantees, longest response time of all guaranteed results (ms)", "64.8",
          longest("first result", "escalation with level", "inspection with level"))
    for what in ("escalations", "inspection"):
        done, all_ = (sum(r[f"{what}_with_level"][i] for r in audited) for i in (0, 1))
        check(f"Guarantees, not completed with the level, {what}", "0", str(all_ - done))
    check("Guarantees, audited segments (million)", "52.3", num(sum(r["audit"]["contiguous"][0] for r in audited) / 1e6))
    check("Guarantees, violations found by the audit", "0",
          str(sum(v for r in audited for _, v in r["audit"].values()) + sum(r["changes_off_boundary"] for r in audited)))

    check("Abstract, guaranteed by the elastic and the best fixed budgets (%)", "74 54",
          " ".join(percent(uniform(m)["guaranteed_all"]["share"], 0) for m in ("elastic", "fixed, obstacle")))
    check("Comparison, confidence interval of the difference (points)", "1.3",
          num(100 * results["elastic_minus_best_fixed"]["uniform"]["guaranteed"]["ci95"]))
    check("Comparison, equal budgets, completed: independent, correlated, WCET (%)", "100 79 0",
          " ".join(percent(completed("fixed, equal", e), 0) for e in ("uniform", "frame", "wcet")))
    accuracy = lambda m: uniform(m)["inspection_accuracy"]
    check("Comparison, inspection accuracy within 0.2 points of 75.2 %", "True",
          str(all(abs(100 * accuracy(m) - 75.2) <= 0.2 for m, e in rows if not m.endswith("late"))))
    check("Comparison, late reports, guaranteed (%)", "72.5", percent(uniform("elastic, 1 s late")["guaranteed_all"]["share"]))
    check("Comparison, late reports, inspection accuracy (%)", "70.2", percent(accuracy("elastic, 1 s late")))
    check("Isolation, NPU load without servers (%)", "49", percent(uniform("no servers")["npu_load"], 0))
    idle = sorted(completed(m, "wcet") for m in METHODS if m.startswith("fixed") and m.endswith("+ idle"))
    check("Isolation, idle time, fixed partitionings (%)", "86 93", " ".join(percent(x, 0) for x in (idle[0], idle[-1])))
    check("Isolation, idle time, elastic table (%)", "99.3", percent(completed("elastic + idle", "wcet")))
    transit = lambda m: faults[m]["escalations"]["transit"]
    share = lambda m: transit(m)[0] / transit(m)[1]
    check("Isolation, fault, escalations in transit, elastic (%)", "99.8", percent(share("elastic")))
    check("Isolation, fault, escalations in transit, equal budgets (%)", "100", percent(share("fixed, equal")))
    check("Isolation, fault, escalations in transit, fixed to person", "0 0",
          f"{transit('fixed, person')[0]} {transit('fixed, person + idle')[0]}")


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
