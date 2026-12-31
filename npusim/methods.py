"""The methods that the letter compares, each as a simulation of one mission.

  elastic                 a budget table with one entry per situation
  fixed, person/obstacle  the two maximal fixed partitionings: the same entry in every
                          situation, with the escalation level for one detector
  fixed, equal            a fixed partitioning with one server period per frame, which
                          splits the capacity equally between the detectors; neither
                          holds the escalation level
  two NPUs                person detection on one NPU, the other functions on a second one
  elastic, 1 s late       every change of situation is reported 1 s late
  <method> + idle         servers may also use idle NPU time beyond their budgets
  no servers              fixed priorities: small networks, larger networks, inspection
"""

from __future__ import annotations

from .budgets import equal_split, levels, tables
from .drone import FRAME_US, FUNCTIONS, N, OBSTACLE, PERSON, SITUATIONS, XI_US, Function, mission
from .kernel import Server, Simulation
from .workload import PriorityWorkload, Workload

METHODS = ("fixed, person", "fixed, obstacle", "fixed, equal", "elastic", "two NPUs",
           "elastic, 1 s late", "fixed, person + idle", "fixed, obstacle + idle",
           "fixed, equal + idle", "elastic + idle", "no servers")
LEVELS, TABLES = levels(), tables()


def uses_only_budgets(method: str) -> bool:
    """The guarantees of the letter and the audit apply to these methods."""
    return method != "no servers" and not method.endswith("+ idle")


def periods_per_frame(method: str) -> int:
    return 1 if method.startswith("fixed, equal") or method == "no servers" else N


def build(method: str, seed: int, exec_model: str = "uniform",
          functions: list[Function] | None = None) -> Simulation:
    """``exec_model``: "uniform" or "frame" for random execution times, "wcet" for the
    WCETs (see :class:`Workload`)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; known: {', '.join(METHODS)}")
    functions = functions or list(FUNCTIONS.values())
    phases, period = mission(seed), FRAME_US // periods_per_frame(method)
    if method == "no servers":
        whole = {"all@npu0": FRAME_US, "all@core_person": FRAME_US, "all@core_obstacle": FRAME_US}
        servers = [Server("all", sid.split("@")[1], b) for sid, b in whole.items()]
        workload = PriorityWorkload(functions, seed, exec_model, phases[0].situation)
        return Simulation(servers, workload, period_us=period, xi_us=XI_US,
                          tables={p.situation: whole for p in phases}, phases=phases)

    base = method.removesuffix(" + idle").removesuffix(", 1 s late")
    npu = {f: "npu0" if f == PERSON or base != "two NPUs" else "npu1" for f in FUNCTIONS}
    core = {f: f"core_{f}" for f in (PERSON, OBSTACLE)}         # one reserved core per detector
    minimum = {f: lv[0] for f, lv in levels(periods=FRAME_US // period).items()}
    servers = [Server(f, npu[f], minimum[f]) for f in FUNCTIONS]
    servers += [Server(f, core[f], period) for f in core]
    if base == "two NPUs":                                      # grouped by function and NPU
        servers = [servers[0], servers[3], servers[1], servers[2], servers[4]]
    if base == "fixed, equal":
        table = {s: equal_split() for s in SITUATIONS}
    else:
        table = {s: {f: LEVELS[f][k] for f, k in zip(FUNCTIONS, combination)}
                 for s, combination in TABLES[base].items()}
    budgets = {s: {f"{f}@{npu[f]}": b for f, b in entry.items()}
               | {f"{f}@{core[f]}": period for f in core} for s, entry in table.items()}
    return Simulation(servers, Workload(functions, seed, exec_model, phases[0].situation),
                      period_us=period, xi_us=XI_US, tables=budgets, phases=phases,
                      report_delay_us=1_000_000 if method.endswith(" late") else 0,
                      use_idle_time=method.endswith(" + idle"))
