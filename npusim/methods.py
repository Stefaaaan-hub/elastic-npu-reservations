"""The methods that the letter compares, each as a simulation of one mission.

  elastic                 a budget table with one entry per situation
  fixed, person/obstacle  the two maximal fixed partitionings: the same entry in every
                          situation, with the escalation level for one detector
  two NPUs                person detection on one NPU, the other functions on a second one
  elastic, 1 s late       every change of situation is reported 1 s late
  <method> + idle         servers may also use idle NPU time beyond their budgets
  no servers              fixed priorities: small networks, larger networks, inspection
"""

from __future__ import annotations

from .budgets import levels, tables
from .drone import (FRAME_US, FUNCTIONS, OBSTACLE, PERIOD_US, PERSON, XI_US,
                    Function, mission)
from .kernel import Server, Simulation
from .workload import PriorityWorkload, Workload

METHODS = ("fixed, person", "fixed, obstacle", "elastic", "two NPUs", "elastic, 1 s late",
           "fixed, person + idle", "fixed, obstacle + idle", "elastic + idle", "no servers")
LEVELS, TABLES = levels(), tables()


def uses_only_budgets(method: str) -> bool:
    """The guarantees of the letter and the audit apply to these methods."""
    return method != "no servers" and not method.endswith("+ idle")


def build(method: str, seed: int, exec_model: str = "uniform",
          functions: list[Function] | None = None) -> Simulation:
    """``exec_model``: "uniform" for random execution times, "wcet" for the WCETs."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; known: {', '.join(METHODS)}")
    functions = functions or list(FUNCTIONS.values())
    phases = mission(seed)
    if method == "no servers":
        whole = {"all@npu0": FRAME_US, "all@core_person": FRAME_US, "all@core_obstacle": FRAME_US}
        servers = [Server("all", sid.split("@")[1], b) for sid, b in whole.items()]
        workload = PriorityWorkload(functions, seed, exec_model, phases[0].situation)
        return Simulation(servers, workload, period_us=FRAME_US, xi_us=XI_US,
                          tables={p.situation: whole for p in phases}, phases=phases)

    base = method.removesuffix(" + idle").removesuffix(", 1 s late")
    npu = {f: "npu0" if f == PERSON or base != "two NPUs" else "npu1" for f in FUNCTIONS}
    core = {f: f"core_{f}" for f in (PERSON, OBSTACLE)}         # one reserved core per detector
    servers = [Server(f, npu[f], LEVELS[f][0]) for f in FUNCTIONS]
    servers += [Server(f, core[f], PERIOD_US) for f in core]
    if base == "two NPUs":                                      # grouped by function and NPU
        servers = [servers[0], servers[3], servers[1], servers[2], servers[4]]
    budgets = {}
    for situation, combination in TABLES[base].items():
        entry = {f"{f}@{npu[f]}": LEVELS[f][k] for f, k in zip(FUNCTIONS, combination)}
        budgets[situation] = entry | {f"{f}@{core[f]}": PERIOD_US for f in core}
    return Simulation(servers, Workload(functions, seed, exec_model, phases[0].situation),
                      period_us=PERIOD_US, xi_us=XI_US, tables=budgets, phases=phases,
                      report_delay_us=1_000_000 if method.endswith(" late") else 0,
                      use_idle_time=method.endswith(" + idle"))
