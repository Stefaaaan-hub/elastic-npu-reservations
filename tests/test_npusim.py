"""Hand-computed schedules, the budgets of the letter, and an audited mission."""

import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from npusim import audit, budgets
from npusim.drone import (FUNCTIONS, INSPECTION, OBSTACLE, PERIOD_US, PERSON, Function, Network, Phase,
                          Segment)
from npusim.kernel import Server, Simulation
from npusim.methods import build
from npusim.workload import Workload

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import random_systems  # noqa: E402


def npu(*wcets):
    return Network("net", 1.0, tuple(Segment(True, w, w) for w in wcets))


def function(name, *networks, p=0):
    return Function(name, True, 1, networks, {"transit": Fraction(p)})


def simulate(functions, budget, xi=0, periods=1, **kw):
    """Every segment as (function, network, index, start, end), then the result, the
    simulation, and the log."""
    servers = [Server(f.name, "npu0", budget[f.name]) for f in functions]
    table = {"transit": {f"{k}@npu0": v for k, v in budget.items()}}
    log = audit.Log(Workload(functions, 0, "wcet"))
    sim = Simulation(servers, log, period_us=PERIOD_US, xi_us=xi, tables=table,
                     phases=[Phase(0, periods * PERIOD_US, "transit")], **kw)
    result = sim.run()
    return [(s.job.function.name, s.network, s.index, s.start_us, s.end_us)
            for s in log.segments], result, sim, log


def schedule(*args, **kw):
    return simulate(*args, **kw)[0]


def test_condition_a_waits_for_the_next_budget():
    segments = schedule([function("f", npu(600, 600))], {"f": 1000}, periods=2)
    assert segments == [("f", 0, 0, 0, 600), ("f", 0, 1, PERIOD_US, PERIOD_US + 600)]


def test_condition_b_keeps_segments_inside_the_period():
    """g has budget for its second segment, but the segment would cross the boundary."""
    f, g = function("f", npu(12_000)), function("g", npu(6_000, 6_000))
    segments = schedule([f, g], {"f": 12_000, "g": 12_000}, periods=2)
    assert segments == [("f", 0, 0, 0, 12_000), ("g", 0, 0, 12_000, 18_000),
                        ("g", 0, 1, PERIOD_US, PERIOD_US + 6_000)]


def test_idle_time_is_used_without_budget():
    segments = schedule([function("f", npu(600, 600))], {"f": 1000}, use_idle_time=True)
    assert segments == [("f", 0, 0, 0, 600), ("f", 0, 1, 600, 1200)]


def test_a_resumption_costs_xi_and_a_first_start_does_not():
    core = Segment(False, 100, 100)
    f = Function("f", True, 1, (Network("net", 1.0, (core, Segment(True, 500, 500))),), {})
    g = function("g", npu(300, 300))
    servers = [Server("f", "npu0", 5_000), Server("g", "npu0", 5_000), Server("f", "core_f", PERIOD_US)]
    table = {"transit": {"f@npu0": 5_000, "g@npu0": 5_000, "f@core_f": PERIOD_US}}
    log = audit.Log(Workload([f, g], 0, "wcet"))
    Simulation(servers, log, period_us=PERIOD_US, xi_us=50, tables=table,
               phases=[Phase(0, PERIOD_US, "transit")]).run()
    assert [(s.server, s.start_us, s.end_us) for s in log.segments if s.resource == "npu0"] == [
        ("g@npu0", 0, 300), ("f@npu0", 300, 800), ("g@npu0", 800, 1150)]


def test_an_escalation_is_dropped_at_the_deadline_and_the_first_result_counts():
    f = function("f", npu(1_000), npu(*[1_000] * 3), p=1)
    _, result, _, _ = simulate([f], {"f": 1_000}, periods=4)
    job = result.jobs[0]
    assert job.on_time and job.escalated and not job.escalation_completed


def test_budgets_of_the_letter():
    lv = budgets.levels()
    assert lv == {PERSON: [5807, 12613], OBSTACLE: [5807, 12613], INSPECTION: [0, 2794, 3325, 3638]}
    assert sorted(budgets.maximal(budgets.combinations(lv))) == [(0, 1, 3), (1, 0, 3)]
    assert budgets.elastic_table() == {"transit": (0, 1, 0), "inspection": (1, 0, 3),
                                       "approach": (1, 0, 0), "landing": (1, 0, 0)}


@pytest.mark.parametrize("method", ["elastic", "two NPUs", "elastic, 1 s late"])
@pytest.mark.parametrize("exec_model", ["uniform", "wcet"])
def test_audit_finds_nothing(method, exec_model):
    sim = build(method, 3, exec_model)
    sim.workload = log = audit.Log(sim.workload)
    checks = audit.check(sim, sim.run(), log, all_wcet=exec_model == "wcet")
    assert all(not c.violations for c in checks.values())
    assert all(c.checked > 100 for name, c in checks.items()
               if name != "kernel" and (name != "resumption" or exec_model == "wcet"))


def found_by_audit(functions, budget):
    _, result, sim, log = simulate(functions, budget, periods=2)
    return {name for name, c in audit.check(sim, result, log, all_wcet=True).items() if c.violations}


def test_audit_detects_violations(monkeypatch):
    f, g = function("f", npu(*[1_000] * 12)), function("g", npu(*[900] * 12))
    budget = {"f": 11_500, "g": 10_500}
    assert not found_by_audit([f, g], budget)

    def always(self, s, segment, t):
        self._start(s, segment, t, charged=True)
        return True

    with monkeypatch.context() as m:                # without the start rule
        m.setattr(Simulation, "_start_rule", always)
        assert {"period", "budget"} <= found_by_audit([f, g], budget)
    with monkeypatch.context() as m:                # segments that exceed their WCET
        original = Workload._next_segment

        def too_long(self, job):
            original(self, job)
            job.segment.remaining_us += 1
        m.setattr(Workload, "_next_segment", too_long)
        assert {"time", "resumption"} <= found_by_audit([f, g], budget)


def test_a_fault_does_not_delay_the_other_detector():
    person = FUNCTIONS[PERSON]
    small, large = person.networks
    faulty = replace(person, networks=(replace(small, segments=small.segments[1:-1] * 20), large))
    functions = [faulty, FUNCTIONS[OBSTACLE], FUNCTIONS[INSPECTION]]
    late = {}
    for method in ("elastic", "no servers"):
        jobs = [j for j in build(method, 3, functions=functions).run().jobs if j.function == OBSTACLE]
        late[method] = sum(not j.on_time for j in jobs) / len(jobs)
    assert late["elastic"] == 0 and late["no servers"] > 0.9


def test_random_systems():
    late = lambda control: sum(sum(r) for s in range(2000) if (r := random_systems.run(s, control)))
    assert late(None) == 0
    assert late("core") > 0 and late("loss") > 0
