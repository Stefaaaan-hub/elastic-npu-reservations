"""Hand-computed schedules, the budgets of the letter, and audited missions."""

import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from npusim import audit, budgets
from npusim.drone import (CLASSIFIERS, FUNCTIONS, INSPECTION, OBSTACLE, PERIOD_US, PERSON,
                          XI_US, Function, Network, Phase, Segment)
from npusim.kernel import Server, Simulation
from npusim.methods import METHODS, build
from npusim.workload import EXEC_MODELS, Workload

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import random_systems  # noqa: E402


def npu(*wcets):
    return Network("net", 1.0, tuple(Segment(True, w, w) for w in wcets))


def function(name, *networks, p=0):
    return Function(name, True, 1, networks, {"transit": Fraction(p)})


def simulate(functions, budget, xi=0, periods=1, exec_model="wcet", **kw):
    """Every segment as (function, network, index, start, end), then the result, the
    simulation, and the log."""
    servers = [Server(f.name, "npu0", budget[f.name]) for f in functions]
    table = {"transit": {f"{k}@npu0": v for k, v in budget.items()}}
    log = audit.Log(Workload(functions, 0, exec_model))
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


def test_a_segment_may_end_exactly_with_the_budget_and_the_period():
    half = PERIOD_US // 2
    segments = schedule([function("f", npu(half, half))], {"f": PERIOD_US})
    assert segments == [("f", 0, 0, 0, half), ("f", 0, 1, half, PERIOD_US)]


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


@pytest.mark.parametrize("budget, networks", [(0, ()), (2793, ()), (2794, CLASSIFIERS[:1]),
                                              (3325, CLASSIFIERS[1:2]), (3637, CLASSIFIERS[1:2]),
                                              (3638, CLASSIFIERS[2:])])
def test_inspection_runs_the_network_that_its_budget_guarantees(budget, networks):
    _, result, sim, _ = simulate([FUNCTIONS[INSPECTION]], {INSPECTION: budget}, XI_US, periods=4)
    assert sim.workload.choose_network(FUNCTIONS[INSPECTION]) == networks
    assert result.jobs[0].on_time == bool(networks)         # a paused frame counts as missing


def test_all_methods_see_the_same_escalations():
    seen = {m: {j.name for j in build(m, 5).run().jobs if j.escalated and j.deadline_us <= 30_000_000}
            for m in METHODS}
    assert len(seen["elastic"]) > 100
    assert all(names == seen["elastic"] for names in seen.values())


def test_the_equal_split_guarantees_no_escalation():
    split, level = budgets.equal_split(), budgets.levels(periods=1)
    assert split == {PERSON: 28_883, OBSTACLE: 28_883, INSPECTION: 8_900}
    assert level[PERSON] == level[OBSTACLE] == [15_340, 35_758] and level[INSPECTION][-1] == 8_900
    completed = {}
    for exec_model in EXEC_MODELS:
        jobs = [j for j in build("fixed, equal", 5, exec_model).run().jobs if j.escalated]
        completed[exec_model] = sum(j.escalation_completed for j in jobs) / len(jobs)
    assert completed["uniform"] > 0.99 and 0.6 < completed["frame"] < 0.95 and completed["wcet"] == 0


@pytest.mark.parametrize("method", ["elastic", "fixed, equal", "two NPUs", "elastic, 1 s late"])
@pytest.mark.parametrize("exec_model", EXEC_MODELS)
def test_audit_finds_nothing(method, exec_model):
    sim = build(method, 3, exec_model)
    sim.workload = log = audit.Log(sim.workload)
    checks = audit.check(sim, sim.run(), log, all_wcet=exec_model == "wcet")
    assert all(not c.violations for c in checks.values())
    assert all(c.checked > 100 for name, c in checks.items()
               if name != "kernel" and (name != "resumption" or exec_model == "wcet"))


def found_by_audit(functions, budget, exec_model="wcet"):
    _, result, sim, log = simulate(functions, budget, periods=2, exec_model=exec_model)
    checks = audit.check(sim, result, log, all_wcet=exec_model == "wcet")
    return {name for name, c in checks.items() if c.violations}


def test_audit_detects_violations(monkeypatch):
    f, g = function("f", npu(*[1_000] * 12)), function("g", npu(*[900] * 12))
    budget = {"f": 11_500, "g": 10_500}
    assert not found_by_audit([f, g], budget)

    def always(self, s, segment, t):
        self._start(s, segment, t, charged=True)
        return True

    with monkeypatch.context() as m:                # without the start rule
        m.setattr(Simulation, "_start_rule", always)
        assert {"period", "budget", "start"} <= found_by_audit([f, g], budget)
    with monkeypatch.context() as m:                # segments that exceed their WCET
        original = Workload._next_segment

        def too_long(self, job):
            original(self, job)
            job.segment.remaining_us += 1
        m.setattr(Workload, "_next_segment", too_long)
        assert {"time", "resumption"} <= found_by_audit([f, g], budget)


def test_audit_checks_the_start_rule_itself(monkeypatch):
    """The scheduler tests the actual time of a segment, which only the simulator
    knows, instead of its WCET. No budget and no period is exceeded."""
    f = function("f", Network("net", 1.0, tuple(Segment(True, 100, 1_000) for _ in range(60))))
    assert not found_by_audit([f], {"f": 5_000}, "uniform")
    monkeypatch.setattr(Simulation, "_need", lambda self, segment: segment.remaining_us)
    assert found_by_audit([f], {"f": 5_000}, "uniform") == {"start"}


def test_audit_detects_starts_after_a_suspension(monkeypatch):
    original = Simulation._start_rule

    def ignore_suspension(self, s, segment, t):
        if not original(self, s, segment, t):
            s.suspended_by = None
            self._start(s, segment, t, charged=True)
        return True
    monkeypatch.setattr(Simulation, "_start_rule", ignore_suspension)
    f = function("f", npu(*[1_000] * 12))
    assert {"budget", "start", "suspended"} <= found_by_audit([f], {"f": 5_500})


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
