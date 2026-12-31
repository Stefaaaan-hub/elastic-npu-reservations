"""Re-checks a finished run from its execution log, independently of the kernel.

:class:`Log` wraps the workload and records every piece of execution that the
kernel reports. :func:`check` then tests the run with this log, the budgets, and
the parameters alone, without the kernel's own accounting:

  exclusive   at most one segment runs on a resource at any time
  contiguous  an NPU segment runs without interruption
  length      the WCET of an NPU segment is at most delta
  period      an NPU segment lies inside one server period
  budget      a server executes at most its budget per period
  time        a complete segment takes between its shortest time and its WCET,
              plus xi where a resumption is due
  resumption  xi is paid exactly when another network ran in between (exact if all
              segments take their WCET)
  deadline    every guaranteed result is ready by its deadline
  dropped     no job runs after its deadline, except for the end of an NPU segment
  kernel      the kernel itself recorded no violation (minima, capacity, deadlines)
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass, field

from .drone import DELTA_US

CHECKS = ("exclusive", "contiguous", "length", "period", "budget", "time", "resumption",
          "deadline", "dropped", "kernel")


@dataclass(eq=False)
class LoggedSegment:
    number: int                     # in the order of the first execution
    job: object
    server: str
    resource: str
    network: int
    index: int
    bcet_us: int
    wcet_us: int
    pieces: list[tuple[int, int]] = field(default_factory=list)
    complete: bool = False

    @property
    def start_us(self) -> int:
        return self.pieces[0][0]

    @property
    def end_us(self) -> int:
        return self.pieces[-1][1]


class Log:
    """Passes every call on to the workload and records the execution."""

    def __init__(self, workload):
        self.workload = workload
        self.segments: list[LoggedSegment] = []
        self.first_result: dict[str, int] = {}              # job -> small network complete
        self._of: dict[int, LoggedSegment] = {}
        self._keep = []                                     # so that ids stay unique

    def __getattr__(self, name):
        return getattr(self.workload, name)

    def __setattr__(self, name, value):
        if name == "situation":                             # set by the kernel
            self.workload.situation = value
        else:
            super().__setattr__(name, value)

    def progress(self, segment, server, t0: int, t1: int) -> None:
        job = segment.job
        if id(segment) not in self._of:
            entry = LoggedSegment(len(self.segments), job, server.id, server.resource, job.network,
                                  job.index, segment.bcet_us, segment.wcet_us)
            self._of[id(segment)] = entry
            self._keep.append(segment)
            self.segments.append(entry)
        entry = self._of[id(segment)]
        entry.pieces.append((t0, t1))
        self.workload.progress(segment, server, t0, t1)
        entry.complete = segment.remaining_us <= 0
        if job.completed and job.name not in self.first_result:
            self.first_result[job.name] = t1


@dataclass
class Check:
    checked: int = 0
    violations: list[str] = field(default_factory=list)

    def test(self, ok: bool, message: str) -> None:
        self.checked += 1
        if not ok:
            self.violations.append(message)


def check(sim, result, log: Log, all_wcet: bool) -> dict[str, Check]:
    out = {name: Check() for name in CHECKS}
    per_resource, per_job = defaultdict(list), defaultdict(list)
    for s in log.segments:
        per_resource[s.resource].append(s)
        per_job[s.job.name].append(s)
    on_npu = [s for s in log.segments if s.resource in sim.npus]

    for resource, segments in per_resource.items():
        pieces = sorted(p for s in segments for p in s.pieces)
        for a, b in zip(pieces, pieces[1:]):
            out["exclusive"].test(b[0] >= a[1], f"{resource}: {a} overlaps {b}")

    for s in on_npu:
        name = f"{s.job.name}, network {s.network}, segment {s.index}"
        out["contiguous"].test(all(a[1] == b[0] for a, b in zip(s.pieces, s.pieces[1:])), name)
        out["length"].test(s.wcet_us <= DELTA_US, name)
        out["period"].test(s.start_us // sim.period_us == (s.end_us - 1) // sim.period_us, name)

    budgets, executed = defaultdict(list), defaultdict(int)
    for t, server, b in result.budget_changes:
        budgets[server].append((t, b))
    for s in log.segments:
        for t0, t1 in s.pieces:
            while t0 < t1:                                  # split at period boundaries
                k = t0 // sim.period_us
                end = min(t1, (k + 1) * sim.period_us)
                executed[s.server, k] += end - t0
                t0 = end
    for (server, k), time in executed.items():
        budget = [b for t, b in budgets[server] if t <= k * sim.period_us][-1]
        out["budget"].test(time <= budget, f"{server}, period {k}: {time} > {budget} us")

    previous = {b.number: a for segments in per_job.values() for a, b in zip(segments, segments[1:])}
    starts = {npu: sorted((s.start_us, s.number, s.job.name) for s in per_resource[npu])
              for npu in sim.npus}
    for s in log.segments:
        if not s.complete:
            continue
        name, xi = f"{s.job.name}, network {s.network}, segment {s.index}", 0
        before = previous.get(s.number)
        if s.resource in sim.npus and s.index > 0 and before.resource == s.resource:
            lst = starts[s.resource]
            between = lst[bisect.bisect_left(lst, (before.end_us,)):
                          bisect.bisect_left(lst, (s.start_us,))]
            if any(job != s.job.name for _, _, job in between):
                xi = sim.xi_us
        time = s.end_us - s.start_us if s.resource in sim.npus else sum(b - a for a, b in s.pieces)
        out["time"].test(s.bcet_us <= time - xi <= s.wcet_us, name)
        if all_wcet and s.resource in sim.npus:
            out["resumption"].test(time == s.wcet_us + xi, name)

    for name, segments in per_job.items():
        job = segments[0].job
        if job.function.hi and job.deadline_us <= sim.horizon_us:
            done = log.first_result.get(name)
            out["deadline"].test(done is not None and done <= job.deadline_us, name)
        for s in segments:
            out["dropped"].test(s.end_us <= job.deadline_us or
                                (s.resource in sim.npus and s.start_us < job.deadline_us), name)

    out["kernel"].checked = 1
    out["kernel"].violations = list(result.violations)
    return out
