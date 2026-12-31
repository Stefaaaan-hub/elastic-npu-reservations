"""Event-driven simulation of periodic servers on NPUs and cores.

All servers share one period and are released at its multiples, each with the
budget that the current budget table gives it. The simulation advances from
event to event: period boundary, frame, deadline, change of situation, and end
of a segment. On every resource, servers are considered by fixed priority, the
order in which they are passed to :class:`Simulation`.

A core can switch between servers at any time. An NPU runs a segment to its end,
and a server starts one only by the start rule of the letter:

  a) its remaining budget covers the WCET of the segment, plus xi if the network
     was preempted, and
  b) the segment ends by the end of the period even in the worst case.

Otherwise the server is suspended until the next period.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field


class EventQueue:
    """Events in the order of time, kind, and insertion."""

    # A change of situation at a period boundary applies to the period that
    # starts, and a frame is dropped before the next one arrives.
    ORDER = {"situation": 0, "table": 0, "deadline": 1, "period": 2, "frame": 3}

    def __init__(self) -> None:
        self._heap: list = []
        self._count = itertools.count()

    def push(self, t: int, kind: str, data=None) -> None:
        heapq.heappush(self._heap, (t, self.ORDER[kind], next(self._count), kind, data))

    def next_time(self) -> int:
        return self._heap[0][0]

    def pop_due(self, t: int) -> list[tuple[str, object]]:
        out = []
        while self._heap and self._heap[0][0] == t:
            out.append(heapq.heappop(self._heap)[3:])
        return out


@dataclass
class Server:
    function: str
    resource: str
    minimum_us: int                 # guaranteed budget
    # state in the current period
    budget_us: int = 0
    charged_us: int = 0             # an NPU segment is charged when it starts
    suspended_by: str | None = None     # condition of the start rule, "a" or "b"
    executed_us: int = 0
    always_busy: bool = True        # had work whenever it had budget

    @property
    def id(self) -> str:
        return f"{self.function}@{self.resource}"

    @property
    def left_us(self) -> int:
        return 0 if self.suspended_by else self.budget_us - self.charged_us


@dataclass
class Result:
    jobs: list = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    busy_us: dict[str, int] = field(default_factory=dict)                       # per server
    budget_changes: list[tuple[int, str, int]] = field(default_factory=list)    # time, server, budget
    suspensions: list[tuple[int, str, str]] = field(default_factory=list)       # time, server, condition


@dataclass
class Running:
    """A segment on an NPU."""

    server: Server
    segment: object
    end_us: int
    charged: bool                   # False if it runs in idle time, beyond the budget


class Simulation:
    def __init__(self, servers: list[Server], workload, *, period_us: int, xi_us: int,
                 tables: dict[str, dict[str, int]], phases: list, report_delay_us: int = 0,
                 use_idle_time: bool = False):
        """``tables`` maps situation -> server id -> budget. A change of situation
        is reported ``report_delay_us`` late. With ``use_idle_time``, servers with
        work may use an NPU beyond their budgets while no server with budget can
        start a segment."""
        self.servers = {s.id: s for s in servers}
        self.workload = workload
        self.period_us, self.xi_us = period_us, xi_us
        self.tables, self.phases = tables, phases
        self.report_delay_us, self.use_idle_time = report_delay_us, use_idle_time
        self.npus = sorted({s.resource for s in servers if s.resource.startswith("npu")})
        self.table = tables[phases[0].situation]
        self.horizon_us = phases[-1].end_us
        self.period_start_us = 0
        self.queue = EventQueue()
        self.result = Result(busy_us={sid: 0 for sid in self.servers})
        self._on_npu: dict[str, Running] = {}
        self._last_job: dict[str, object] = {}          # per NPU
        self.queue.push(0, "period")
        for phase in phases[1:]:
            self.queue.push(phase.start_us, "situation", phase.situation)
        workload.attach(self)

    def run(self) -> Result:
        t = 0
        while t < self.horizon_us:
            for kind, data in self.queue.pop_due(t):
                self._handle(t, kind, data)
            running = self._dispatch(t)
            t_next = min([self.horizon_us, self.queue.next_time()]
                         + [self._stops_at(s, segment, t) for s, segment in running.values()])
            assert t_next > t
            for s, segment in running.values():
                self._execute(s, segment, t, t_next)
            t = t_next
        self.result.jobs = self.workload.records
        return self.result

    # ------------------------------------------------------------------ events

    def _handle(self, t: int, kind: str, data) -> None:
        if kind == "period":
            self._start_period(t)
        elif kind == "situation":
            self.workload.situation = data
            if self.report_delay_us:
                self.queue.push(t + self.report_delay_us, "table", data)
            else:
                self.table = self.tables[data]      # read at the next period boundary
        elif kind == "table":
            self.table = self.tables[data]
        else:
            self.workload.handle(t, kind, data)

    def _start_period(self, t: int) -> None:
        for s in self.servers.values():
            if t > 0:
                self._check_minimum(s, t)
            budget = self.table[s.id]
            if budget != s.budget_us or t == 0:
                self.result.budget_changes.append((t, s.id, budget))
            s.budget_us, s.charged_us, s.executed_us = budget, 0, 0
            s.suspended_by, s.always_busy = None, True
        for resource in {s.resource for s in self.servers.values()}:
            total = sum(s.budget_us for s in self.servers.values() if s.resource == resource)
            if total > self.period_us:
                self.result.violations.append(f"{resource} at {t} us: budgets of {total} us")
        self.period_start_us = t
        self.queue.push(t + self.period_us, "period")

    def _check_minimum(self, s: Server, t: int) -> None:
        """A server that always had work must have received its minimum, except for
        what it gave up by condition a)."""
        received = s.executed_us
        if s.suspended_by == "a":
            received += s.budget_us - s.charged_us
        if s.budget_us and s.always_busy and received < min(s.budget_us, s.minimum_us):
            self.result.violations.append(f"{s.id}: only {received} us in the period before {t} us")

    # ------------------------------------------------------------------ scheduling

    def _dispatch(self, t: int) -> dict[str, tuple[Server, object]]:
        """Resource -> server and segment that run from ``t`` on."""
        waiting: dict[str, list] = {}
        for s in self.servers.values():
            if s.left_us <= 0:
                continue
            segment = self.workload.ready(s)
            if segment is None:
                s.always_busy = False
            else:
                waiting.setdefault(s.resource, []).append((s, segment))
        running = {}
        for resource, candidates in waiting.items():
            if resource not in self.npus:
                running[resource] = candidates[0]
            elif resource in self._on_npu:
                now = self._on_npu[resource]
                running[resource] = now.server, now.segment
            else:
                for s, segment in candidates:
                    if self._start_rule(s, segment, t):
                        running[resource] = s, segment
                        break
        for npu in self.npus:
            if npu in self._on_npu:
                running.setdefault(npu, (self._on_npu[npu].server, self._on_npu[npu].segment))
            elif self.use_idle_time:
                self._use_idle_time(npu, t, running)
        return running

    def _need(self, segment) -> int:
        return segment.wcet_us + (self.xi_us if segment.job.preempted else 0)

    def _start_rule(self, s: Server, segment, t: int) -> bool:
        need = self._need(segment)
        if need > s.left_us:
            s.suspended_by = "a"
        elif t + need > self.period_start_us + self.period_us:
            s.suspended_by = "b"
        else:
            self._start(s, segment, t, charged=True)
            return True
        self.result.suspensions.append((t, s.id, s.suspended_by))
        return False

    def _use_idle_time(self, npu: str, t: int, running: dict) -> None:
        for s in self.servers.values():
            segment = self.workload.ready(s) if s.resource == npu else None
            if segment is not None and t + self._need(segment) <= self.period_start_us + self.period_us:
                self._start(s, segment, t, charged=False)
                running[npu] = s, segment
                return

    def _start(self, s: Server, segment, t: int, charged: bool) -> None:
        job, last = segment.job, self._last_job.get(s.resource)
        if job.preempted:
            segment.remaining_us += self.xi_us
            job.preempted = False
        if last is not None and last is not job and last.inside_network(s.resource):
            last.preempted = True
        self._last_job[s.resource] = job
        if charged:
            s.charged_us += segment.remaining_us
        self._on_npu[s.resource] = Running(s, segment, t + segment.remaining_us, charged)

    # ------------------------------------------------------------------ execution

    def _stops_at(self, s: Server, segment, t: int) -> int:
        if s.resource in self.npus:
            return self._on_npu[s.resource].end_us
        return t + min(s.left_us, segment.remaining_us)

    def _execute(self, s: Server, segment, t0: int, t1: int) -> None:
        now = self._on_npu.get(s.resource)
        if now is None:
            s.charged_us += t1 - t0
        if now is None or now.charged:
            s.executed_us += t1 - t0
        self.result.busy_us[s.id] += t1 - t0
        segment.remaining_us -= t1 - t0
        self.workload.progress(segment, s, t0, t1)
        if now is not None and t1 >= now.end_us:
            del self._on_npu[s.resource]
