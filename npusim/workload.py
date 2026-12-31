"""What runs inside the servers: frames, segments, and escalations.

Every function releases a job per frame. The job of a HI function runs the small
network and, if that one is unsure, the larger one; the job of a LO function runs
the largest network that its budget guarantees, or none if that is 0. At the
deadline an incomplete job is dropped after the running segment, and the result of
the last complete network counts.

Whether the small network is unsure follows a Markov chain per function: an
escalation is followed by another one with the probability STAY_ESCALATED, and the
other transition probability keeps the escalation rate of the situation at the
release.

Every job draws its random numbers from a generator of its own, which depends only
on the mission, the function, and the frame. In a mission, all methods thus see the
same escalations and the same execution times.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .budgets import budget, network_time
from .drone import FRAME_US, STAY_ESCALATED, Function, Network
from .kernel import Server


@dataclass(eq=False)
class RunningSegment:
    job: "Job"
    on_npu: bool
    remaining_us: int
    bcet_us: int
    wcet_us: int


@dataclass(eq=False)
class Job:
    name: str
    function: Function
    release_us: int
    deadline_us: int
    situation: str                          # at the release
    networks: tuple[Network, ...]
    rng: random.Random
    unsure: bool = False                    # whether the small network will be unsure
    share: float = 0.0                      # exec_model "frame": 0 shortest time, 1 WCET
    network: int = 0                        # index of the current network
    index: int = 0                          # index of the current segment in it
    segment: RunningSegment | None = None   # None once complete or dropped
    completed: int = 0                      # number of complete networks
    escalated: bool = False
    preempted: bool = False                 # the next segment needs a resumption

    def ready_on(self, resource: str) -> bool:
        return self.segment is not None and self.segment.on_npu == resource.startswith("npu")

    def inside_network(self, resource: str) -> bool:
        """Has started the current network and continues it on ``resource``. Only
        then does another network preempt it."""
        return self.ready_on(resource) and self.index > 0


@dataclass(frozen=True)
class Record:
    """Outcome of one job. ``on_time`` refers to the first network."""

    name: str
    function: str
    hi: bool
    situation: str
    release_us: int
    deadline_us: int
    on_time: bool
    escalated: bool
    escalation_completed: bool
    accuracy: float                         # of the result; 0 if there is none or it does not count


EXEC_MODELS = ("uniform", "frame", "wcet")


class Workload:
    def __init__(self, functions: list[Function], seed: int, exec_model: str = "uniform",
                 situation: str = "transit"):
        """``exec_model``: "uniform" for uniformly distributed execution times,
        independent for every segment, "frame" for the same distribution with one
        random number for all segments of a frame, "wcet" for the WCETs."""
        if exec_model not in EXEC_MODELS:
            raise ValueError(f"exec_model must be one of {', '.join(EXEC_MODELS)}")
        self.functions, self.exec_model, self.situation = functions, exec_model, situation
        self.seed = seed
        self.jobs: dict[str, Job | None] = {f.name: None for f in functions}
        self.records: list[Record] = []
        self._count = {f.name: 0 for f in functions}
        self._unsure = {f.name: False for f in functions}       # in the latest frame

    # ------------------------------------------------------------------ called by the kernel

    def attach(self, sim) -> None:
        self.sim = sim
        for f in self.functions:
            sim.queue.push(0, "frame", f)

    def handle(self, t: int, kind: str, data) -> None:
        if kind == "frame":
            self._release(data, t)
        elif self.jobs[data.function.name] is data:         # deadline of an incomplete job
            data.segment = None
            self._close(data)

    def ready(self, server: Server) -> RunningSegment | None:
        job = self.jobs[server.function]
        return job.segment if job is not None and job.ready_on(server.resource) else None

    def progress(self, segment: RunningSegment, server: Server, t0: int, t1: int) -> None:
        job = segment.job
        if segment.remaining_us > 0 or job.segment is not segment:
            return                                          # not complete, or job dropped
        job.index += 1
        if job.index == len(job.networks[job.network].segments):
            job.completed += 1
            if job.network + 1 < len(job.networks) and job.unsure:
                job.escalated, job.network, job.index = True, 1, 0
            else:
                job.segment = None
                self._close(job)
                return
        self._next_segment(job)

    # ------------------------------------------------------------------ jobs

    def _release(self, f: Function, t: int) -> None:
        self.sim.queue.push(t + FRAME_US, "frame", f)
        networks = f.networks if f.hi else self.choose_network(f)
        name = f"{f.name}#{self._count[f.name]}"
        job = Job(name, f, t, t + FRAME_US, self.situation, networks,
                  random.Random(f"{self.seed}/{name}"))
        if len(networks) > 1:
            job.unsure = self._draw_unsure(job)
        if self.exec_model == "frame":
            job.share = job.rng.random()
        self._count[f.name] += 1
        self.jobs[f.name] = job
        if not networks:                                    # paused: a frame without a result
            self._close(job)
            return
        self._next_segment(job)
        self.sim.queue.push(job.deadline_us, "deadline", job)

    def choose_network(self, f: Function) -> tuple[Network, ...]:
        """The largest network of a LO function whose budget level (2) its server
        holds at the release, or none: the function pauses."""
        held = next(s.budget_us for s in self.sim.servers.values()
                    if s.function == f.name and s.resource.startswith("npu"))
        longest = max(w for n in f.networks for w in n.npu_wcets)
        periods = FRAME_US // self.sim.period_us
        fits = [n for n in f.networks
                if budget(network_time(n.npu_wcets), longest, periods) <= held]
        return tuple(fits[-1:])

    def _next_segment(self, job: Job) -> None:
        s = job.networks[job.network].segments[job.index]
        time = {"uniform": lambda: job.rng.randint(s.bcet_us, s.wcet_us),
                "frame": lambda: round(s.bcet_us + job.share * (s.wcet_us - s.bcet_us)),
                "wcet": lambda: s.wcet_us}[self.exec_model]()
        job.segment = RunningSegment(job, s.on_npu, time, s.bcet_us, s.wcet_us)

    def _draw_unsure(self, job: Job) -> bool:
        name, p = job.function.name, job.function.escalation[job.situation]
        if self._unsure[name]:
            p = STAY_ESCALATED
        elif p < 1:
            p = min(1, p * (1 - STAY_ESCALATED) / (1 - p))
        self._unsure[name] = job.rng.random() < p
        return self._unsure[name]

    def _close(self, job: Job) -> None:
        f = job.function
        self.jobs[f.name] = None
        counts = job.completed > 0 and (f.hi or job.situation in f.counts_in)
        self.records.append(Record(
            job.name, f.name, f.hi, job.situation, job.release_us, job.deadline_us,
            job.completed > 0, job.escalated, job.completed > 1,
            job.networks[job.completed - 1].accuracy if counts else 0.0))
        if f.hi and not job.completed:
            self.sim.result.violations.append(f"{job.name}: no result by {job.deadline_us} us")


class PriorityWorkload(Workload):
    """No servers for the functions: one server owns each resource and runs the
    segments of all functions by fixed priorities, small networks of the HI
    functions first, then their larger networks, then the LO functions."""

    def ready(self, server: Server) -> RunningSegment | None:
        jobs = [j for j in self.jobs.values() if j is not None and j.ready_on(server.resource)
                and (j.segment.on_npu or server.resource == f"core_{j.function.name}")]
        if not jobs:
            return None
        order = [f.name for f in self.functions]
        return min(jobs, key=lambda j: (j.network if j.function.hi else 2,
                                        order.index(j.function.name))).segment

    def choose_network(self, f: Function) -> tuple[Network, ...]:
        return f.networks[-1:]              # no budget limits the choice
