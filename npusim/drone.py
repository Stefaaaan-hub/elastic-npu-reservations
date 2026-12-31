"""The drone case study: networks, functions, situations, and the mission.

Sources
  Inference times on one of the two C7x NPUs of the TI AM67A, and accuracies:
    model descriptions in TI's edgeai-modelmaker, retrieved on 18 December 2026,
    https://github.com/TexasInstruments/edgeai-tensorlab (edgeai-modelmaker,
    ai_modules/vision/training, detection.py and classification.py).
  Escalation rates 30.5 % and 59.7 %:
    Wang et al., "IDK Cascades", UAI 2018, https://arxiv.org/abs/1706.00885.
  Cost of a resumption, 59 us:
    largest checkpoint latency in Choi and Rhu, "PREMA", HPCA 2020.

Assumptions
  WCET = 1.2 x published time, plus the overhead of the division into segments;
  shortest execution time = 75 % of the WCET on the NPU and 90 % on the core;
  pre- and postprocessing of 1.5 ms and 1.0 ms; escalation rates of 5 % and 10 %
  in calm scenes; the length of the bursts, the phases, and the importances.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction

PERIOD_US = 22_222                  # server period
FRAME_US = 66_666                   # frame period and relative deadline, 15 frames/s
N = FRAME_US // PERIOD_US           # server periods per frame
XI_US = 59                          # resumption of a preempted network
DELTA_US = 1_000                    # longest segment
PRE_US, POST_US = 1_500, 1_000      # processing on the core before and after the small network
WCET_FACTOR = 1.2
STAY_ESCALATED = Fraction(7, 10)    # probability that an escalation is followed by another one


@dataclass(frozen=True)
class Segment:
    on_npu: bool                    # otherwise on the core of the function
    bcet_us: int
    wcet_us: int


@dataclass(frozen=True)
class Network:
    name: str
    accuracy: float
    segments: tuple[Segment, ...]

    @property
    def npu_wcets(self) -> list[int]:
        return [s.wcet_us for s in self.segments if s.on_npu]


@dataclass(frozen=True)
class Function:
    """A HI function is a cascade of a small and a larger network. A LO function
    runs one of its networks, and its result counts only in some situations."""

    name: str
    hi: bool
    importance: float
    networks: tuple[Network, ...]
    escalation: dict[str, Fraction] | None = None       # HI: rate per situation
    counts_in: tuple[str, ...] = ()                     # LO: situations


def npu_segments(published_ms: float) -> tuple[Segment, ...]:
    """Equal segments of at most DELTA_US. The division costs 5 % of the time at
    2 ms per segment, which the published time is assumed to include, and
    inversely more for shorter segments: 1.10 / 1.05, that is 4.8 % at 1 ms."""
    total = published_ms * 1000 * WCET_FACTOR * (1 + 0.05 * 2000 / DELTA_US) / 1.05
    n = math.ceil(total / DELTA_US)
    wcets = [int(total // n)] * n
    wcets[-1] += round(total) - sum(wcets)
    return tuple(Segment(True, int(w * 0.75), w) for w in wcets)


def network(name: str, published_ms: float, accuracy: float, core: bool = False) -> Network:
    segments = npu_segments(published_ms)
    if core:
        pre, post = (Segment(False, int(w * 0.9), w) for w in (PRE_US, POST_US))
        segments = (pre, *segments, post)
    return Network(name, accuracy, segments)


# accuracy: COCO AP50 of the detectors, ImageNet top-1 of the classifiers
CASCADE = (network("YOLOX-nano-lite", 8.87, 0.401, core=True),
           network("YOLOX-tiny-lite", 15.35, 0.474))
CLASSIFIERS = (network("MobileNetV2-lite", 4.03, 0.7213),
               network("RegNetX-400MF", 5.25, 0.7283),
               network("RegNetX-800MF", 5.95, 0.7521))

SITUATIONS = ("transit", "inspection", "approach", "landing")
MISSION = ("transit", "inspection", "transit", "approach", "landing")
DWELL_US = {"transit": (8_000_000, 15_000_000), "inspection": (10_000_000, 20_000_000),
            "approach": (5_000_000, 10_000_000), "landing": (5_000_000, 10_000_000)}


def rates(*values: str) -> dict[str, Fraction]:
    return dict(zip(SITUATIONS, map(Fraction, values)))


PERSON, OBSTACLE, INSPECTION = "person", "obstacle", "inspection"
FUNCTIONS = {f.name: f for f in (           # in the order of their priorities
    Function(PERSON, True, 10, CASCADE, rates("0.05", "0.10", "0.305", "0.597")),
    Function(OBSTACLE, True, 8, CASCADE, rates("0.305", "0.10", "0.305", "0.05")),
    Function(INSPECTION, False, 5, CLASSIFIERS, counts_in=("inspection",)))}


@dataclass(frozen=True)
class Phase:
    start_us: int
    end_us: int
    situation: str


def mission(seed: int) -> list[Phase]:
    """The phases of one mission, with random lengths."""
    rng = random.Random(f"{seed}/situations")
    phases, t = [], 0
    for situation in MISSION:
        end = t + rng.randint(*DWELL_US[situation])
        phases.append(Phase(t, end, situation))
        t = end
    return phases
