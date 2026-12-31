"""Equations (1) to (4) of the letter: budget levels, budget table, guaranteed share.

    (1)  capacity test    sum of the budgets <= server period
    (2)  budget           Theta(C) = L + (C + c) / N,   L = longest segment + xi
    (3)  value of a combination of budget levels in one situation
    (4)  expected share of the escalations whose function holds the escalation level

C is the NPU time up to the result, including a resumption before every segment
but the first of a network, and c the processing time on the CPU core.

A combination of budget levels is a tuple of level indices (person, obstacle,
inspection): 0 or 1 for the minimum and the escalation level of a detector, and
0 to 3 for no budget or the network of the inspection function.
"""

from __future__ import annotations

import math
from itertools import product

from .drone import (DWELL_US, FRAME_US, FUNCTIONS, INSPECTION, MISSION, N, OBSTACLE, PERSON,
                    POST_US, PRE_US, SITUATIONS, XI_US)

Levels = dict[str, list[int]]
Combination = tuple[int, int, int]
Table = dict[str, Combination]                  # situation -> combination
DETECTORS = (PERSON, OBSTACLE)


def scaled(wcets: list[int], scale: float) -> list[int]:
    return [math.ceil(w * scale) for w in wcets]


def network_time(wcets: list[int]) -> int:
    return sum(wcets) + (len(wcets) - 1) * XI_US


def budget(work_us: int, longest_us: int, periods: int = N) -> int:
    """Equation (2), rounded up to whole microseconds; ``work_us`` is C + c."""
    return longest_us + XI_US - (-work_us // periods)


def levels(scale: float = 1.0, periods: int = N) -> Levels:
    """Budget levels per function; ``scale`` multiplies the WCETs on the NPU, and
    ``periods`` is the number of server periods per frame."""
    out = {}
    for name, f in FUNCTIONS.items():
        nets = [scaled(n.npu_wcets, scale) for n in f.networks]
        longest = max(max(n) for n in nets)
        if f.hi:
            small, large = map(network_time, nets)
            core = PRE_US + POST_US
            out[name] = [budget(small + core, longest, periods),
                         budget(small + large + core, longest, periods)]
        else:
            out[name] = [0] + [budget(network_time(n), longest, periods) for n in nets]
    return out


def used(lv: Levels, c: Combination) -> int:
    return lv[PERSON][c[0]] + lv[OBSTACLE][c[1]] + lv[INSPECTION][c[2]]


def combinations(lv: Levels, periods: int = N) -> list[Combination]:
    """All combinations that pass the capacity test (1)."""
    return [c for c in product(range(2), range(2), range(4)) if used(lv, c) <= FRAME_US // periods]


def maximal(combos: list[Combination]) -> list[Combination]:
    """The combinations in which no level can be raised: the fixed partitionings."""
    return [c for c in combos
            if not any(d != c and all(x >= y for x, y in zip(d, c)) for d in combos)]


def escalation_rates() -> dict[str, tuple[float, float]]:
    """Situation -> escalation rates of the two detectors."""
    return {s: tuple(float(FUNCTIONS[k].escalation[s]) for k in DETECTORS) for s in SITUATIONS}


def best(combos: list[Combination], lv: Levels, situation: str,
         rates: tuple[float, float] | None = None) -> Combination:
    """The combination with the highest value (3); ties go to the smaller budgets.
    The accuracies of the small networks are the same in every combination and left
    out."""
    rates = rates or escalation_rates()[situation]
    lo = FUNCTIONS[INSPECTION]
    accuracy = [0.0] + [n.accuracy for n in lo.networks]

    def value(c: Combination) -> float:
        v = 0.0
        for k, name in enumerate(DETECTORS):
            small, large = FUNCTIONS[name].networks
            v += FUNCTIONS[name].importance * c[k] * rates[k] * (large.accuracy - small.accuracy)
        return v + (lo.importance * accuracy[c[2]] if situation in lo.counts_in else 0)

    return max(combos, key=lambda c: (round(value(c), 12), -used(lv, c)))


def elastic_table(scale: float = 1.0, periods: int = N) -> Table:
    lv = levels(scale, periods)
    combos = combinations(lv, periods)
    return {s: best(combos, lv, s) for s in SITUATIONS}


def tables() -> dict[str, Table]:
    """The elastic table, the fixed partitionings, and the table for two NPUs."""
    out = {"elastic": elastic_table()}
    for c in maximal(combinations(levels())):
        name = {(1, 0): "fixed, person", (0, 1): "fixed, obstacle"}[c[:2]]
        out[name] = {s: c for s in SITUATIONS}
    out["two NPUs"] = {s: (1, 1, 3) for s in SITUATIONS}    # person detection on an NPU of its own
    return out


def equal_split() -> dict[str, int]:
    """Budgets of a fixed partitioning with one server period per frame: the level of
    the largest network for the inspection function, and equal halves of the rest for
    the detectors. A half is less than the escalation level."""
    lo = levels(periods=1)[INSPECTION][-1]
    half = (FRAME_US - lo) // 2
    return {PERSON: half, OBSTACLE: half, INSPECTION: lo}


def mean_time() -> dict[str, float]:
    """Mean time in seconds that a mission spends in each situation."""
    return {s: MISSION.count(s) * sum(DWELL_US[s]) / 2e6 for s in SITUATIONS}


def guaranteed_share(table: Table, rates: dict[str, tuple[float, float]] | None = None) -> float:
    """Equation (4)."""
    rates, time = rates or escalation_rates(), mean_time()
    return (sum(time[s] * sum(table[s][k] * rates[s][k] for k in (0, 1)) for s in SITUATIONS)
            / sum(time[s] * sum(rates[s]) for s in SITUATIONS))
