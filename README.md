# Elastic reservations on a shared NPU: simulator and evaluation

Code and results for the letter

> S. Groesbrink, "Situation-Aware Elastic Reservations for Mixed-Criticality DNN Inference on a Shared NPU," manuscript, 2026.

Several neural networks of different criticality share one neural processing unit (NPU) that can switch between networks only at segment boundaries. Every function receives a periodic server. Guaranteed minimum budgets cover the safety-relevant results, and the remaining capacity is reassigned when the situation changes. This repository contains the simulator, the simulated drone case study, and a test of the budget formula on random systems.

All results are simulated. Nothing here was measured on hardware.

## Reproduce the numbers

Python 3.10 or newer; only Fig. 1 needs a package (matplotlib).

```bash
pip install -e ".[figure,test]"
python scripts/evaluate.py         # 8 min: evaluation.json, figure.json
python scripts/fault.py            # 3 min: fault.json
python scripts/random_systems.py   # 20 s: random_systems.json
python scripts/fig1.py             # fig1.pdf
python scripts/check_letter.py     # compares the numbers of the letter with these files
pytest
```

The times are for four cores. All random numbers are seeded, so the runs reproduce the files in `results/` exactly.

| In the letter | Script | File in `results/` |
|---|---|---|
| Table I, budgets, budget table, equation (4) | `check_letter.py` (equations in `npusim/budgets.py`) | |
| Table II, Section VI | `evaluate.py` | `evaluation.json` |
| Fig. 1 | `evaluate.py`, `fig1.py` | `figure.json`, `fig1.pdf` |
| Table II, last column, and the fault in Section VI | `fault.py` | `fault.json` |
| Proposition 2 on random systems | `random_systems.py` | `random_systems.json` |

## Code

| Module | Content |
|---|---|
| `npusim/drone.py` | the case study: networks, functions, escalation rates, missions |
| `npusim/budgets.py` | equations (1) to (4): capacity test, budget levels, budget table, share of guaranteed escalations |
| `npusim/kernel.py` | the servers, the start rule, and changes of the budget table |
| `npusim/workload.py` | frames, segments, escalations, deadlines |
| `npusim/methods.py` | the methods that the letter compares |
| `npusim/audit.py` | checks a finished run from its execution log, without the kernel's accounting |

`scripts/random_systems.py` shares no code with the simulator.

## Methods

| Name in the results | In the letter |
|---|---|
| `elastic` | Elastic: one entry of the budget table per situation |
| `fixed, person`, `fixed, obstacle` | Fixed: the escalation level always belongs to the same detector |
| `fixed, equal` | Fixed, equal: one server period per frame, and equal budgets for both detectors, which guarantee no escalation |
| `two NPUs` | Two NPUs: person detection has an NPU of its own |
| `elastic, 1 s late` | every change of situation is reported 1 s late |
| `... + idle` | servers may also use idle NPU time beyond their budgets |
| `no servers` | No servers: fixed priorities |

An escalation is *guaranteed* if its function holds the escalation level from the release to the deadline of the frame. It is *completed* if the result of the larger network is ready by the deadline, with or without a guarantee.

## Data and assumptions

The repository contains no third-party files, only the following published numbers, which are entered in `npusim/drone.py`.

| Quantity | Value | Source |
|---|---|---|
| Inference times on one C7x NPU of the TI AM67A, accuracies | Table I of the letter | model descriptions in TI's [edgeai-modelmaker](https://github.com/TexasInstruments/edgeai-tensorlab/tree/main/edgeai-modelmaker), retrieved on 18 December 2026 |
| Escalation rates | 30.5 %, 59.7 % | Wang et al., [IDK Cascades](https://arxiv.org/abs/1706.00885), UAI 2018 |
| Resumption of a preempted network | 59 µs | Choi and Rhu, PREMA, HPCA 2020, largest checkpoint latency |

The following values are assumptions:

- The WCET is 1.2 times the published time plus 4.8 % for the division into segments of at most 1 ms.
- Execution times are uniformly distributed between 75 % and 100 % of the WCET on the NPU, and between 90 % and 100 % on the CPU core. They are independent for every segment (`uniform`) or have the same share for all segments of a frame (`frame`). In a third set of runs, every segment takes its WCET (`wcet`).
- Pre- and postprocessing take at most 1.5 ms and 1.0 ms per frame on a CPU core reserved for the detector.
- The escalation rates in calm scenes are 5 % and 10 %, and an escalation is followed by another one with probability 0.7.
- The weights, the order of the mission phases, and their lengths are chosen for the case study.

Interference through the shared memory is not modeled.

## Changes in version 1.1.0

The numbers of the letter come from this version.

- The network of the inspection function follows from its budget level. Version 1.0.0 chose the largest network also at the two lower levels, which the budget table of the letter does not use, and ran the smallest one without a budget.
- All methods see the same escalations and execution times in a mission. In version 1.0.0, they differed between the methods.
- Only frames whose deadline lies inside the mission are counted, for all shares.
- New: the share of guaranteed escalations, the fixed partitioning with equal budgets, execution times that are correlated within a frame, and the response times of escalations and of the inspection function.
- The audit also checks the start rule at every start of a segment.
- Fig. 1 takes the suspensions from the execution log. Version 1.0.0 derived them from the schedule and missed one.

## Authorship

The AI assistant Claude (Anthropic) wrote the code under the direction of Stefan Groesbrink, who is responsible for it.

## License

[MIT](LICENSE). To cite this work, see [CITATION.cff](CITATION.cff).
