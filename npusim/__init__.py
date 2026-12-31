"""Simulator for periodic servers with elastic budgets on a shared NPU.

All times are integer microseconds; their names end in ``_us``.

    drone       the case study: networks, functions, situations, mission
    budgets     equations (1) to (4) of the letter: budget levels and budget table
    kernel      event-driven simulation of the servers and the start rule
    workload    frames, segments, and escalations of the functions
    methods     the methods that the letter compares
    audit       re-checks a finished run from its execution log
"""
