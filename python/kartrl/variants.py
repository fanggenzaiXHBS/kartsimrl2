"""Named evaluation variant sets shared by the trainer and the eval tools.

A variant is (grid slot, [(decision, forced direction), ...]). The trainer's
historical 8 variants are only four different races (a forced left at
decisions 3-4 equals what the policy does anyway) weighted 3:3:1:1, and the
same four races were used both to select a checkpoint and to report it.
`select18` / `holdout18` are the wider ruler: the unperturbed slot-0 and
slot-1 races (index 0 is the benchmark configuration) plus one forced
steering decision at 3..6 (select) or 7..10 (holdout) on both slots. Select
is for choosing, holdout is only for confirming a choice made on select.
"""
from __future__ import annotations


def legacy8():
    out = []
    for slot, steer in [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 0), (1, 0)]:
        out.append((slot, [] if steer == 0 else [(3, steer), (4, steer)]))
    return out


def _grid(steps):
    out = [(0, []), (1, [])]
    for step in steps:
        for steer in (1, 2):
            for slot in (0, 1):
                out.append((slot, [(step, steer)]))
    return out


def select18():
    return _grid((3, 4, 5, 6))


def holdout18():
    return _grid((7, 8, 9, 10))


VARIANT_SETS = {
    "legacy8": legacy8,
    "select18": select18,
    "holdout18": holdout18,
}
