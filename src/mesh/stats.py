from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

Z95 = 1.959963984540054
RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


class Verdict(StrEnum):
    BETTER = "better"
    WORSE = "worse"
    NOT_ENOUGH_EVIDENCE = "not enough evidence"


@dataclass(frozen=True)
class Interval:
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


@dataclass(frozen=True)
class Rate:
    successes: int
    trials: int
    interval: Interval

    @property
    def value(self) -> float:
        return self.successes / self.trials


@dataclass(frozen=True)
class Comparison:
    a: Rate
    b: Rate
    both_succeed: int
    only_b_succeeds: int
    only_a_succeeds: int
    both_fail: int
    difference: float
    difference_interval: Interval
    verdict: Verdict


def wilson(successes: int, trials: int, z: float = Z95) -> Interval:
    if trials == 0:
        raise ValueError("a rate needs at least one trial")
    p = successes / trials
    denom = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denom
    return Interval(max(0.0, centre - half), min(1.0, centre + half))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED) -> Interval:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("paired outcomes must be two equal-length, non-empty vectors")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(a), size=(resamples, len(a)))
    diffs = (b - a)[picks].mean(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return Interval(float(low), float(high))


def compare(a: np.ndarray, b: np.ndarray) -> Comparison:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    interval = paired_bootstrap(a, b)
    if interval.excludes_zero():
        verdict = Verdict.BETTER if interval.low > 0 else Verdict.WORSE
    else:
        verdict = Verdict.NOT_ENOUGH_EVIDENCE
    n = len(a)
    return Comparison(
        a=Rate(int(a.sum()), n, wilson(int(a.sum()), n)),
        b=Rate(int(b.sum()), n, wilson(int(b.sum()), n)),
        both_succeed=int((a & b).sum()),
        only_b_succeeds=int((~a & b).sum()),
        only_a_succeeds=int((a & ~b).sum()),
        both_fail=int((~a & ~b).sum()),
        difference=float(b.mean() - a.mean()),
        difference_interval=interval,
        verdict=verdict,
    )
