import numpy as np
import pytest

from mesh.stats import Verdict, compare, paired_bootstrap, wilson


def test_wilson_matches_the_prd_example():
    interval = wilson(25, 50)
    assert interval.low == pytest.approx(0.3664, abs=1e-4)
    assert interval.high == pytest.approx(0.6336, abs=1e-4)


def test_wilson_stays_inside_zero_and_one():
    assert wilson(0, 10).low == pytest.approx(0.0, abs=1e-12)
    assert wilson(10, 10).high == pytest.approx(1.0, abs=1e-12)
    assert 0 < wilson(0, 10).high < 0.35


def test_bootstrap_is_reproducible_and_brackets_the_difference():
    rng = np.random.default_rng(1)
    a = rng.random(300) < 0.8
    b = a | (rng.random(300) < 0.3)
    first, second = paired_bootstrap(a, b), paired_bootstrap(a, b)
    assert first == second
    assert first.low < b.mean() - a.mean() < first.high


def test_identical_variants_are_not_enough_evidence():
    a = np.array([True, False] * 100)
    result = compare(a, a.copy())
    assert result.verdict is Verdict.NOT_ENOUGH_EVIDENCE
    assert result.difference == 0
    assert result.only_a_succeeds == result.only_b_succeeds == 0


def test_verdict_follows_the_sign_of_a_clear_difference():
    a = np.array([True] * 100 + [False] * 100)
    b = np.array([True] * 180 + [False] * 20)
    assert compare(a, b).verdict is Verdict.BETTER
    assert compare(b, a).verdict is Verdict.WORSE
    result = compare(a, b)
    assert (result.both_succeed, result.only_b_succeeds, result.only_a_succeeds, result.both_fail) == (100, 80, 0, 20)


def test_pairing_tightens_the_interval_when_outcomes_move_together():
    rng = np.random.default_rng(2)
    a = rng.random(400) < 0.8
    b = a.copy()
    flip = rng.choice(np.flatnonzero(~a), size=15, replace=False)
    b[flip] = True
    paired = paired_bootstrap(a, b)
    shuffled = paired_bootstrap(a, rng.permutation(b))
    assert paired.high - paired.low < shuffled.high - shuffled.low
    assert compare(a, b).verdict is Verdict.BETTER
