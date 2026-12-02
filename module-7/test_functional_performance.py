"""Lesson "Functional performance testing of probabilistic systems": metrics with a margin of error and a confidence level."""
import math

import pytest

Z_95 = 1.96


def sample_size(expected, margin, z=Z_95):
    """Test cases needed to measure a proportion (accuracy) within +/- margin (normal approximation)."""
    return math.ceil(z * z * expected * (1 - expected) / (margin * margin))


def success_run(reliability, confidence):
    """Test cases that must ALL pass to show `reliability` with `confidence` (zero failures allowed)."""
    return math.ceil(math.log(1 - confidence) / math.log(reliability))


def wilson_interval(successes, n, z=Z_95):
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - margin, centre + margin


@pytest.mark.parametrize("expected, margin, needed", [(0.9, 0.05, 139), (0.9, 0.02, 865), (0.98, 0.01, 753)])
def test_sample_size(expected, margin, needed):
    assert sample_size(expected, margin) == needed


def test_safety_critical_success_run():
    assert success_run(0.99, 0.95) == 299


@pytest.fixture(scope="module")
def correct(api):
    """Did the bank's model (v1, threshold 0.5) get each of the 40 test applicants right?"""
    rows = api.get(f"{api.base}/test-set", timeout=10).json()["data"]
    return [(row["probability"] >= 0.5) == row["repaid"] for row in rows]


def test_report_accuracy_with_its_margin(correct):
    k, n = sum(correct), len(correct)
    low, high = wilson_interval(k, n)
    print(f"\n  accuracy {k}/{n} = {k / n:.3f}, 95% interval {low:.3f} to {high:.3f}")
    assert low < k / n < high


@pytest.mark.xfail(strict=True, reason="40 test cases are too few to show 70% with 95% confidence")
def test_accuracy_is_at_least_70_percent_with_95_percent_confidence(correct):
    low, _ = wilson_interval(sum(correct), len(correct))
    assert low >= 0.70
