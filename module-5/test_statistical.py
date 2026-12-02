"""Lesson "Why statistical testing is needed": test a model whose answer varies from run to run."""
import math

import pytest

BORDERLINE = {
    "name": "Sam Taylor", "gender": "Male", "age": 40, "income": 45000,
    "creditScore": 680, "employmentYears": 10, "zipCode": "60601",
}
CLEAR = {**BORDERLINE, "income": 90000, "creditScore": 760}
RUNS = 50


def run(api, applicant, model="v1", runs=RUNS):
    """Ask for the same applicant `runs` times in one batch. With a seed the batch is reproducible."""
    response = api.post(
        f"{api.base}/predict/batch",
        json={"applicants": [applicant] * runs, "model": model, "seed": 1},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["predictions"]


def wilson_interval(successes, n, z=1.96):
    """95% confidence interval for a proportion (Wilson score interval)."""
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - margin, centre + margin


def test_the_same_applicant_gets_different_answers(api):
    predictions = run(api, BORDERLINE)
    approved = sum(p["approved"] for p in predictions)
    scores = [p["score"] for p in predictions]
    print(f"\n  approved {approved} of {RUNS}; score {min(scores)} to {max(scores)}")
    assert 0 < approved < RUNS


def test_borderline_applicant_is_a_coin_toss(api):
    approved = sum(p["approved"] for p in run(api, BORDERLINE))
    low, high = wilson_interval(approved, RUNS)
    print(f"\n  approval rate {approved / RUNS:.2f}, 95% interval {low:.2f} to {high:.2f}")
    assert low < 0.5 < high


def test_clear_applicant_is_always_approved(api):
    assert all(p["approved"] for p in run(api, CLEAR))


@pytest.mark.parametrize("model, max_spread", [("v1", 10), ("v2", 4)])
def test_spread_of_the_score(api, model, max_spread):
    scores = [p["score"] for p in run(api, BORDERLINE, model)]
    print(f"\n  {model}: score {min(scores)} to {max(scores)}")
    assert max(scores) - min(scores) <= max_spread
