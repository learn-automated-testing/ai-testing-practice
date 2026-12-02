"""Lesson "Drift testing": static drift (distributions) and dynamic drift (feedback) for the loan model."""
import numpy as np
import pytest
from scipy import stats

NEUTRAL = {"name": "Applicant", "gender": "Unknown", "employmentYears": 4, "zipCode": "60601"}


def predict(api, applicants, model="v1"):
    predictions = []
    for start in range(0, len(applicants), 100):
        response = api.post(f"{api.base}/predict/batch", timeout=10,
                            json={"applicants": applicants[start:start + 100], "model": model, "seed": 1})
        response.raise_for_status()
        predictions += response.json()["predictions"]
    return predictions


def as_applicants(rows):
    """Keep age, income and credit score; fill the rest with the same neutral values for every dataset."""
    return [{**NEUTRAL, "age": r["age"], "income": r["income"], "creditScore": r["creditScore"]} for r in rows]


@pytest.fixture(scope="module")
def reference_and_current(api):
    reference = as_applicants(api.get(f"{api.base}/test-set", timeout=10).json()["data"])
    current = as_applicants(api.get(f"{api.base}/datasets/loans-production", timeout=10).json()["data"])
    return reference, current


@pytest.mark.xfail(strict=True, reason="data drift: production inputs differ from the reference period")
@pytest.mark.parametrize("feature", ["age", "income", "creditScore"])
def test_static_drift_in_the_inputs(reference_and_current, feature):
    reference, current = reference_and_current
    result = stats.ks_2samp([a[feature] for a in reference], [a[feature] for a in current])
    print(f"\n  {feature}: KS {result.statistic:.2f}, p = {result.pvalue:.1g}", end="")
    assert result.pvalue >= 0.05


@pytest.mark.xfail(strict=True, reason="the model's output has drifted too")
def test_static_drift_in_the_output(api, reference_and_current):
    reference, current = reference_and_current
    ref, cur = predict(api, reference), predict(api, current)
    result = stats.ks_2samp([p["score"] for p in ref], [p["score"] for p in cur])
    print(f"\n  approval rate {np.mean([p['approved'] for p in ref]):.0%} -> {np.mean([p['approved'] for p in cur]):.0%};"
          f" score KS {result.statistic:.2f}, p = {result.pvalue:.2g}")
    assert result.pvalue >= 0.05


def simulated_weeks(weeks=8, per_week=60, regulation_from_week=5):
    """A stream of applicants with feedback (did they repay?). From week 5, a new affordability rule
    means applicants need an income above $70,000 instead of $45,000 to repay: concept drift."""
    rng = np.random.default_rng(7)
    for week in range(1, weeks + 1):
        applicants = [{**NEUTRAL, "age": int(rng.integers(25, 55)), "income": int(rng.integers(30000, 120000)),
                       "creditScore": int(rng.integers(540, 800)), "employmentYears": int(rng.integers(0, 15))}
                      for _ in range(per_week)]
        income_needed = 45000 if week < regulation_from_week else 70000
        repaid = [a["creditScore"] > 640 and a["income"] > income_needed for a in applicants]
        yield week, applicants, repaid


def test_dynamic_drift_alarm(api):
    """Compare predictions with feedback per week; raise the alarm when accuracy drops 10 points below the baseline."""
    accuracy = {}
    for week, applicants, repaid in simulated_weeks():
        approved = [p["approved"] for p in predict(api, applicants)]
        accuracy[week] = np.mean(np.array(approved) == np.array(repaid))
    baseline = np.mean([accuracy[w] for w in (1, 2, 3, 4)])
    alarms = [w for w, a in accuracy.items() if a < baseline - 0.10]
    print("\n  " + "  ".join(f"week {w}: {a:.2f}" for w, a in accuracy.items()))
    print(f"  baseline {baseline:.2f}, alarm below {baseline - 0.10:.2f}: alarm in weeks {alarms}")
    assert alarms and min(alarms) == 5
