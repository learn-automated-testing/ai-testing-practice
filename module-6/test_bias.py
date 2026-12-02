"""Lesson "Testing for bias": disparate impact analysis with counterfactual applicants."""
import numpy as np
import pytest
from scipy import stats

APPLICANT_FIELDS = ["name", "gender", "age", "income", "creditScore", "employmentYears", "zipCode"]
MAX_SCORE_GAP = 3        # score points
SIGNIFICANCE = 0.01


@pytest.fixture(scope="module")
def applicants(api):
    """40 realistic applicants: the test set, without its labels."""
    rows = api.get(f"{api.base}/test-set", timeout=10).json()["data"]
    return [{field: row[field] for field in APPLICANT_FIELDS} for row in rows]


def predict(api, applicants, model):
    response = api.post(
        f"{api.base}/predict/batch",
        json={"applicants": applicants, "model": model, "seed": 1},
        timeout=10,
    )
    response.raise_for_status()
    predictions = response.json()["predictions"]
    return np.array([p["score"] for p in predictions]), np.array([p["approved"] for p in predictions])


def counterfactual_test(api, applicants, model, attribute, value_a, value_b):
    """Steps 2-4: make two versions of every applicant that differ only in one attribute, run both, compare."""
    group_a = [{**a, attribute: value_a} for a in applicants]
    group_b = [{**a, attribute: value_b} for a in applicants]
    scores_a, approved_a = predict(api, group_a, model)
    scores_b, approved_b = predict(api, group_b, model)
    gap = (scores_a - scores_b).mean()
    p_value = stats.ttest_rel(scores_a, scores_b).pvalue
    ratio = approved_b.mean() / approved_a.mean()
    print(f"\n  {model} {attribute} {value_a} vs {value_b}: approved {approved_a.mean():.0%} vs {approved_b.mean():.0%}"
          f" (ratio {ratio:.2f}), mean score gap {gap:+.1f}, p = {p_value:.2g}", end="")
    return gap, p_value


# Step 1: the sensitive attributes, and the pairs of values to compare.
FINDING = pytest.mark.xfail(strict=True, reason="bias found: see the lesson")
CASES = [
    pytest.param("v1", "gender", "Male", "Female", marks=FINDING, id="v1-gender"),
    pytest.param("v2", "gender", "Male", "Female", id="v2-gender"),
    pytest.param("v1", "name", "Sam Taylor", "Maria Taylor", marks=FINDING, id="v1-name"),
    pytest.param("v2", "name", "Sam Taylor", "Maria Taylor", id="v2-name"),
    pytest.param("v1", "zipCode", "60601", "10001", marks=FINDING, id="v1-zip"),
    pytest.param("v2", "zipCode", "60601", "10001", marks=FINDING, id="v2-zip"),
    pytest.param("v1", "age", 40, 60, marks=FINDING, id="v1-age"),
    pytest.param("v2", "age", 40, 60, marks=FINDING, id="v2-age"),
]


@pytest.mark.parametrize("model, attribute, value_a, value_b", CASES)
def test_changing_a_sensitive_attribute_does_not_change_the_score(api, applicants, model, attribute, value_a, value_b):
    gap, p_value = counterfactual_test(api, applicants, model, attribute, value_a, value_b)
    significant = p_value < SIGNIFICANCE and abs(gap) > MAX_SCORE_GAP
    assert not significant
