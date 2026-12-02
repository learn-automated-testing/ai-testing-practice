"""Lesson "A/B testing and back-to-back testing": compare model v2 with v1."""
import numpy as np
import pytest
from scipy import stats

APPLICANT_FIELDS = ["name", "gender", "age", "income", "creditScore", "employmentYears", "zipCode"]


@pytest.fixture(scope="module")
def results(api):
    rows = api.get(f"{api.base}/test-set", timeout=10).json()["data"]
    applicants = [{f: r[f] for f in APPLICANT_FIELDS} for r in rows]

    def run(model):
        response = api.post(f"{api.base}/predict/batch", timeout=10,
                            json={"applicants": applicants, "model": model, "seed": 1})
        response.raise_for_status()
        return np.array([p["approved"] for p in response.json()["predictions"]])

    return rows, run("v1"), run("v2"), np.array([r["repaid"] for r in rows])


def test_back_to_back_differences(results):
    """Back-to-back: same inputs, compare outputs. No expected results needed; every difference is investigated."""
    rows, v1, v2, _ = results
    different = [rows[i] for i in np.flatnonzero(v1 != v2)]
    for r in different:
        print(f"\n  id {r['id']:2}: v1 {'approve' if v1[r['id'] - 1] else 'reject '}  v2 {'approve' if v2[r['id'] - 1] else 'reject '}"
              f"   {r['gender']:6} zip {r['zipCode']} employed {r['employmentYears']:2} yrs", end="")
    assert [r["id"] for r in different] == [2, 3, 24, 29, 36]


def metrics(approved, repaid):
    tp, fp = (approved & repaid).sum(), (approved & ~repaid).sum()
    fn, tn = (~approved & repaid).sum(), (~approved & ~repaid).sum()
    return {"accuracy": (tp + tn) / len(repaid), "precision": tp / (tp + fp), "recall": tp / (tp + fn)}


def test_a_b_comparison_on_the_acceptance_criteria(results):
    """A/B: compare both variants on the agreed metrics. v2 must be at least as good as v1."""
    _, v1, v2, repaid = results
    m1, m2 = metrics(v1, repaid), metrics(v2, repaid)
    print("\n  " + "  ".join(f"{k} v1 {m1[k]:.3f} v2 {m2[k]:.3f}" for k in m1))
    with pytest.raises(AssertionError):           # v2 is worse on every metric: it may not replace v1 as is
        assert all(m2[k] >= m1[k] for k in m1)


def test_is_the_difference_significant(results):
    """McNemar's test on the cases where exactly one model is right."""
    _, v1, v2, repaid = results
    only_v1, only_v2 = ((v1 == repaid) & (v2 != repaid)).sum(), ((v2 == repaid) & (v1 != repaid)).sum()
    p_value = stats.binomtest(int(min(only_v1, only_v2)), int(only_v1 + only_v2), 0.5).pvalue
    print(f"\n  only v1 right: {only_v1}, only v2 right: {only_v2}, p = {p_value:.3f}")
    assert p_value > 0.05     # on 40 cases the difference is not significant
