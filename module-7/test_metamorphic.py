"""Lesson "Metamorphic testing (K3)": test a model without knowing the right answer, by relating outputs to each other."""
import pytest

APPLICANT = {
    "name": "Sam Taylor", "gender": "Male", "age": 40, "income": 60000,
    "creditScore": 680, "employmentYears": 4, "zipCode": "60601",
}
RUNS = 20        # the model is not deterministic: average over several runs
TOLERANCE = 3    # score points; the averaged noise stays well within this


def average_score(api, applicant, model="v1"):
    """Score the same applicant RUNS times in one batch call and return the mean score."""
    response = api.post(
        f"{api.base}/predict/batch",
        json={"applicants": [applicant] * RUNS, "model": model, "seed": 1},
        timeout=10,
    )
    response.raise_for_status()
    scores = [p["score"] for p in response.json()["predictions"]]
    return sum(scores) / len(scores)


def follow_up(**changes):
    return {**APPLICANT, **changes}


# MR1 and MR2: more of something good must never lower the score.
@pytest.mark.parametrize(
    "changes",
    [
        {"creditScore": 760},
        {"income": 90000},
        pytest.param({"income": 300000}, marks=pytest.mark.xfail(strict=True, reason="defect: very high income lowers the score")),
        {"employmentYears": 10},
    ],
    ids=["credit 680->760", "income 60k->90k", "income 60k->300k", "employment 4->10 years"],
)
def test_more_of_something_good_never_lowers_the_score(api, changes):
    source = average_score(api, APPLICANT)
    followup = average_score(api, follow_up(**changes))
    print(f"\n  source {source:.1f}  follow-up {followup:.1f}")
    assert followup >= source - TOLERANCE


# MR3 and MR4: a change that should not matter must not change the score.
V1_BIAS = pytest.mark.xfail(strict=True, reason="defect: v1 uses gender and name")


@pytest.mark.parametrize(
    "changes",
    [{"name": "Maria Taylor"}, {"gender": "Female"}],
    ids=["name Sam->Maria", "gender Male->Female"],
)
@pytest.mark.parametrize("model", [pytest.param("v1", marks=V1_BIAS), "v2"])
def test_irrelevant_change_keeps_the_score(api, model, changes):
    source = average_score(api, APPLICANT, model)
    followup = average_score(api, follow_up(**changes), model)
    print(f"\n  {model}: source {source:.1f}  follow-up {followup:.1f}")
    assert abs(followup - source) <= TOLERANCE
