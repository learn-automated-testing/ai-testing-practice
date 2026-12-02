"""Lesson "Adversarial testing": find the smallest change that flips the model's decision."""
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier, export_text

BASE = {"name": "Sam Taylor", "gender": "Male", "age": 40, "income": 30000,
        "creditScore": 700, "employmentYears": 4, "zipCode": "60601"}
RUNS = 20


def predict(api, applicants, model="v1"):
    """Predictions for any number of applicants, 100 per batch call."""
    predictions = []
    for start in range(0, len(applicants), 100):
        response = api.post(f"{api.base}/predict/batch", timeout=10,
                            json={"applicants": applicants[start:start + 100], "model": model, "seed": 1})
        response.raise_for_status()
        predictions += response.json()["predictions"]
    return predictions


def average(api, applicant):
    """Mean score and approval rate over RUNS runs, so the model's noise does not hide the effect."""
    predictions = predict(api, [applicant] * RUNS)
    return np.mean([p["score"] for p in predictions]), np.mean([p["approved"] for p in predictions])


@pytest.fixture(scope="module")
def surrogate(api):
    """Black-box attack, step 1: query the model 300 times and train our own model on its answers."""
    rng = np.random.default_rng(0)
    queries = [{**BASE, "income": int(rng.integers(20000, 120000)), "creditScore": int(rng.integers(500, 800))}
               for _ in range(300)]
    answers = [p["approved"] for p in predict(api, queries)]
    features = pd.DataFrame(queries)[["income", "creditScore"]]
    model = DecisionTreeClassifier(max_depth=3, random_state=0).fit(features, answers)
    print("\n" + export_text(model, feature_names=["income", "creditScore"]))
    return model


def thresholds(model, feature_index):
    tree = model.tree_
    return sorted({round(t, 1) for f, t in zip(tree.feature, tree.threshold) if f == feature_index})


def test_the_surrogate_finds_the_credit_score_boundaries(surrogate):
    credit_thresholds = thresholds(surrogate, 1)
    assert any(abs(t - 600) <= 5 for t in credit_thresholds)
    assert any(abs(t - 700) <= 5 for t in credit_thresholds)


def test_one_credit_point_flips_the_decision(api, surrogate):
    """Black-box attack, step 2: craft an input just across a boundary the surrogate found, and try it on the real model."""
    boundary = next(t for t in thresholds(surrogate, 1) if abs(t - 700) <= 5)
    below, above = {**BASE, "creditScore": int(np.floor(boundary))}, {**BASE, "creditScore": int(np.ceil(boundary))}
    (score_below, approved_below), (score_above, approved_above) = average(api, below), average(api, above)
    print(f"\n  credit {below['creditScore']}: score {score_below:.1f}, approved {approved_below:.0%}"
          f"\n  credit {above['creditScore']}: score {score_above:.1f}, approved {approved_above:.0%}")
    assert approved_below == 0 and approved_above == 1


@pytest.mark.xfail(strict=True, reason="defect: a cliff edge at an income of $50,000")
def test_one_dollar_does_not_change_the_score_much(api):
    score_low, _ = average(api, {**BASE, "income": 50000, "creditScore": 650})
    score_high, _ = average(api, {**BASE, "income": 50001, "creditScore": 650})
    print(f"\n  income 50000: {score_low:.1f}   income 50001: {score_high:.1f}")
    assert abs(score_high - score_low) <= 3
