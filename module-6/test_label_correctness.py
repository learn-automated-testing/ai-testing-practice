"""Lesson "Label correctness testing": find suspicious labels with a model, and measure agreement between annotators."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent.parent / "module-3"))
from test_data_preparation import prepare  # noqa: E402

FEATURES = ["age", "income", "creditScore"]


@pytest.fixture(scope="module")
def data(api):
    raw = pd.DataFrame(api.get(f"{api.base}/datasets/loans-train", timeout=10).json()["data"])
    return prepare(raw)


@pytest.fixture(scope="module")
def suspects(data):
    """Model confidence analysis: rows where a model trained WITHOUT that row barely believes the given label."""
    label = (data["approved"] == "Yes").astype(int)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    model = DecisionTreeClassifier(max_depth=2, random_state=0)
    probability_yes = cross_val_predict(model, data[FEATURES], label, cv=folds, method="predict_proba")[:, 1]
    confidence_in_label = np.where(label == 1, probability_yes, 1 - probability_yes)
    found = data.assign(confidence=confidence_in_label.round(2))
    found = found[found["confidence"] < 0.1]
    print("\n" + found[["id", *FEATURES, "approved", "confidence"]].to_string(index=False))
    return found


def test_the_known_wrong_label_is_among_the_suspects(suspects):
    assert 18 in set(suspects["id"])


def test_a_reviewer_confirms_only_some_suspects(suspects):
    # The review: an expert checks each suspect against the bank's approval rule.
    rule = (suspects["creditScore"] > 650) & (suspects["income"] > 50000)
    wrong = suspects[rule != (suspects["approved"] == "Yes")]
    print(f"\n  {len(suspects)} suspects, {len(wrong)} confirmed wrong: {list(wrong['id'])}")
    # Row 18 is a wrong label. Row 12 is not: its credit score was missing and imputed in lesson 15,
    # so the label only looks wrong. The review has to check the raw data, not just the prepared row.
    assert list(wrong["id"]) == [12, 18]


def test_agreement_between_two_annotators():
    # 20 loan files labelled independently by two loan officers (1 = approve).
    officer_a = [1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0]
    officer_b = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0]
    agreement = np.mean(np.array(officer_a) == np.array(officer_b))
    kappa = cohen_kappa_score(officer_a, officer_b)
    print(f"\n  percentage agreement {agreement:.0%}, Cohen's kappa {kappa:.2f}")
    assert kappa >= 0.6, "agreement too low: clarify the labelling guidelines"
