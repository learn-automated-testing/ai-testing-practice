"""Lesson "Hands-on: evaluate a model with metrics": evaluate your own model on an independent test set."""
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent.parent / "module-3"))
from test_data_preparation import prepare  # noqa: E402

FEATURES = ["age", "income", "creditScore"]


@pytest.fixture(scope="module")
def my_model(api):
    """Your model from module 3: prepared training data, a decision tree of depth 2."""
    raw = pd.DataFrame(api.get(f"{api.base}/datasets/loans-train", timeout=10).json()["data"])
    train = prepare(raw)
    return DecisionTreeClassifier(max_depth=2, random_state=0).fit(train[FEATURES], train["approved"] == "Yes")


@pytest.fixture(scope="module")
def test_set(api):
    """40 applicants the model has never seen, with the real outcome: did they repay?"""
    return pd.DataFrame(api.get(f"{api.base}/test-set", timeout=10).json()["data"])


def metrics(actual, predicted):
    tp, fn, fp, tn = confusion_matrix(actual, predicted, labels=[True, False]).ravel()
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted),
        "recall": recall_score(actual, predicted),
        "F1": f1_score(actual, predicted),
    }


def show(name, m):
    print(f"\n  {name:12} TP {m['TP']:2} FP {m['FP']:2} FN {m['FN']:2} TN {m['TN']:2}  "
          f"accuracy {m['accuracy']:.3f}  precision {m['precision']:.3f}  recall {m['recall']:.3f}  F1 {m['F1']:.3f}", end="")


def test_library_metrics_match_the_formulas(my_model, test_set):
    m = metrics(test_set["repaid"], my_model.predict(test_set[FEATURES]))
    tp, fp, fn, tn = m["TP"], m["FP"], m["FN"], m["TN"]
    assert m["accuracy"] == pytest.approx((tp + tn) / (tp + fp + fn + tn))
    assert m["precision"] == pytest.approx(tp / (tp + fp))
    assert m["recall"] == pytest.approx(tp / (tp + fn))
    assert m["F1"] == pytest.approx(2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"]))


def test_my_model_meets_the_acceptance_criteria(my_model, test_set):
    # The bank's criteria: precision at least 0.80 (few loans to people who will not repay),
    # recall at least 0.65 (not too many good customers turned away).
    m = metrics(test_set["repaid"], my_model.predict(test_set[FEATURES]))
    show("my model", m)
    assert m["precision"] >= 0.80
    assert m["recall"] >= 0.65


def test_compare_with_the_banks_model(my_model, test_set):
    mine = metrics(test_set["repaid"], my_model.predict(test_set[FEATURES]))
    bank = metrics(test_set["repaid"], test_set["probability"] >= 0.5)
    show("my model", mine)
    show("bank v1", bank)
    # One applicant more or less is 2.5 percentage points on 40 rows: too few to call a winner.
    assert abs(mine["accuracy"] - bank["accuracy"]) <= 0.05
