"""Lesson "Overfitting and underfitting": compare training, validation and test scores as the model gets more complex."""
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent.parent / "module-3"))
from test_data_preparation import prepare  # noqa: E402

FEATURES = ["age", "income", "creditScore"]
DEPTHS = [1, 2, 3, 4, 6, None]


@pytest.fixture(scope="module")
def scores(api):
    train = prepare(pd.DataFrame(api.get(f"{api.base}/datasets/loans-train", timeout=10).json()["data"]))
    test = pd.DataFrame(api.get(f"{api.base}/test-set", timeout=10).json()["data"])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    rows = []
    for depth in DEPTHS:
        model = DecisionTreeClassifier(max_depth=depth, random_state=0)
        cv = cross_validate(model, train[FEATURES], train["approved"] == "Yes", cv=folds, return_train_score=True)
        model.fit(train[FEATURES], train["approved"] == "Yes")
        rows.append({
            "max_depth": str(depth),
            "training": cv["train_score"].mean(),
            "validation": cv["test_score"].mean(),
            "test": (model.predict(test[FEATURES]) == test["repaid"]).mean(),
        })
    table = pd.DataFrame(rows).set_index("max_depth")
    print("\n" + table.round(3).to_string())
    return table


def test_depth_1_underfits(scores):
    row = scores.loc["1"]
    assert row["training"] < 0.85 and row["validation"] < 0.75   # poor on training AND validation


def test_no_depth_limit_overfits(scores):
    row = scores.loc["None"]
    assert row["training"] == 1.0                                 # perfect on what it has seen
    assert row["test"] < row["validation"] - 0.05                 # clearly worse on new data


def test_depth_2_generalises(scores):
    row = scores.loc["2"]
    assert row["training"] - row["validation"] < 0.10
