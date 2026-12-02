"""Lesson "Training, validation and test data": tune with cross-validation, test once on a holdout set."""
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from test_data_preparation import prepare

LABEL = "approved"
DEPTHS = [1, 2, 3, None]


@pytest.fixture(scope="module")
def data(api):
    response = api.get(f"{api.base}/datasets/loans-train", timeout=10)
    response.raise_for_status()
    return prepare(pd.DataFrame(response.json()["data"]))


@pytest.fixture(scope="module")
def split(data):
    """Put the test data aside first. It is not touched until the very end."""
    rest, test = train_test_split(data, test_size=0.25, random_state=42, stratify=data[LABEL])
    return rest, test


def features(df):
    return df.drop(columns=["id", LABEL])


@pytest.fixture(scope="module")
def tuning(split):
    """Choose max_depth with 5-fold cross-validation on the non-test data only."""
    rest, _ = split
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = {}
    for depth in DEPTHS:
        model = DecisionTreeClassifier(max_depth=depth, random_state=0)
        scores[depth] = cross_val_score(model, features(rest), rest[LABEL], cv=folds).mean()
        print(f"\n  max_depth={depth}: validation accuracy {scores[depth]:.3f}", end="")
    best = max(scores, key=scores.get)
    return best, scores[best]


def test_test_data_is_independent(split):
    rest, test = split
    assert set(rest["id"]).isdisjoint(test["id"])
    together = pd.concat([features(rest), features(test)])
    assert not together.duplicated().any(), "the same application is in both sets"


def test_final_model_on_the_holdout_set(split, tuning):
    rest, test = split
    best_depth, validation_accuracy = tuning
    model = DecisionTreeClassifier(max_depth=best_depth, random_state=0).fit(features(rest), rest[LABEL])
    test_accuracy = accuracy_score(test[LABEL], model.predict(features(test)))
    print(f"\n  chosen max_depth={best_depth}: validation {validation_accuracy:.3f}, test {test_accuracy:.3f}"
          f" ({len(rest)} rows for training and validation, {len(test)} for the test)")
    assert test_accuracy >= 0.75
