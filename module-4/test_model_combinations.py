"""Lesson "Hands-on: model and dataset combinations": train several models on several datasets and compare."""
import sys
import time
from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent.parent / "module-3"))
from test_data_preparation import prepare  # noqa: E402
from test_first_model import quick_clean  # noqa: E402

FEATURES = ["age", "income", "creditScore"]

MODELS = {
    "tree depth 2": lambda: DecisionTreeClassifier(max_depth=2, random_state=0),
    "tree depth 2 scaled": lambda: make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=2, random_state=0)),
    "tree no limit": lambda: DecisionTreeClassifier(random_state=0),
    "random forest": lambda: RandomForestClassifier(n_estimators=100, random_state=0),
    "logistic regr.": lambda: make_pipeline(StandardScaler(), LogisticRegression()),
    "k-NN unscaled": lambda: KNeighborsClassifier(n_neighbors=5),
    "k-NN scaled": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}


@pytest.fixture(scope="module")
def datasets(api):
    raw = pd.DataFrame(api.get(f"{api.base}/datasets/loans-train", timeout=10).json()["data"])
    return {"dropped rows": quick_clean(raw), "prepared": prepare(raw)}


@pytest.fixture(scope="module")
def test_set(api):
    return pd.DataFrame(api.get(f"{api.base}/test-set", timeout=10).json()["data"])


@pytest.fixture(scope="module")
def results(datasets, test_set):
    """Train every model on every dataset; evaluate each on the same independent test set."""
    rows = []
    for data_name, data in datasets.items():
        for model_name, make in MODELS.items():
            model = make()
            start = time.perf_counter()
            model.fit(data[FEATURES], data["approved"] == "Yes")
            seconds = time.perf_counter() - start
            predicted = model.predict(test_set[FEATURES])
            rows.append({
                "data": f"{data_name} ({len(data)})", "model": model_name,
                "accuracy": accuracy_score(test_set["repaid"], predicted),
                "F1": f1_score(test_set["repaid"], predicted),
                "train ms": round(seconds * 1000, 1),
            })
    table = pd.DataFrame(rows)
    print("\n" + table.round(3).to_string(index=False))
    return table


def score(results, data, model, metric="accuracy"):
    row = results[results["data"].str.startswith(data) & (results["model"] == model)]
    return row[metric].item()


def test_scaling_matters_for_k_nearest_neighbours(results):
    # k-NN measures distances: unscaled, income (tens of thousands) drowns out age and credit score.
    for data in ["dropped rows", "prepared"]:
        assert score(results, data, "k-NN scaled") >= score(results, data, "k-NN unscaled") + 0.1


def test_scaling_does_not_matter_for_a_decision_tree(results):
    # A tree compares one feature at a time with a threshold, so the scale is irrelevant.
    for data in ["dropped rows", "prepared"]:
        assert score(results, data, "tree depth 2 scaled") == score(results, data, "tree depth 2")


def test_the_most_complex_model_is_not_automatically_the_best(results):
    assert score(results, "prepared", "random forest") <= score(results, "prepared", "tree depth 2")
