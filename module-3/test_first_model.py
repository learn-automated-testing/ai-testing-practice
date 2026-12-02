"""Lesson "Hands-on: create an ML model": train a first model and test what it learned."""
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURES = ["age", "income", "creditScore"]
LABEL = "approved"


@pytest.fixture(scope="module")
def loans(api):
    """The training data of the loan model: 50 applications, with defects on purpose."""
    response = api.get(f"{api.base}/datasets/loans-train", timeout=10)
    response.raise_for_status()
    return pd.DataFrame(response.json()["data"])


def quick_clean(df):
    """Just enough cleaning to train on. The lesson "Data preparation" does this properly."""
    df = df.copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")       # "thirty-five" becomes NaN
    df = df.dropna(subset=FEATURES)                               # missing values
    df = df[df["age"].between(18, 120) & (df["income"] >= 0)]     # impossible values
    return df.drop_duplicates(subset=[c for c in df.columns if c != "id"])


@pytest.fixture(scope="module")
def trained(loans):
    data = quick_clean(loans)
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[LABEL], test_size=0.3, random_state=42, stratify=data[LABEL]
    )
    model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_train, y_train)
    print(f"\n{len(X_train)} rows to train on, {len(X_test)} to test with")
    print(export_text(model, feature_names=FEATURES))
    return model, X_test, y_test


def test_the_model_beats_always_saying_no(trained):
    model, X_test, y_test = trained
    accuracy = accuracy_score(y_test, model.predict(X_test))
    baseline = (y_test == "No").mean()   # a "model" that rejects everyone
    print(f"accuracy {accuracy:.3f}, baseline {baseline:.3f}")
    assert accuracy > baseline


def test_the_model_uses_credit_score_and_income_not_age(trained):
    model, _, _ = trained
    used = {FEATURES[i] for i in model.tree_.feature if i >= 0}
    assert used == {"creditScore", "income"}


@pytest.mark.parametrize(
    "applicant, expected",
    [
        ({"age": 40, "income": 80000, "creditScore": 720}, "Yes"),
        ({"age": 40, "income": 30000, "creditScore": 550}, "No"),
    ],
)
def test_clear_cases_get_the_obvious_decision(trained, applicant, expected):
    model, _, _ = trained
    assert model.predict(pd.DataFrame([applicant]))[0] == expected
