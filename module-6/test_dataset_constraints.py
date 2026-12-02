"""Lesson "Dataset constraint testing (K3)": write constraints for a dataset and check them automatically."""
import pandas as pd
import pytest

KNOWN_CITIES = {"New York", "Los Angeles", "Chicago", "Houston", "Phoenix"}


def load(api, name):
    response = api.get(f"{api.base}/datasets/{name}", timeout=10)
    response.raise_for_status()
    return pd.DataFrame(response.json()["data"])


# Every constraint is a function that returns, per row, True when the row VIOLATES it.
def age_as_number(df):
    return pd.to_numeric(df["age"], errors="coerce")


CONSTRAINTS = {
    # single-value: missing and type
    "required fields are filled": lambda df: df[["age", "income", "creditScore"]].isna().any(axis=1),
    "age is a number": lambda df: df["age"].notna() & age_as_number(df).isna(),
    # single-value: range (numbers within bounds, categories from a set)
    "age is 18 to 120": lambda df: age_as_number(df).notna() & ~age_as_number(df).between(18, 120),
    "income is not negative": lambda df: df["income"] < 0,
    "credit score is 300 to 850": lambda df: df["creditScore"].notna() & ~df["creditScore"].between(300, 850),
    "city is a known city": lambda df: ~df["city"].isin(KNOWN_CITIES),
    # multi-value: duplicates (id must also be unique: a duplicate key)
    "id is unique": lambda df: df["id"].duplicated(keep=False),
    "no duplicate records": lambda df: df.drop(columns="id").duplicated(keep="first"),
}

# Only for labelled data. Comparison: the label must correlate with the bank's rule.
LABEL_CONSTRAINTS = {
    "approved is Yes or No": lambda df: ~df["approved"].isin(["Yes", "No"]),
    "label follows the approval rule": lambda df: (
        df["income"].notna() & df["creditScore"].notna()
        & ((df["approved"] == "Yes") != ((df["creditScore"] > 650) & (df["income"] > 50000)))
    ),
}


def find_violations(df, constraints):
    """{constraint name: [ids of the rows that violate it]}, only for constraints with violations."""
    found = {}
    for name, check in constraints.items():
        ids = df.loc[check(df), "id"].tolist()
        if ids:
            found[name] = ids
    return found


def test_training_data_violations(api):
    found = find_violations(load(api, "loans-train"), {**CONSTRAINTS, **LABEL_CONSTRAINTS})
    for name, ids in found.items():
        print(f"{name:35} rows {ids}")
    # The known defects of the practice data. In a real pipeline this would be: assert found == {}
    assert found == {
        "required fields are filled": [5, 12, 28],
        "age is a number": [25],
        "age is 18 to 120": [15, 41],
        "income is not negative": [22],
        "city is a known city": [31, 36],
        "no duplicate records": [8, 9],
        "label follows the approval rule": [18, 22],
    }


def test_production_data_contains_cities_the_model_never_saw(api):
    production = load(api, "loans-production")
    found = find_violations(production, CONSTRAINTS)
    assert set(found) == {"city is a known city"}
    new_cities = sorted(set(production.loc[production["id"].isin(found["city is a known city"]), "city"]))
    print(f"{len(found['city is a known city'])} of {len(production)} applications from {new_cities}")
    assert new_cities == ["Boston", "Denver", "Miami", "Seattle"]


@pytest.mark.parametrize("name", sorted({**CONSTRAINTS, **LABEL_CONSTRAINTS}))
def test_a_clean_row_violates_nothing(name):
    clean = pd.DataFrame([{"id": 1, "name": "Ann Smith", "age": 40, "income": 60000.0,
                           "creditScore": 700.0, "city": "Chicago", "approved": "Yes"}])
    assert not {**CONSTRAINTS, **LABEL_CONSTRAINTS}[name](clean).any()
