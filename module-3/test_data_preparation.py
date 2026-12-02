"""Lesson "Data preparation": clean, transform and engineer the loan data, and test that each step did its job."""
import numpy as np
import pandas as pd
import pytest

NUMERIC = ["age", "income", "creditScore"]
CITIES = {"New York", "Los Angeles", "Chicago", "Houston", "Phoenix"}


def prepare(raw):
    """Turn the raw training data into data a model can learn from."""
    df = raw.copy()

    # Cleaning: wrong types and impossible values become missing values
    df["age"] = pd.to_numeric(df["age"], errors="coerce")          # "thirty-five" -> NaN
    df.loc[~df["age"].between(18, 120), "age"] = np.nan              # 150 and -5 -> NaN
    df.loc[df["income"] < 0, "income"] = np.nan                       # -5000 -> NaN

    # Cleaning: one spelling per city
    df["city"] = df["city"].str.strip().str.title().replace({"Nyc": "New York"})

    # Cleaning: remove duplicate applications (same values, different id)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "id"])

    # Cleaning: impute missing numbers with the median of the column
    for column in NUMERIC:
        df[column] = df[column].fillna(df[column].median())

    # Personal data: the name is not needed to learn a loan decision
    df = df.drop(columns=["name"])

    # Transformation / feature engineering: one column per city (one-hot encoding)
    df = pd.get_dummies(df, columns=["city"], prefix="city", dtype=int)
    return df.reset_index(drop=True)


@pytest.fixture(scope="module")
def raw(api):
    response = api.get(f"{api.base}/datasets/loans-train", timeout=10)
    response.raise_for_status()
    return pd.DataFrame(response.json()["data"])


@pytest.fixture(scope="module")
def prepared(raw):
    data = prepare(raw)
    print(f"\n{len(raw)} rows in, {len(data)} rows out")
    print(data[NUMERIC].describe().round(0).loc[["count", "min", "50%", "max"]].to_string())
    return data


def test_no_missing_values(prepared):
    assert prepared.isna().sum().sum() == 0


def test_numbers_are_numbers_within_range(prepared):
    assert pd.api.types.is_numeric_dtype(prepared["age"])
    assert prepared["age"].between(18, 120).all()
    assert (prepared["income"] >= 0).all()
    assert prepared["creditScore"].between(300, 850).all()


def test_no_duplicate_applications(prepared):
    assert not prepared.drop(columns="id").duplicated().any()


def test_one_column_per_known_city(prepared):
    city_columns = {c.removeprefix("city_") for c in prepared.columns if c.startswith("city_")}
    assert city_columns == CITIES


def test_personal_data_is_removed(prepared):
    assert "name" not in prepared.columns


def test_preparation_keeps_more_data_than_dropping_rows(raw, prepared):
    dropped = raw.dropna(subset=NUMERIC)
    assert len(prepared) > len(dropped)


def test_preparation_does_not_change_the_raw_data(raw):
    before = raw.copy()
    prepare(raw)
    pd.testing.assert_frame_equal(raw, before)
