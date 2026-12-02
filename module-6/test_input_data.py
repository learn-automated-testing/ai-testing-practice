"""Lesson "Hands-on: input data testing": find missing data, duplicates and outliers in a tabular dataset."""
import pandas as pd
import pytest

NUMERIC = ["age", "income", "creditScore"]


@pytest.fixture(scope="module")
def data(api):
    raw = pd.DataFrame(api.get(f"{api.base}/datasets/loans-train", timeout=10).json()["data"])
    df = raw.copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")   # text in a number column becomes missing
    return raw, df


def missing(df):
    """{column: [ids]} for every column with missing values."""
    return {c: df.loc[df[c].isna(), "id"].tolist() for c in df.columns if df[c].isna().any()}


def duplicates(df):
    """Ids of records that repeat an earlier record in every field except the id."""
    return df.loc[df.drop(columns="id").duplicated(keep="first"), "id"].tolist()


def outliers_iqr(df, column, k=1.5):
    """Tukey's rule: below Q1 - k*IQR or above Q3 + k*IQR."""
    q1, q3 = df[column].quantile([0.25, 0.75])
    low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return df.loc[(df[column] < low) | (df[column] > high), "id"].tolist(), (low, high)


def test_report(data):
    raw, df = data
    print(f"\n  rows: {len(df)}")
    print(f"  missing: {missing(df)}  (age includes text that is not a number: {raw.loc[raw['age'].notna() & df['age'].isna(), 'id'].tolist()})")
    print(f"  duplicates: {duplicates(df)}")
    for column in NUMERIC:
        ids, (low, high) = outliers_iqr(df, column)
        print(f"  outliers {column} (outside {low:.0f} to {high:.0f}): {ids}")


def test_missing_values(data):
    _, df = data
    assert missing(df) == {"age": [25, 28], "income": [5], "creditScore": [12]}


def test_duplicates(data):
    _, df = data
    assert duplicates(df) == [8, 9]


def test_statistical_outliers_in_age(data):
    _, df = data
    assert outliers_iqr(df, "age")[0] == [15, 41]


def test_statistics_miss_an_impossible_income(data):
    # -5000 lies inside the IQR fences, because incomes vary a lot. Only a domain rule finds it.
    _, df = data
    assert 22 not in outliers_iqr(df, "income")[0]
    assert df.loc[df["income"] < 0, "id"].tolist() == [22]
