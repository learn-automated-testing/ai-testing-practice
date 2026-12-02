"""Lesson "Testing for data representativeness": does the training data represent what the model sees in production?"""
import sys
from pathlib import Path

import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent / "module-3"))
from test_data_preparation import prepare  # noqa: E402

NUMERIC = ["age", "income", "creditScore"]
NOT_REPRESENTATIVE = pytest.mark.xfail(strict=True, reason="production differs from training: see the lesson")


@pytest.fixture(scope="module")
def training(api):
    raw = pd.DataFrame(api.get(f"{api.base}/datasets/loans-train", timeout=10).json()["data"])
    return prepare(raw)


@pytest.fixture(scope="module")
def production(api):
    return pd.DataFrame(api.get(f"{api.base}/datasets/loans-production", timeout=10).json()["data"])


def test_describe_both(training, production):
    """Exploratory data analysis: put the two distributions side by side."""
    table = pd.DataFrame({
        f"{column} {name}": data[column].describe()[["min", "50%", "max"]]
        for column in NUMERIC for name, data in [("train", training), ("prod", production)]
    }).T.round(0)
    print("\n" + table.to_string())


@NOT_REPRESENTATIVE
@pytest.mark.parametrize("column", NUMERIC)
def test_same_distribution(training, production, column):
    """Kolmogorov-Smirnov: could both samples come from the same distribution?"""
    result = stats.ks_2samp(training[column], production[column])
    print(f"\n  {column}: KS statistic {result.statistic:.2f}, p = {result.pvalue:.1g}", end="")
    assert result.pvalue >= 0.05


@NOT_REPRESENTATIVE
@pytest.mark.parametrize("column", NUMERIC)
def test_production_values_within_the_training_range(training, production, column):
    low, high = training[column].min(), training[column].max()
    outside = (~production[column].between(low, high)).mean()
    print(f"\n  {column}: {outside:.0%} of production outside the training range {low:.0f}-{high:.0f}", end="")
    assert outside <= 0.05


@NOT_REPRESENTATIVE
def test_production_cities_were_seen_in_training(training, production):
    known = {column.removeprefix("city_") for column in training.columns if column.startswith("city_")}
    share_known = production["city"].isin(known).mean()
    print(f"\n  {share_known:.0%} of production applications come from a city in the training data", end="")
    assert share_known >= 0.95
