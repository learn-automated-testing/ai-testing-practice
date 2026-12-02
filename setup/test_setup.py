"""Lesson "Set up your practice project": if these tests pass, your project is ready."""
import sys


def test_python_is_recent_enough():
    assert sys.version_info >= (3, 10), f"Python 3.10 or newer is needed, this is {sys.version.split()[0]}"


def test_the_packages_are_installed():
    import pandas  # noqa: F401
    import requests  # noqa: F401
    import sklearn  # noqa: F401


def test_the_ml_practice_api_is_reachable(api):
    response = api.get(f"{api.base}/health", timeout=10)
    assert response.status_code == 200
    assert response.json()["models"] == ["v1", "v2"]
