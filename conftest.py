"""Shared settings for all exercises.

The tests use the ML practice API of https://practiceautomatedtesting.com by default.
Set ML_API_BASE to test another copy, for example a local one:
    ML_API_BASE=http://localhost:3000/api/ml pytest
"""
import os

import pytest
import requests

ML_API_BASE = os.environ.get("ML_API_BASE", "https://practiceautomatedtesting.com/api/ml").rstrip("/")


@pytest.fixture(scope="session")
def api():
    """A requests session for the ML practice API, with the base URL in `api.base`."""
    session = requests.Session()
    session.base = ML_API_BASE
    yield session
    session.close()
