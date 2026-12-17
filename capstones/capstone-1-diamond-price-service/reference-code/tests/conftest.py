import pytest
from fastapi.testclient import TestClient

from pricer.app import app


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


@pytest.fixture
def diamond():
    return {"carat": 0.7, "cut": "Ideal", "color": "G", "clarity": "VS2",
            "depth": 61.8, "table": 56.0, "x": 5.7, "y": 5.73, "z": 3.53}
