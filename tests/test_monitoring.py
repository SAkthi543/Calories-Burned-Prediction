from fastapi.testclient import TestClient

from api.app import app


client = TestClient(app)


def test_monitor():

    response = client.get("/monitor")

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data["total_predictions"], int)

    assert isinstance(data["average_prediction"], float)

    assert isinstance(data["max_prediction"], float)

    assert isinstance(data["min_prediction"], float)

    assert isinstance(data["current_model_version"], int)

    assert isinstance(data["latest_prediction"], dict)