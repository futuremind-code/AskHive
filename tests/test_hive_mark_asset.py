from fastapi.testclient import TestClient

from app.main import app


def test_hive_mark_asset_is_served():
    client = TestClient(app)

    response = client.get(
        "/assets/hive-mark.svg"
    )

    assert response.status_code == 200
    assert response.headers[
        "content-type"
    ].startswith("image/svg+xml")
    assert "#E31337" in response.text


def test_futuremind_profile_asset_is_served():
    client = TestClient(app)

    response = client.get(
        "/assets/futuremind-profile.jpg"
    )

    assert response.status_code == 200
    assert response.headers[
        "content-type"
    ].startswith("image/jpeg")
    assert len(response.content) > 0
