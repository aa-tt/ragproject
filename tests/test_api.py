from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_empty_question():
    response = client.post("/api/v1/query", json={"question": ""})
    assert response.status_code == 400


def test_ingest_unsupported_format(tmp_path):
    fake_file = tmp_path / "test.xyz"
    fake_file.write_text("unsupported")

    with open(fake_file, "rb") as f:
        response = client.post(
            "/api/v1/ingest/upload",
            files={"file": ("test.xyz", f, "application/octet-stream")},
        )
    assert response.status_code == 400
