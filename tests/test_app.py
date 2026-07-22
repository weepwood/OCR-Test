from io import BytesIO

import pytest

import web_ui.app as app_module


@pytest.fixture()
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    result_dir = tmp_path / "results"
    upload_dir.mkdir()
    result_dir.mkdir()

    monkeypatch.setattr(app_module, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(app_module, "RESULT_DIR", result_dir)
    app_module.app.config.update(TESTING=True)

    with app_module.app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_rejects_unsupported_file_type(client):
    response = client.post(
        "/api/ocr",
        data={"file": (BytesIO(b"text"), "document.txt")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert response.get_json()["code"] == "INVALID_FILE_TYPE"


def test_rejects_invalid_parameter_before_loading_model(client):
    response = client.post(
        "/api/ocr",
        data={
            "file": (BytesIO(b"fake-image"), "document.png"),
            "max_length": "not-a-number",
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert response.get_json()["code"] == "INVALID_PARAMETER"


def test_returns_busy_when_another_job_is_running(client):
    app_module._inference_lock.acquire()
    try:
        response = client.post(
            "/api/ocr",
            data={"file": (BytesIO(b"fake-image"), "document.png")},
            content_type="multipart/form-data",
        )
    finally:
        app_module._inference_lock.release()

    assert response.status_code == 429
    assert response.get_json()["code"] == "INFERENCE_BUSY"


def test_rejects_invalid_job_id(client):
    response = client.get("/api/jobs/not-safe/download")

    assert response.status_code == 400
    assert response.get_json()["code"] == "INVALID_JOB_ID"


def test_allowed_file_is_case_insensitive():
    assert app_module.allowed_file("SCAN.JPEG") is True
    assert app_module.allowed_file("archive.exe") is False
