"""API tests: health, image/frame prediction, sessions + CSV/JSON export."""
import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import config as app_config
app_config.AUTO_DOWNLOAD_MODELS = False  # tests must not hit the network

from fastapi.testclient import TestClient
from app.main import app


def _jpeg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def blank_jpeg() -> bytes:
    return _jpeg_bytes(np.full((240, 320, 3), 128, dtype=np.uint8))


def test_health_and_emotions(client):
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert set(body["emotions"]) == {"happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"}

    e = client.get("/api/emotions").json()
    assert len(e["emotions"]) == 7
    assert "face_blur" in e["privacy_modes"]


def test_predict_image_blank_no_face(client, blank_jpeg):
    r = client.post("/api/predict/image", files={"file": ("blank.jpg", io.BytesIO(blank_jpeg), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["face_count"] == 0 and body["faces"] == []
    assert body["annotated_image_jpeg_b64"]
    assert body["image_size"] == {"width": 320, "height": 240}


def test_predict_image_invalid_rejected(client):
    r = client.post("/api/predict/image", files={"file": ("x.jpg", io.BytesIO(b"not an image"), "image/jpeg")})
    assert r.status_code == 422


def test_frame_predict_and_session_export(client, blank_jpeg):
    s = client.post("/api/sessions", json={"label": "test"}).json()
    sid = s["session_id"]
    r = client.post("/api/predict/frame", json={
        "image_base64": base64.b64encode(blank_jpeg).decode(),
        "session_id": sid, "privacy_mode": "face_blur", "show_landmarks": True,
    })
    assert r.status_code == 200
    assert r.json()["privacy_mode"] == "face_blur"

    summary = client.get(f"/api/sessions/{sid}").json()
    assert summary["session_id"] == sid

    csv_r = client.get(f"/api/sessions/{sid}/export", params={"format": "csv"})
    assert csv_r.status_code == 200 and "text/csv" in csv_r.headers["content-type"]
    assert "dominant_emotion" in csv_r.text  # header row

    json_r = client.get(f"/api/sessions/{sid}/export", params={"format": "json"})
    assert json_r.status_code == 200
    assert json_r.json()["session"]["session_id"] == sid


def test_unknown_session_404(client):
    assert client.get("/api/sessions/doesnotexist").status_code == 404
    assert client.get("/api/sessions/doesnotexist/export").status_code == 404


def test_root_serves_frontend(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Facial Emotion" in r.text
