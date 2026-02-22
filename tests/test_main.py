"""Tests for the FastAPI endpoints."""

import pytest
from unittest.mock import MagicMock, patch, AsyncMock

import pretty_midi
from fastapi.testclient import TestClient


@pytest.fixture
def app_client(mock_generator, mock_router):
    """Create a test client with mocked dependencies."""
    from app.main import app
    from app.storage import GenerationStore

    # Inject mocks into app state
    app.state.generator = mock_generator
    app.state.router = mock_router
    app.state.store = GenerationStore(max_size=10)
    app.state.settings = MagicMock()
    app.state.settings.max_duration = 30.0

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


class TestHealthEndpoint:
    def test_health_returns_ok(self, app_client):
        resp = app_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_health_includes_gpu(self, app_client):
        resp = app_client.get("/health")
        data = resp.json()
        assert "gpu" in data


class TestGenerateEndpoint:
    def test_generate_success(self, app_client):
        resp = app_client.post(
            "/generate",
            json={"prompt": "epic dubstep", "bpm": 140, "duration": 8.0},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "generation_id" in data
        assert "tracks" in data

    def test_generate_missing_prompt(self, app_client):
        resp = app_client.post("/generate", json={"bpm": 140})
        assert resp.status_code == 422  # Validation error

    def test_generate_with_genre(self, app_client):
        resp = app_client.post(
            "/generate",
            json={"prompt": "dark vibes", "genre": "techno", "bpm": 135},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_generate_duration_too_long(self, app_client):
        resp = app_client.post(
            "/generate",
            json={"prompt": "test", "duration": 999.0},
        )
        assert resp.status_code == 400


class TestExportEndpoint:
    def test_export_not_found(self, app_client):
        resp = app_client.get("/export/nonexistent-id")
        assert resp.status_code == 404

    def test_export_success(self, app_client):
        # First generate to create a stored generation
        gen_resp = app_client.post(
            "/generate",
            json={"prompt": "test export", "bpm": 140},
        )
        gen_id = gen_resp.json()["generation_id"]

        # Then export
        resp = app_client.get(f"/export/{gen_id}")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "audio/midi"
        assert "attachment" in resp.headers.get("content-disposition", "")

        # Verify it's a valid MIDI file (starts with MThd)
        assert resp.content[:4] == b"MThd"


class TestGenerationsEndpoint:
    def test_list_empty(self, app_client):
        resp = app_client.get("/generations")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["generations"] == []

    def test_list_after_generate(self, app_client):
        app_client.post(
            "/generate",
            json={"prompt": "test list", "bpm": 140},
        )
        resp = app_client.get("/generations")
        data = resp.json()
        assert len(data["generations"]) == 1
        assert data["generations"][0]["prompt"] == "test list"


class TestPresetsEndpoint:
    def test_list_presets(self, app_client):
        resp = app_client.get("/presets")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "dubstep" in data["presets"]
        assert "house" in data["presets"]


class TestPreviewEndpoints:
    def test_preview_not_found(self, app_client):
        resp = app_client.post("/preview/nonexistent-id")
        assert resp.status_code == 404

    def test_preview_stop(self, app_client):
        resp = app_client.post("/preview/stop")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


class TestRegenerateTrackEndpoint:
    def test_regenerate_not_found(self, app_client):
        resp = app_client.post(
            "/regenerate-track",
            json={
                "generation_id": "nonexistent",
                "track_name": "bass",
                "prompt": "deeper bass",
            },
        )
        assert resp.status_code == 404

    def test_regenerate_invalid_track(self, app_client):
        resp = app_client.post(
            "/regenerate-track",
            json={
                "generation_id": "some-id",
                "track_name": "invalid_track",
            },
        )
        assert resp.status_code == 422  # Validation error
