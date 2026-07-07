import asyncio
from dataclasses import replace
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from schemalens.api import create_app
from schemalens.config import load_settings
from tests.schemalens_helpers import build_catalog, settings_for


def test_health_and_ui_load_without_configured_keys(monkeypatch, tmp_path: Path) -> None:
    settings = settings_for(monkeypatch, tmp_path, build_catalog(tmp_path))

    with TestClient(create_app(settings)) as client:
        health = client.get("/api/health")
        home = client.get("/")

    assert health.status_code == 200
    assert health.json()["status"] == "configuration_required"
    assert health.json()["object_count"] == 1
    assert home.status_code == 200
    assert "SchemaLens" in home.text
    assert 'id="stopButton"' in home.text


def test_chat_reports_missing_provider_key_clearly(monkeypatch, tmp_path: Path) -> None:
    settings = settings_for(monkeypatch, tmp_path, build_catalog(tmp_path))

    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/chat",
            json={"message": "Which table stores rainfall?", "history": []},
        )

    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_configured_mp4_logo_is_served() -> None:
    settings = load_settings()
    logo = Path("SchemaLens.mp4").resolve()
    expected_size = logo.stat().st_size

    with TestClient(create_app(replace(settings, logo_video_path=logo))) as client:
        response = client.get("/api/logo")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/mp4")
    assert len(response.content) == expected_size


def test_running_chat_can_be_cancelled(monkeypatch) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class VectorStore:
        def close(self) -> None:
            pass

    class SlowChatService:
        vector_store = VectorStore()

        def __init__(self, settings) -> None:
            pass

        async def answer(self, message, history, database_scope=None):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise

    monkeypatch.setattr("schemalens.api.SchemaLensChatService", SlowChatService)
    app = create_app(load_settings())

    async def exercise_cancellation():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                chat_task = asyncio.create_task(
                    client.post(
                        "/api/chat",
                        json={
                            "message": "Slow question",
                            "history": [],
                            "request_id": "cancel-request-123",
                        },
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=3)
                cancellation_response = await client.delete(
                    "/api/chat/cancel-request-123"
                )
                chat_response = await asyncio.wait_for(chat_task, timeout=3)
                return cancellation_response, chat_response

    response, chat_response = asyncio.run(exercise_cancellation())

    assert response.status_code == 200
    assert response.json()["status"] == "cancellation_requested"
    assert cancelled.is_set()
    assert chat_response.status_code == 499


def test_health_exposes_available_database_picker_options(
    monkeypatch, tmp_path: Path
) -> None:
    settings = settings_for(monkeypatch, tmp_path, build_catalog(tmp_path))

    with TestClient(create_app(settings)) as client:
        health = client.get("/api/health").json()

    assert health["available_databases"] == [
        {
            "label": "odisha",
            "source_database": "postgresql:test:odisha",
            "object_count": 1,
        }
    ]
