from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from schemalens.chat import SchemaLensChatService
from schemalens.config import SchemaLensSettings, load_settings
from schemalens.errors import KnowledgeBaseError, ProviderError, SchemaLensError, SettingsError
from schemalens.models import ChatRequest, ChatResponse


LOGGER = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


def create_app(settings: Optional[SchemaLensSettings] = None) -> FastAPI:
    active_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.chat_service = SchemaLensChatService(active_settings)
            app.state.startup_error = None
        except SchemaLensError as exc:
            LOGGER.error("SchemaLens startup is not ready: %s", exc)
            app.state.chat_service = None
            app.state.startup_error = str(exc)
        app.state.chat_slots = asyncio.Semaphore(4)
        app.state.chat_tasks = {}
        yield
        chat_tasks = list(getattr(app.state, "chat_tasks", {}).values())
        for task in chat_tasks:
            task.cancel()
        if chat_tasks:
            await asyncio.gather(*chat_tasks, return_exceptions=True)
        service = getattr(app.state, "chat_service", None)
        if service:
            service.vector_store.close()

    app = FastAPI(
        title=active_settings.app_name,
        description="Evidence-grounded chat over extracted database definitions",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
    )

    def service_from(request: Request) -> SchemaLensChatService:
        service = getattr(request.app.state, "chat_service", None)
        if service is None:
            detail = getattr(
                request.app.state,
                "startup_error",
                "SchemaLens knowledge catalog could not be loaded",
            )
            raise HTTPException(status_code=503, detail=detail)
        return service

    @app.get("/api/health")
    async def health(request: Request) -> dict:
        service = getattr(request.app.state, "chat_service", None)
        if service is None:
            return {
                "application": active_settings.app_name,
                "status": "unavailable",
                "detail": getattr(request.app.state, "startup_error", None),
            }
        return service.status()

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        service = service_from(request)
        request_id = payload.request_id or uuid4().hex
        tasks = request.app.state.chat_tasks
        existing = tasks.get(request_id)
        if existing is not None and not existing.done():
            raise HTTPException(
                status_code=409,
                detail="A chat request with this request_id is already running",
            )

        async def generate_answer() -> ChatResponse:
            async with request.app.state.chat_slots:
                return await service.answer(
                    payload.message,
                    payload.history,
                    payload.database_scope,
                )

        task = asyncio.create_task(generate_answer(), name=f"schemalens-chat-{request_id}")
        tasks[request_id] = task
        try:
            return await task
        except asyncio.CancelledError as exc:
            raise HTTPException(status_code=499, detail="Chat request was cancelled") from exc
        except SettingsError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KnowledgeBaseError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            if tasks.get(request_id) is task:
                tasks.pop(request_id, None)

    @app.delete("/api/chat/{request_id}")
    async def cancel_chat(request_id: str, request: Request) -> dict:
        task = request.app.state.chat_tasks.get(request_id)
        if task is None or task.done():
            return {"request_id": request_id, "status": "not_running"}
        task.cancel()
        return {"request_id": request_id, "status": "cancellation_requested"}

    @app.get("/api/objects/{object_id:path}")
    async def object_detail(object_id: str, request: Request) -> dict:
        service = service_from(request)
        entry = service.catalog.objects.get(object_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Database object not found")
        return {
            key: value
            for key, value in entry.items()
            if key not in {"search_text", "catalog_path"}
        }

    @app.get("/api/logo", include_in_schema=False)
    async def logo() -> FileResponse:
        path = active_settings.logo_video_path
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Logo video is not configured")
        return FileResponse(
            path,
            media_type="video/mp4",
            filename=path.name,
            content_disposition_type="inline",
        )

    @app.get("/", include_in_schema=False)
    async def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
