"""FastAPI application entrypoint with lifespan wiring, middleware, and error handling."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

import structlog
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from enterprise_ai_knowledge_assistant import __version__
from enterprise_ai_knowledge_assistant.api.dependencies import AppContainer, build_container
from enterprise_ai_knowledge_assistant.api.routes import router
from enterprise_ai_knowledge_assistant.config import Settings, get_settings
from enterprise_ai_knowledge_assistant.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    container: AppContainer | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level, active_settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if container is not None:
            app.state.container = container
        else:
            app.state.container = build_container(active_settings)
        logger.info(
            "api_started",
            app_name=active_settings.app_name,
            environment=active_settings.app_env,
            embedding_provider=app.state.container.vector_store.embedding_provider_name,
            llm_provider=app.state.container.llm_provider.provider_name,
        )
        yield
        logger.info("api_stopping")

    app = FastAPI(
        title="Enterprise AI Knowledge Assistant API",
        description=(
            "Enterprise-grade RAG assistant supporting PDF/DOCX/TXT/Markdown ingestion, "
            "SHA256 deduplication, ChromaDB persistent vectors, AWS Bedrock / Local providers, "
            "grounded citations, and prompt-injection defenses."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000
            if hasattr(app.state, "container"):
                app.state.container.metrics.record_error()
            logger.exception(
                "http_request_error",
                method=request.method,
                path=request.url.path,
                duration_ms=round(duration_ms, 2),
                error=str(exc),
            )
            return JSONResponse(
                status_code=500,
                content={
                    "detail": "Internal server error.",
                    "request_id": request_id,
                },
            )
        duration_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(duration_ms, 2),
        )
        return response

    app.include_router(router)
    return app


app = create_app() if __name__ != "__test__" else None


def run() -> None:
    """CLI entrypoint (`eka-api`) to launch Uvicorn."""
    settings = get_settings()
    uvicorn.run(
        "enterprise_ai_knowledge_assistant.api.main:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "development",
    )
