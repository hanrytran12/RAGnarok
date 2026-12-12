from __future__ import annotations

from fastapi import FastAPI

from app.api.endpoints import chat, health, upload
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(title=settings.app_name, version=settings.app_version)
    register_exception_handlers(application)
    application.include_router(health.router, tags=["Health"])
    application.include_router(upload.router, tags=["Upload"])
    application.include_router(chat.router, tags=["Chat"])

    @application.get("/")
    def root() -> dict[str, str]:
        return {"message": "Welcome to PaperLens API"}

    return application


app = create_app()
