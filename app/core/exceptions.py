from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class PaperLensError(Exception):
    """Base application exception rendered into a uniform JSON error envelope."""

    default_code = "PAPERLENS_ERROR"
    default_status_code = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.status_code = status_code or self.default_status_code
        self.details = details


class InvalidUploadError(PaperLensError):
    default_code = "INVALID_UPLOAD"
    default_status_code = 400


class FileTooLargeError(PaperLensError):
    default_code = "FILE_TOO_LARGE"
    default_status_code = 413


class DocumentParsingError(PaperLensError):
    default_code = "DOCUMENT_PARSING_ERROR"
    default_status_code = 422


class EmbeddingMismatchError(PaperLensError):
    default_code = "EMBEDDING_MISMATCH"
    default_status_code = 409


class LLMProviderError(PaperLensError):
    default_code = "LLM_PROVIDER_ERROR"
    default_status_code = 502


def _error_payload(
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
        }
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON exception handlers to the FastAPI instance."""

    @app.exception_handler(PaperLensError)
    async def handle_paperlens_error(_: Request, exc: PaperLensError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_error_payload(
                "VALIDATION_ERROR",
                "Request validation failed",
                {"errors": exc.errors()},
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=_error_payload(
                "INTERNAL_ERROR",
                "An unexpected internal error occurred",
                {"type": type(exc).__name__},
            ),
        )
