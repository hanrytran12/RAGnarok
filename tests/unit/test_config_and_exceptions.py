import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    EmbeddingMismatchError,
    FileTooLargeError,
    InvalidUploadError,
    LLMProviderError,
    PaperLensError,
    register_exception_handlers,
)


def test_settings_defaults_and_env_override(monkeypatch, tmp_path):
    assert Settings(_env_file=None).app_name == "PaperLens API"
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "10")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    monkeypatch.setenv("RETRIEVAL_MODE", "dense")
    monkeypatch.setenv("RERANKER_ENABLED", "false")
    get_settings.cache_clear()

    settings = get_settings()
    assert settings.chroma_persist_dir == str(tmp_path / "chroma")
    assert settings.max_upload_size_mb == 10
    assert settings.embedding_model_name == "all-MiniLM-L6-v2"
    assert settings.retrieval_mode == "dense"
    assert settings.reranker_enabled is False
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 200
    get_settings.cache_clear()


def test_settings_api_key_falls_back_to_gemini_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    settings = Settings(_env_file=None)
    assert settings.resolve_api_key() == "test-gemini-key"

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    settings2 = Settings(_env_file=None)
    assert settings2.resolve_api_key() == "test-openai-key"


def test_exception_handler_returns_standard_envelope():
    base_exc = PaperLensError("base failure")
    assert base_exc.code == "PAPERLENS_ERROR"
    assert base_exc.status_code == 500

    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/base-error")
    async def raise_base():
        raise PaperLensError("base failure")

    @app.get("/invalid")
    async def raise_invalid():
        raise InvalidUploadError("Only PDF files are supported", details={"ext": ".txt"})

    @app.get("/too-large")
    async def raise_large():
        raise FileTooLargeError("File exceeds 25 MB limit")

    @app.get("/mismatch")
    async def raise_mismatch():
        raise EmbeddingMismatchError("Expected 1024 dims, got 384")

    @app.get("/llm-error")
    async def raise_llm():
        raise LLMProviderError("Upstream HTTP 429")

    client = TestClient(app)

    resp = client.get("/invalid")
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["code"] == "INVALID_UPLOAD"
    assert body["error"]["message"] == "Only PDF files are supported"
    assert body["error"]["details"] == {"ext": ".txt"}

    assert client.get("/too-large").status_code == 413
    assert client.get("/mismatch").status_code == 409
    assert client.get("/llm-error").status_code == 502
    assert json.loads(client.get("/llm-error").text)["error"]["code"] == "LLM_PROVIDER_ERROR"
    base_resp = client.get("/base-error")
    assert base_resp.status_code == 500
    assert base_resp.json()["error"]["code"] == "PAPERLENS_ERROR"
