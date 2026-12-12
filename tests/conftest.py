from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.core.dependencies import reset_dependencies
from app.main import app


@pytest.fixture(autouse=True)
def _isolated_dependencies():
    reset_dependencies()
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()
    reset_dependencies()
    get_settings.cache_clear()
