import pytest


@pytest.fixture
def fresh_env(tmp_path, monkeypatch):
    """Isolated settings + database per test: point DATA_DIR at tmp and reset
    the cached Settings and engine singletons."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    from app.config import get_settings

    get_settings.cache_clear()
    import app.db.session as dbs

    dbs._engine = None
    yield
    get_settings.cache_clear()
    dbs._engine = None
