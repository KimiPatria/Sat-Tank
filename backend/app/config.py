"""Application settings. All secrets come from the environment / .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- API keys (all free-tier) ---
    groq_api_key: str = ""
    gemini_api_key: str = ""
    eia_api_key: str = ""

    # --- LLM model ids (overridable as providers rename things) ---
    groq_model_strong: str = "llama-3.3-70b-versatile"
    groq_model_fast: str = "llama-3.1-8b-instant"
    gemini_model: str = "gemini-flash-lite-latest"

    # --- storage ---
    data_dir: Path = REPO_ROOT / "data"
    models_dir: Path = REPO_ROOT / "models"

    # --- agent budgets (keep autonomy safe on free tiers) ---
    agent_max_steps: int = 12
    agent_max_new_scenes_per_run: int = 6
    agent_max_news_calls: int = 4
    agent_tool_result_max_chars: int = 4000

    # --- imagery ---
    stac_api_url: str = "https://earth-search.aws.element84.com/v1"
    stac_collection: str = "sentinel-2-l2a"
    max_scene_cloud_cover: float = 20.0  # STAC search filter, %
    max_aoi_cloud_frac: float = 0.30  # SCL-derived, within the farm AOI

    @property
    def chips_dir(self) -> Path:
        return self.data_dir / "chips"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def detector_onnx_path(self) -> Path:
        return self.models_dir / "tank_detector.onnx"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.chips_dir.mkdir(parents=True, exist_ok=True)
    return s
