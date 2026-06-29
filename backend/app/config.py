from pathlib import Path
import sys

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RECLAB_")

    project_root: Path = Path(__file__).resolve().parents[2]
    content_dir: Path = project_root / "content"
    artifacts_dir: Path = project_root / "artifacts"
    data_dir: Path = project_root / "data"
    sqlite_path: Path = data_dir / "processed" / "demo.db"
    cors_origins: list[str] = Field(default=["http://localhost:5173", "http://127.0.0.1:5173"])


settings = Settings()

if str(settings.project_root) not in sys.path:
    sys.path.insert(0, str(settings.project_root))
