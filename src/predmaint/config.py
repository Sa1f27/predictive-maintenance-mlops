"""Paths and settings. Override any of them with environment variables prefixed PREDMAINT_."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PREDMAINT_", env_file=".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    database_url: str = "postgresql://predmaint:predmaint@localhost:5432/predmaint"
    mqtt_host: str | None = None  # set to start the Unified Namespace consumer
    mqtt_port: int = 1883
    api_port: int = 8010
    platform_url: str = "http://localhost:8010"  # where the retraining sensor reads the drift verdict
    aas_url: str | None = None  # an AAS API v3 repository (BaSyx: http://localhost:8081) to keep the twins current
    # The copilot's language model: any OpenAI-compatible Chat Completions API. The key stays in .env (gitignored).
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_api_key: SecretStr | None = None  # SecretStr: shown as ********** in logs, reprs and errors
    readout_retention_days: int = 90
    prediction_retention_days: int = 365

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


settings = Settings()
