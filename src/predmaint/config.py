"""Paths and settings. Override any of them with environment variables prefixed PREDMAINT_."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PREDMAINT_", env_file=".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    database_url: str = "postgresql://predmaint:predmaint@localhost:5432/predmaint"
    mqtt_host: str | None = None  # set to start the Unified Namespace consumer
    mqtt_port: int = 1883
    platform_url: str = "http://localhost:8010"  # where the retraining sensor reads the drift verdict
    aas_url: str | None = None  # an AAS API v3 repository (BaSyx: http://localhost:8081) to keep the twins current
    readout_retention_days: int = 90
    prediction_retention_days: int = 365

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


settings = Settings()
