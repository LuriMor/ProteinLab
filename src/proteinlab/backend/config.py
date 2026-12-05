from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PROTEINLAB_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    database_url: SecretStr
    usalign_executable: Path = Path(".local/tools/USalign")
    artifact_root: Path = Path(".local/artifacts")

    @field_validator("database_url")
    @classmethod
    def require_postgresql(cls, value: SecretStr) -> SecretStr:
        try:
            url = make_url(value.get_secret_value())
        except ArgumentError:
            raise ValueError("A PostgreSQL psycopg database URL is required") from None
        if url.drivername != "postgresql+psycopg" or not url.database:
            raise ValueError("A PostgreSQL psycopg database URL is required")
        return value
