from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")
    discharge_database_url: str = ""
    data_dir: Path = ROOT / "data" / "records"
    qwen_model: str = "qwen3.8:latest"
    vision_model: str = ""
    ocr_backend: Literal["rapidocr", "paddleocr"] = "rapidocr"
    sql_agent_url: str = "http://127.0.0.1:8001"
    medguide_url: str = "http://127.0.0.1:8000"
    medguide_token: str = ""
    extraction_workers: int = Field(2, ge=1, le=8)
    queue_limit: int = Field(64, ge=1, le=1000)
    user_queue_limit: int = Field(8, ge=1, le=100)

    @field_validator("qwen_model", "vision_model")
    @classmethod
    def local_model(cls, value):
        if "cloud" in value.lower():
            raise ValueError("Use local model weights")
        return value

    @field_validator("sql_agent_url", "medguide_url")
    @classmethod
    def local_agent(cls, value):
        import re

        if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):[0-9]{1,5}/?", value):
            raise ValueError("Use a loopback agent address")
        return value


settings = Settings()
