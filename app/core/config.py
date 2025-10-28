from typing import Optional, List, Literal
from pydantic_settings import BaseSettings
from pydantic import Field, model_validator

class Settings(BaseSettings):
    API_KEYS_ALLOWED: str = Field(..., description="Comma-separated list of allowed API keys")
    LLM_PROVIDER: Literal["openai", "none"] = "openai"
    PROVIDER_API_KEY: Optional[str] = Field(None, repr=False)
    SUMMARY_MAX_TOKENS: int = 150
    LANG_DEFAULT: str = "auto"
    REQUEST_TIMEOUT_MS: int = 8000
    CORS_ORIGINS: Optional[str] = None
    ENABLE_RATE_LIMIT: bool = False
    REDIS_URL: Optional[str] = None
    OPENAI_MODEL: str = "gpt-3.5-turbo"
    MAX_RETRIES: int = 3

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    @property
    def api_keys(self) -> List[str]:
        return [k.strip() for k in (self.API_KEYS_ALLOWED or "").split(",") if k.strip()]

    @model_validator(mode="after")
    def validate_provider_api_key(self):
        # require PROVIDER_API_KEY when an LLM provider is enabled
        if self.LLM_PROVIDER != "none" and not self.PROVIDER_API_KEY:
            raise ValueError("PROVIDER_API_KEY is required when LLM_PROVIDER != 'none'")
        return self

settings = Settings()
