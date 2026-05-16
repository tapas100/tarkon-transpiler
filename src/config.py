from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "tarkon-transpiler"
    PORT: int = 7000

    # LLM backend (Ollama OpenAI-compat or any OpenAI-compat endpoint)
    LLM_URL: str = "http://localhost:11434/v1"
    LLM_MODEL: str = "qwen2.5:3b"
    LLM_TIMEOUT_S: float = 8.0
    LLM_ENABLED: bool = True
    LLM_MAX_TOKENS: int = 256

    # Optional API key auth (empty string = no auth)
    API_KEY: str = ""

    LOG_LEVEL: str = "INFO"


settings = Settings()
