from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """
    App settings loaded from environment variables / .env file.
    Pydantic validates types automatically.
    """

    api_key: str = "your-secret-api-key-123"
    log_level: str = "info"
    model_dir: str = "models"
    app_version: str = "1.0.0"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

# Single instance used across the app
settings = Settings()