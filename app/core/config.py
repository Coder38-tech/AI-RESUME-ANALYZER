from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AI Resume Analyzer"
    app_env: str = "development"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    max_pdf_size_mb: int = 5
    min_extracted_chars: int = 50
    embedding_model: str = "all-MiniLM-L6-v2"
    qdrant_path: str = "qdrant_data"
    qdrant_collection: str = "resume_evidence"
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()