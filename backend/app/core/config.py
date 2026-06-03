import os
from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GEMINI_API_KEY: str = Field(default="", validation_alias="GEMINI_API_KEY")
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    BACKEND_URL: str = "http://localhost:8000"
    CHROMA_PERSIST_DIRECTORY: str = "./data/chromadb"
    RAW_DATA_DIRECTORY: str = "./data/raw"
    EMBEDDING_MODEL: str = "models/text-embedding-004"
    GENERATIVE_MODEL: str = "gemini-1.5-flash"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

# Instantiate settings
settings = Settings()
