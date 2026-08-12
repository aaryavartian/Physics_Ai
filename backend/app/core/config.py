import os
from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GROQ_API_KEY: str = Field(default="", validation_alias="GROQ_API_KEY")
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    BACKEND_URL: str = "http://localhost:8000"
    CHROMA_PERSIST_DIRECTORY: str = "./data/chromadb"
    RAW_DATA_DIRECTORY: str = "./data/raw"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    GENERATIVE_MODEL: str = "llama-3.3-70b-versatile"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

# Instantiate settings
settings = Settings()
