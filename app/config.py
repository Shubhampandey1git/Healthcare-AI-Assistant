"""
config.py
---------
Central configuration for the entire application.
All settings are loaded from environment variables (via .env file).

Why a config file?
- No hardcoded values anywhere in the codebase — everything is configurable.
- One place to change settings (e.g., swap embedding model, change chunk size).
- Required for the assignment's "no hardcoded secrets" criterion.
- In production you'd inject these via Docker secrets or a secrets manager.
"""

import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Pydantic BaseSettings automatically reads from environment variables.
    If a variable is set in .env, it overrides the default below.
    If not set, the default value is used.
    """

    # --- LLM Configuration ---
    # Ollama runs locally on port 11434 by default
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    # The model pulled via 'ollama pull llama3' or 'ollama pull mistral'
    LLM_MODEL: str = "llama3"
    # Max tokens the LLM will generate in a single response
    LLM_MAX_TOKENS: int = 512
    # Temperature: 0.0 = deterministic, 1.0 = creative.
    # We want 0 for a factual healthcare assistant — no creative guessing.
    LLM_TEMPERATURE: float = 0.0

    # --- Embedding Model ---
    # HuggingFace model for converting text to vectors.
    # Downloaded once to ~/.cache/huggingface/ on first run.
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- ChromaDB ---
    # Where ChromaDB persists its index on disk
    VECTOR_STORE_DIR: str = "./vector_store"
    # Logical name for our collection inside ChromaDB
    CHROMA_COLLECTION_NAME: str = "healthcare_docs"

    # --- Document Ingestion ---
    # Where the .txt healthcare documents live
    DATA_DIR: str = "./data"
    # Characters per chunk (roughly 100-150 words)
    CHUNK_SIZE: int = 500
    # Overlap between consecutive chunks to avoid cutting off context
    CHUNK_OVERLAP: int = 50

    # --- RAG Retrieval ---
    # How many chunks to retrieve from ChromaDB for each question
    # 3-5 is the sweet spot: enough context, not too much noise
    TOP_K_RESULTS: int = 4

    # --- API ---
    # FastAPI app settings
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    class Config:
        # Tell Pydantic where to find the .env file
        env_file = ".env"
        env_file_encoding = "utf-8"
        # Allow extra fields in .env without raising errors
        extra = "ignore"


# Single instance imported by every other module
# Usage: from app.config import settings
settings = Settings()