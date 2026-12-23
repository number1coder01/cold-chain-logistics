"""Centralized configuration and safe logging setup for Cloud-Chain."""

# Centralized pydantic-settings configuration (Settings, get_settings, 
# configure_logging) with case-insensitive env handling, SecretStr masking,
# SQL_SERVER_DATABASE/SQL_ENCRYPT/SQL_TRUST_SERVER_CERT options, 
# and .env loading.
# Bcz of this diff files wont be independently reading env variables

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # SQL Server configuration
    sql_server_host: str = Field(default="localhost")
    sql_server_port: int = Field(default=1433, ge=1, le=65535)
    sql_server_database: str = Field(default="master")
    sql_odbc_driver: str | None = Field(default=None)
    sql_encrypt: str = Field(default="no")
    sql_trust_server_cert: str = Field(default="yes")
    sql_connection_timeout_sec: int = Field(default=10, ge=1, le=120)
    sql_query_timeout_sec: int = Field(default=15, ge=1, le=120)
    sql_max_rows: int = Field(default=25, ge=1, le=500)

    sql_admin_user: str | None = Field(default=None)
    # SecretStr : protecting credentials [to prevent from being printed into the logs]
    # SecretStr masks accidental display; it does not encrypt your 
    # password or prevent someone from deliberately extracting it.
    sql_admin_password: SecretStr | None = Field(default=None)
    sql_agent_user: str = Field(default="USR_FDE_RO")
    sql_agent_password: SecretStr | None = Field(default=None)

    # LLM orchestration
    agent_llm: str = Field(
        default="NVIDIA",
        validation_alias=AliasChoices("AGENT_LLM", "Agent_llm"),
    )
    nvidia_api_key: SecretStr | None = Field(default=None)
    nvidia_model: str = Field(default="nvidia/nemotron-3.5-super-vl-120b-a12b")
    ollama_model: str = Field(default="qwen2.5:7b")
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    llm_timeout_sec: float = Field(default=45.0, gt=0.0, le=300.0)

    # Vector store & embeddings
    pinecone_api_key: SecretStr | None = Field(default=None)
    embeddings_model: str = Field(
        default="LOCAL",
        validation_alias=AliasChoices("EMBEDDINGS_MODEL", "Embeddings_model"),
    )
    local_embedding_model: str = Field(
        default="BAAI/bge-m3",
        validation_alias=AliasChoices("LOCAL_EMBEDDING_MODEL", "Local_Embedding_Model"),
    )
    pinecone_inference_model: str = Field(default="llama-text-embed-v2")
    pinecone_inference_dimension: int = Field(default=1024, ge=64, le=4096)
    pinecone_index_local: str = Field(default="fde-sop-index-local")
    pinecone_index_inference: str = Field(default="fde-sop-index-inference")
    pinecone_index_openai: str = Field(default="fde-sop-index-openai")
    openai_api_key: SecretStr | None = Field(default=None)
    sop_top_k: int = Field(default=4, ge=1, le=20)
    sop_min_score: float = Field(default=0.25, ge=0.0, le=1.0)

    # External REST services, MCP & logging
    weather_api_timeout_sec: float = Field(default=6.0, gt=0.0, le=60.0)
    weather_api_max_retries: int = Field(default=2, ge=0, le=5)
    mcp_tool_timeout_sec: float = Field(default=45.0, gt=1.0, le=300.0)
    max_investigation_steps: int = Field(default=6, ge=1, le=15)
    log_level: str = Field(default="INFO")

    @property
    def normalized_agent_llm(self) -> str:
        """Return uppercase normalized LLM provider selector."""
        return self.agent_llm.strip().upper()

    @property
    def normalized_embeddings_model(self) -> str:
        """Return uppercase normalized embeddings mode selector."""
        mode = self.embeddings_model.strip().upper()
        if mode in {"PINECONE", "PINECONE_INFERENCE", "INFERENCE"}:
            return "PINECONE_INFERENCE"
        if mode == "OPENAI":
            return "OPENAI"
        return "LOCAL"

    @property
    def active_pinecone_index(self) -> str:
        """Return Pinecone index name corresponding to configured embeddings mode."""
        mode = self.normalized_embeddings_model
        if mode == "OPENAI":
            return self.pinecone_index_openai
        if mode == "PINECONE_INFERENCE":
            return self.pinecone_index_inference
        return self.pinecone_index_local


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once without overwriting existing custom handlers."""
    numeric_level = getattr(logging, level.strip().upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root_logger.setLevel(numeric_level)

# You would repeatedly construct settings objects and reload configuration.
# With lru_cache(maxsize=1), the first call constructs the object. 
# Subsequent calls return the same cached object.
# Toh doosri files call this function to get the settings object
def _load_streamlit_secrets_into_env() -> None:
    """Populate missing env vars from Streamlit st.secrets when running inside Streamlit."""
    try:
        import streamlit as st

        if not st.runtime.exists():
            return
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(value))
    except Exception:
        # Running outside Streamlit or no secrets.toml present; fall back cleanly to env/.env
        pass


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance, load `.env` safely, and configure logging."""
    _load_streamlit_secrets_into_env()
    if DEFAULT_ENV_FILE.exists():
        load_dotenv(DEFAULT_ENV_FILE, override=False)
    settings = Settings()
    configure_logging(settings.log_level)
    return settings


def clear_settings_cache() -> None:
    """Clear cached settings (intended for tests or env reloads)."""
    get_settings.cache_clear()
