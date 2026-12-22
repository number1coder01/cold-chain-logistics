"""Shared lazy embedding and Pinecone vector-store factory."""

# Central factory for embedding models and Pinecone vector database[SOP Retrieval System]

from __future__ import annotations
import logging
import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langchain_core.embeddings import Embeddings

from src.config import Settings, get_settings

if TYPE_CHECKING:
    from langchain_pinecone import PineconeVectorStore

logger = logging.getLogger(__name__)

# Suppress HuggingFace Windows symlink warnings before lazy imports occur
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "true")

# Threading Lock - A lock prevents multiple threads from simultaneously 
# modifying or initializing the shared vector-store cache.
_VECTOR_STORE_LOCK = threading.Lock()
# resource reusing by storing initialized vector stores in cache
_VECTOR_STORE_CACHE: dict[tuple[str, str, str], PineconeVectorStore] = {}

# dataclass -> Instead of passing four separate variables around, 
# you bundle related configuration into one object.
@dataclass(frozen=True)
class EmbeddingSpec:
    """Metadata describing the selected embedding backend and target Pinecone index."""

    mode: str
    model_name: str
    index_name: str
    dimension: int

# This reads the configured embedding mode from your central config.py -> if openai then text-embedding-ada-002 nahi toh local wala
def get_embedding_spec(settings: Settings | None = None) -> EmbeddingSpec:
    """Resolve active embedding mode, model identifier, index name, and dimension."""
    cfg = settings or get_settings()
    mode = cfg.normalized_embeddings_model

    if mode == "OPENAI":
        return EmbeddingSpec(
            mode="OPENAI",
            model_name="text-embedding-ada-002",
            index_name=cfg.pinecone_index_openai,
            dimension=1536,
        )
    if mode == "PINECONE_INFERENCE":
        return EmbeddingSpec(
            mode="PINECONE_INFERENCE",
            model_name=cfg.pinecone_inference_model,
            index_name=cfg.pinecone_index_inference,
            dimension=cfg.pinecone_inference_dimension,
        )
    return EmbeddingSpec(
        mode="LOCAL",
        model_name=cfg.local_embedding_model,
        index_name=cfg.pinecone_index_local,
        dimension=1024,
    )

# lazy loading instead of loading a potentially large model as soon as 
# Python imports this file, it waits until someone actually requests embeddings
def _load_huggingface_embeddings(model_name: str) -> Embeddings:
    """Load HuggingFace CPU embeddings, reusing Streamlit resource cache when active."""
    try:
        import streamlit as st

        if st.runtime.exists():
            # checking if the application is running in a Streamlit environment
            # @st.cache_resource: This decorator tells Streamlit to cache the return 
            # value of the function _cached_hf_loader.
            @st.cache_resource(show_spinner=False)
            def _cached_hf_loader(name: str) -> Embeddings:
                from langchain_huggingface import HuggingFaceEmbeddings

                logger.info("Caching local HuggingFace embedding model [%s] in Streamlit RAM.", name)
                return HuggingFaceEmbeddings(model_name=name, model_kwargs={"device": "cpu"})

            return _cached_hf_loader(model_name)
    except ImportError:
        pass

    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("Loading local HuggingFace embedding model [%s] on CPU.", model_name)
    return HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": "cpu"})


# This function takes the specification and instantiates the correct 
# implementation. [CREATING THE EMBEDDING CLIENT]
def create_embeddings(settings: Settings | None = None) -> Embeddings:
    """Instantiate the configured Embeddings client without side effects at module import."""
    cfg = settings or get_settings()
    spec = get_embedding_spec(cfg)

    if spec.mode == "OPENAI":
        from langchain_openai import OpenAIEmbeddings

        logger.info("Initializing OpenAI embeddings (index=%s).", spec.index_name)
        return OpenAIEmbeddings()

    if spec.mode == "PINECONE_INFERENCE":
        from langchain_pinecone import PineconeEmbeddings

        api_key = cfg.pinecone_api_key.get_secret_value() if cfg.pinecone_api_key else ""
        if not api_key:
            raise ValueError("Missing PINECONE_API_KEY for Pinecone Inference embeddings.")
        logger.info(
            "Initializing Pinecone Inference embeddings [%s] (dim=%d, index=%s).",
            spec.model_name,
            spec.dimension,
            spec.index_name,
        )
        return PineconeEmbeddings(
            model=spec.model_name,
            pinecone_api_key=api_key,
            dimension=spec.dimension,
        )

    return _load_huggingface_embeddings(spec.model_name)

# the main function
def get_vector_store(settings: Settings | None = None) -> "PineconeVectorStore":
    """Lazily initialize and cache the PineconeVectorStore for SOP retrieval."""
    from langchain_pinecone import PineconeVectorStore

    cfg = settings or get_settings()
    api_key = cfg.pinecone_api_key.get_secret_value() if cfg.pinecone_api_key else ""
    if not api_key:
        raise ValueError("Missing PINECONE_API_KEY in active configuration.")

    spec = get_embedding_spec(cfg)
    cache_key = (spec.mode, spec.model_name, spec.index_name)

    with _VECTOR_STORE_LOCK:
        cached = _VECTOR_STORE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        embeddings: Any = create_embeddings(cfg)
        store = PineconeVectorStore(
            index_name=spec.index_name,
            embedding=embeddings,
            pinecone_api_key=api_key,
        )
        _VECTOR_STORE_CACHE[cache_key] = store
        return store


def clear_embeddings_cache() -> None:
    """Clear cached vector stores (intended for tests and configuration reloads)."""
    with _VECTOR_STORE_LOCK:
        _VECTOR_STORE_CACHE.clear()
