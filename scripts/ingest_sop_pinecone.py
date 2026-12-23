"""Incremental MD5-cached SOP ingestion pipeline into Pinecone with chunk deduplication."""

# Central Idea : Take policy documents → extract text 
# → create chunks → generate embeddings → store them in Pinecone.
# Also track changes so that we don't have to re-ingest everything everytime.
from __future__ import annotations

# Accept command-line arguments
import argparse
# Generate MD5 and SHA-256 hashes
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pypdf
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

# Suppress the Windows symlink warning noise completely
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"

# ==========================================
# 1. PATH RESOLUTION & SETUP
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, get_settings
from src.embeddings import create_embeddings, get_embedding_spec

logger = logging.getLogger(__name__)


# ==========================================
# 4. ROBUST POLYMORPHIC PARSER
# ==========================================

# Takes different document formats extracting their contents and 
# converting them into Langchain Documents  
def parse_and_chunk_document(
    doc_path: Path,
    chunk_size: int = 600,
    chunk_overlap: int = 60,
) -> list[Document]:
    """Parse `.md`, `.txt`, `.pdf`, `.csv`, or `.xlsx` into deduplicated LangChain Documents."""
    ext = doc_path.suffix.lower()
    raw_chunks: list[Document] = [] # list of langchain document
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # Incase of md: The Markdown splitter understands the heading hierarchy.
    if ext == ".md":
        headers_to_split_on = [("#", "Header_1"), ("##", "Header_2"), ("###", "Header_3")]
        md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
        raw_text = doc_path.read_text(encoding="utf-8")
        header_docs = md_splitter.split_text(raw_text)
        raw_chunks = text_splitter.split_documents(header_docs)

    elif ext == ".txt":
        raw_text = doc_path.read_text(encoding="utf-8")
        raw_chunks = text_splitter.split_documents([Document(page_content=raw_text)])

    elif ext == ".pdf":
        pdf_docs: list[Document] = []
        try:
            with open(doc_path, "rb") as f:
                reader = pypdf.PdfReader(f)
                for page_num, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        pdf_docs.append(
                            Document(page_content=page_text, metadata={"page_number": page_num + 1})
                        )
            raw_chunks = text_splitter.split_documents(pdf_docs)
        except Exception as exc:
            logger.error("Error parsing PDF %s: %s", doc_path.name, exc)
            return []

    elif ext in [".csv", ".xlsx"]:
        # csv/xlsx files pandas dataframes mei converted taaki valid chunks bana ske 
        try:
            df = pd.read_csv(doc_path) if ext == ".csv" else pd.read_excel(doc_path)
        except Exception as exc:
            logger.error("Error reading table %s: %s", doc_path.name, exc)
            return []

        for idx, row in df.iterrows():
            row_dict = row.to_dict() # each row first converted to dictionary
            row_items = [
                f"{str(col)}: {str(val)}"
                for col, val in row_dict.items()
                if pd.notna(val) and str(val).strip() != ""
            ]
            if row_items:
                row_text = " | ".join(row_items)
                raw_chunks.append(Document(page_content=row_text, metadata={"row_index": int(idx)}))

    # sanity check: Remove duplicate chunks
    valid_chunks: list[Document] = []
    seen_hashes: set[str] = set()
    for chunk in raw_chunks:
        clean_text = chunk.page_content.strip()
        if not clean_text: # empty document is discarded
            continue
        chunk_sha = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
        if chunk_sha in seen_hashes:
            continue
        seen_hashes.add(chunk_sha)
        chunk.page_content = clean_text
        chunk.metadata["chunk_sha256"] = chunk_sha
        valid_chunks.append(chunk)

    return valid_chunks


def _load_hash_cache(cache_file: Path) -> dict[str, str]:
    if not cache_file.exists():
        return {}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# Self-healing verification in case an index was created with a wrong legacy dimension
def _ensure_pinecone_index(pc: Pinecone, index_name: str, dimension: int) -> None:
    existing_indexes = pc.list_indexes().names()
    if index_name in existing_indexes:
        desc = pc.describe_index(index_name)
        if desc.dimension != dimension:
            logger.warning(
                "Purging mismatched %s-dim index '%s' (expected %s-dim)...",
                desc.dimension,
                index_name,
                dimension,
            )
            pc.delete_index(index_name)
            existing_indexes = [name for name in existing_indexes if name != index_name]

    if index_name not in existing_indexes:
        logger.info("Creating isolated target index: %s (%d dim)...", index_name, dimension)
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

# main pipeline
def ingest_policy_documents(
    settings: Settings | None = None,
    policy_dir: Path | None = None,
    cache_file: Path | None = None,
    chunk_size: int = 600,
    chunk_overlap: int = 60,
    force: bool = False,
) -> dict[str, int]:
    """Run incremental MD5-cached SOP ingestion into Pinecone with chunk-level deduplication."""
    cfg = settings or get_settings()
    api_key = cfg.pinecone_api_key.get_secret_value() if cfg.pinecone_api_key else ""
    if not api_key:
        raise ValueError("Missing PINECONE_API_KEY in .env")

    # Set up clean production data cache path for storing the hash
    active_policy_dir = policy_dir or (PROJECT_ROOT / "data" / "policy")
    active_cache_file = cache_file or (PROJECT_ROOT / "data" / "cache" / "ingestion_hash_cache.json")
    active_cache_file.parent.mkdir(parents=True, exist_ok=True)

    hash_cache = {} if force else _load_hash_cache(active_cache_file)

    # ==========================================
    # 2. DYNAMIC ENVIRONMENT ROUTING
    # ==========================================
    # Read the explicit model identifier casing string from centralized settings / .env parameters
    # (Isolated OpenAI Index = fde-sop-index-openai | Isolated Local Model Index = fde-sop-index-local, Standard width for BGE-M3 = 1024)
    # Passes parameter dynamically; embedded model stays in CPU when LOCAL mode is selected
    spec = get_embedding_spec(cfg)
    embeddings = create_embeddings(cfg)

    # ==========================================
    # 3. PINECONE PROVISIONING
    # ==========================================
    print(
        f"Embedding Mode: [{spec.mode}] Model: [{spec.model_name}] "
        f"-> Index: [{spec.index_name}] ({spec.dimension} Dim)"
    )
    pc = Pinecone(api_key=api_key)
    _ensure_pinecone_index(pc, spec.index_name, spec.dimension)

    index_client = pc.Index(spec.index_name)
    # vector_store obj mil gaya, now you can push this obj to Pincecone
    vector_store = PineconeVectorStore(
        index_name=spec.index_name,
        embedding=embeddings,
        pinecone_api_key=api_key,
    )
    # This is the LangChain wrapper around Pinecone.
    # It allows you to work with Documents rather than 
    # manually constructing vector records.
    
    # ==========================================
    # 5. INCREMENTAL PIPELINE WITH BATCHING
    # ==========================================
    target_patterns = ["*.md", "*.txt", "*.pdf", "*.csv", "*.xlsx"]
    current_files: dict[str, Path] = {}
    for pattern in target_patterns:
        for file_path in sorted(active_policy_dir.glob(pattern)):
            current_files[file_path.name] = file_path

    print(f"Found {len(current_files)} policy file(s) in {active_policy_dir}...")

    updated_cache: dict[str, str] = {}
    cache_modified = False
    stats = {
        "processed": 0,
        "skipped": 0,
        "deleted": 0,
        "chunks_upserted": 0,
        "duplicates_skipped": 0,
    }
    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # kitni cache mei h vs kitni current ke paas
    deleted_files = set(hash_cache.keys()) - set(current_files.keys())
    for deleted_file in sorted(deleted_files):
        print(f"🗑️ Detected deleted file: {deleted_file}. Purging from Pinecone...")
        try:
            index_client.delete(filter={"source_file": {"$eq": deleted_file}})
            cache_modified = True
            stats["deleted"] += 1
        except Exception as exc:
            print(f"  ❌ Failed to purge {deleted_file}: {exc}")
    # Global chunk deduplication: Earlier inside an ind. Document remove kar rahe the
    # Here this attempts to remove duplicates across different documents.
    global_seen_chunk_hashes: set[str] = set()

    for file_name, file_path in current_files.items():
        file_hash = hashlib.md5(file_path.read_bytes()).hexdigest()
        updated_cache[file_name] = file_hash

        if not force and hash_cache.get(file_name) == file_hash:
            print(f"✨ Skipped (Unchanged): {file_name}")
            stats["skipped"] += 1
            continue

        print(f"🔄 Processing updates: {file_name}...")
        cache_modified = True

        try:
            try:
                index_client.delete(filter={"source_file": {"$eq": file_name}})
            except Exception:
                pass

            parsed_chunks = parse_and_chunk_document(
                file_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if not parsed_chunks:
                print(f"  ⚠️ No valid text chunks extracted from {file_name}.")
                continue

            chunks_to_upsert: list[Document] = []
            explicit_ids: list[str] = []

            for idx, chunk in enumerate(parsed_chunks):
                chunk_sha = chunk.metadata.get("chunk_sha256") or hashlib.sha256(
                    chunk.page_content.encode("utf-8")
                ).hexdigest()
                if chunk_sha in global_seen_chunk_hashes:
                    stats["duplicates_skipped"] += 1
                    continue
                global_seen_chunk_hashes.add(chunk_sha)

                headers = [
                    chunk.metadata.get("Header_1"),
                    chunk.metadata.get("Header_2"),
                    chunk.metadata.get("Header_3"),
                ]
                section_path = " > ".join(str(h) for h in headers if h)
                chunk.metadata["source_file"] = file_name
                chunk.metadata["file_format"] = file_path.suffix.replace(".", "").upper()
                chunk.metadata["document_type"] = "Compliance Asset"
                chunk.metadata["content_hash"] = file_hash
                chunk.metadata["chunk_sha256"] = chunk_sha
                chunk.metadata["chunk_index"] = idx
                chunk.metadata["char_count"] = len(chunk.page_content)
                if section_path:
                    chunk.metadata["section_path"] = section_path
                chunk.metadata["ingested_at_utc"] = ingested_at

                chunks_to_upsert.append(chunk)
                explicit_ids.append(f"{file_name}-{chunk_sha[:10]}-chunk-{idx}")

            if not chunks_to_upsert:
                continue

            batch_size = 100
            total_chunks = len(chunks_to_upsert)
            print(f"  📤 Upserting {total_chunks} chunk(s) in batches of {batch_size}...")

            for i in range(0, total_chunks, batch_size):
                batch_docs = chunks_to_upsert[i : i + batch_size]
                batch_ids = explicit_ids[i : i + batch_size]
                vector_store.add_documents(documents=batch_docs, ids=batch_ids)

            stats["processed"] += 1
            stats["chunks_upserted"] += total_chunks

        except Exception as exc:
            print(f"❌ Error during ingestion of {file_name}: {exc}")
            updated_cache.pop(file_name, None)

    # ==========================================
    # 6. SYNC HASH CACHE
    # ==========================================
    if cache_modified:
        active_cache_file.write_text(json.dumps(updated_cache, indent=4), encoding="utf-8")
        print("✅ Ingestion & cache update complete.")
    else:
        print("🌴 Index is already up-to-date.")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Incremental SOP Ingestion Pipeline into Pinecone")
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--chunk-overlap", type=int, default=60)
    parser.add_argument("--force", action="store_true", help="Re-ingest all policy files ignoring cache")
    args = parser.parse_args()
    ingest_policy_documents(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        force=args.force,
    )
