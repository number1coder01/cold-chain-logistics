"""Offline tests for embeddings factory, lazy caching, and SOP ingestion helpers."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ingest_sop_pinecone import ingest_policy_documents, parse_and_chunk_document
from src.config import Settings
from src.embeddings import clear_embeddings_cache, create_embeddings, get_embedding_spec, get_vector_store


class TestEmbeddingsFactory(unittest.TestCase):
    """Tests embedding backend routing and lazy vector-store caching."""

    def tearDown(self) -> None:
        clear_embeddings_cache()

    def test_embedding_spec_modes(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            local_cfg = Settings(_env_file=None, embeddings_model="LOCAL")
            inf_cfg = Settings(_env_file=None, embeddings_model="pinecone")
            oa_cfg = Settings(_env_file=None, embeddings_model="OPENAI")

        local_spec = get_embedding_spec(local_cfg)
        self.assertEqual((local_spec.mode, local_spec.dimension, local_spec.index_name), ("LOCAL", 1024, "fde-sop-index-local"))

        inf_spec = get_embedding_spec(inf_cfg)
        self.assertEqual((inf_spec.mode, inf_spec.dimension, inf_spec.index_name), ("PINECONE_INFERENCE", 1024, "fde-sop-index-inference"))
        self.assertEqual(inf_spec.model_name, "llama-text-embed-v2")

        oa_spec = get_embedding_spec(oa_cfg)
        self.assertEqual((oa_spec.mode, oa_spec.dimension, oa_spec.index_name), ("OPENAI", 1536, "fde-sop-index-openai"))

    def test_create_pinecone_inference_embeddings_requires_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = Settings(_env_file=None, embeddings_model="PINECONE_INFERENCE")
            with self.assertRaises(ValueError):
                create_embeddings(cfg)

    def test_create_pinecone_inference_embeddings_success(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = Settings(
                _env_file=None,
                embeddings_model="PINECONE_INFERENCE",
                pinecone_api_key="pcsk_test_fake",
            )
        with patch("langchain_pinecone.PineconeEmbeddings") as mock_pe:
            create_embeddings(cfg)
            mock_pe.assert_called_once_with(
                model="llama-text-embed-v2",
                pinecone_api_key="pcsk_test_fake",
                dimension=1024,
            )

    def test_get_vector_store_is_cached_per_spec(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = Settings(
                _env_file=None,
                embeddings_model="PINECONE_INFERENCE",
                pinecone_api_key="pcsk_test_fake",
            )
        fake_emb = MagicMock()
        with patch("src.embeddings.create_embeddings", return_value=fake_emb) as mock_create, \
             patch("langchain_pinecone.PineconeVectorStore") as mock_vs:
            s1 = get_vector_store(cfg)
            s2 = get_vector_store(cfg)
            self.assertIs(s1, s2)
            mock_create.assert_called_once()
            mock_vs.assert_called_once()


class TestSOPIngestion(unittest.TestCase):
    """Tests polymorphic parsing and incremental MD5 cache ingestion without network."""

    def test_parse_markdown_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            md_file = tmp_dir / "policy.md"
            md_file.write_text("# Header 1\n## Section A\nMaintain 0.0C to 4.0C.\n", encoding="utf-8")
            md_chunks = parse_and_chunk_document(md_file)
            self.assertEqual(len(md_chunks), 1)
            self.assertEqual(md_chunks[0].metadata.get("Header_1"), "Header 1")
            self.assertEqual(md_chunks[0].metadata.get("Header_2"), "Section A")

            csv_file = tmp_dir / "rules.csv"
            csv_file.write_text("Rule,Limit\nTempMax,4.0\n", encoding="utf-8")
            csv_chunks = parse_and_chunk_document(csv_file)
            self.assertEqual(len(csv_chunks), 1)
            self.assertIn("Rule: TempMax | Limit: 4.0", csv_chunks[0].page_content)

    def test_incremental_ingestion_skips_unchanged_and_purges_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            policy_dir = tmp_dir / "policy"
            policy_dir.mkdir()
            sop_file = policy_dir / "sop.md"
            sop_file.write_text("# SOP\nRule 1\n", encoding="utf-8")
            cache_file = tmp_dir / "cache.json"
            cache_file.write_text(json.dumps({"removed.md": "deadbeef"}), encoding="utf-8")

            with patch.dict(os.environ, {}, clear=True):
                cfg = Settings(
                    _env_file=None,
                    embeddings_model="PINECONE_INFERENCE",
                    pinecone_api_key="pcsk_test_fake",
                )

            mock_index = MagicMock()
            mock_pc = MagicMock()
            mock_pc.list_indexes.return_value.names.return_value = [cfg.pinecone_index_inference]
            mock_pc.describe_index.return_value.dimension = 1024
            mock_pc.Index.return_value = mock_index
            mock_vs = MagicMock()

            with patch("scripts.ingest_sop_pinecone.create_embeddings", return_value=MagicMock()), \
                 patch("scripts.ingest_sop_pinecone.Pinecone", return_value=mock_pc), \
                 patch("scripts.ingest_sop_pinecone.PineconeVectorStore", return_value=mock_vs):
                stats1 = ingest_policy_documents(cfg, policy_dir=policy_dir, cache_file=cache_file)
                self.assertEqual(stats1["processed"], 1)
                self.assertEqual(stats1["deleted"], 1)
                self.assertEqual(stats1["chunks_upserted"], 1)
                mock_index.delete.assert_any_call(filter={"source_file": {"$eq": "removed.md"}})
                mock_vs.add_documents.assert_called_once()

                # Second run with unchanged file must skip without upserting
                stats2 = ingest_policy_documents(cfg, policy_dir=policy_dir, cache_file=cache_file)
                self.assertEqual(stats2["processed"], 0)
                self.assertEqual(stats2["skipped"], 1)
                self.assertEqual(mock_vs.add_documents.call_count, 1)


if __name__ == "__main__":
    unittest.main()
