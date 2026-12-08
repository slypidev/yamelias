import tempfile
import unittest
from pathlib import Path

import pandas as pd
from pydantic import SecretStr

from yamelias.core.config import StorageConfig
from yamelias.core.errors import StorageError
from yamelias.core.storage import (
    StorageAdapter,
    build_mysql_url,
    validate_identifier,
)


class TestStorageAdapter(unittest.TestCase):
    def _sample_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": [10, 20, 30, 40],
                "title": ["News 1", "News 2", "Alert 🚀", "Update"],
                "content": ["clean text one", "clean text two", "emoji test 🔥", "another body"],
                "label": ["real", "fake", "real", "fake"],
                "hashtags": ["#news", "#fake", "#launch", ""],
                "mentions": ["@who", "", "@team", ""],
                "source_dataset": ["src_a", "src_a", "src_b", "src_b"],
                "published_at": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
                "extra_unwanted": [1, 2, 3, 4],
            }
        )

    def test_identifier_allowlist_blocks_injection(self):
        self.assertEqual(validate_identifier("corpus_2026"), "corpus_2026")
        for bad in ("corpus; DROP TABLE users;--", "bad-name", "123start", "", "a b"):
            with self.assertRaises(StorageError) as ctx:
                validate_identifier(bad)
            self.assertEqual(ctx.exception.code, "YAM-STO-001")

    def test_mysql_url_uses_url_create_and_redacts_password(self):
        cfg = StorageConfig(
            backend="mysql",
            host="db.internal",
            port=3307,
            name="yamelias_corpus",
            user="yamelias",
            password=SecretStr("p@ss:w/rd#1"),
            table="corpus",
        )
        url = build_mysql_url(cfg)
        self.assertEqual(url.host, "db.internal")
        self.assertEqual(url.port, 3307)
        self.assertEqual(url.password, "p@ss:w/rd#1")
        self.assertNotIn("p@ss:w/rd#1", repr(url))

    def test_sqlite_idempotent_replace_emojis_and_chunked_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = StorageConfig(
                backend="sqlite",
                path=str(Path(tmp) / "corpus.db"),
                table="corpus",
                write_mode="replace",
                chunk_size=100,
            )
            adapter = StorageAdapter(cfg)
            df = self._sample_df()

            adapter.write(df)
            adapter.write(df)  # Idempotence: second write must NOT double rows
            loaded = adapter.read()

            self.assertEqual(len(loaded), 4)
            self.assertNotIn("id", loaded.columns)
            self.assertNotIn("extra_unwanted", loaded.columns)
            self.assertIn("source_dataset", loaded.columns)
            self.assertIn("published_at", loaded.columns)
            self.assertIn("emoji test 🔥", loaded["content"].tolist())

            chunks = list(adapter.iter_chunks(chunk_size=2))
            self.assertEqual([len(c) for c in chunks], [2, 2])

    def test_parquet_idempotent_replace_append_and_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            pq_path = str(Path(tmp) / "corpus.parquet")
            cfg = StorageConfig(backend="parquet", path=pq_path, write_mode="replace")
            adapter = StorageAdapter(cfg)
            df = self._sample_df()

            adapter.write(df)
            adapter.write(df)
            self.assertEqual(len(adapter.read()), 4)

            append_adapter = StorageAdapter(
                StorageConfig(backend="parquet", path=pq_path, write_mode="append")
            )
            append_adapter.write(df.iloc[:1])
            self.assertEqual(len(append_adapter.read()), 5)

            chunks = list(append_adapter.iter_chunks(chunk_size=2))
            self.assertEqual([len(c) for c in chunks], [2, 2, 1])


if __name__ == "__main__":
    unittest.main()
