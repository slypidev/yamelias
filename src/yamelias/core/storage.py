"""Unified idempotent storage adapter for SQLite, Parquet, and MySQL."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, URL

from yamelias.core.config import StorageConfig
from yamelias.core.errors import StorageError

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

CANONICAL_COLUMNS: tuple[str, ...] = (
    "title",
    "content",
    "label",
    "hashtags",
    "mentions",
    "source_dataset",
    "published_at",
)


def validate_identifier(name: str, *, origin: str = "storage.table") -> str:
    """Validate SQL table/column identifiers against a strict allow-list regex."""
    if not isinstance(name, str) or not _IDENTIFIER_RE.fullmatch(name):
        raise StorageError(
            code="YAM-STO-001",
            origin=origin,
            cause=f"Invalid SQL identifier: {name!r}.",
            hint="Use only ASCII letters, digits, and underscores, starting with a letter or underscore.",
        )
    return name


def build_mysql_url(config: StorageConfig) -> URL:
    """Build a SQLAlchemy MySQL URL safely via URL.create (never string interpolation)."""
    if config.password is None:
        raise StorageError(
            code="YAM-STO-002",
            origin="storage.password",
            cause="MySQL backend requires a password supplied via environment variable.",
            hint="Set storage.password to '${YAMELIAS_DB_PASSWORD}'.",
        )
    return URL.create(
        drivername="mysql+pymysql",
        username=config.user,
        password=config.password.get_secret_value(),
        host=config.host,
        port=int(config.port),
        database=validate_identifier(config.name, origin="storage.name"),
        query={"charset": "utf8mb4"},
    )


def filter_canonical_columns(
    df: pd.DataFrame,
    *,
    extra_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Keep canonical corpus columns (and explicit extras), dropping stray columns like 'id'."""
    allowed = list(CANONICAL_COLUMNS) + [c for c in extra_columns if c not in CANONICAL_COLUMNS]
    keep = [col for col in allowed if col in df.columns]
    if not keep:
        raise StorageError(
            code="YAM-STO-003",
            origin="storage.write",
            cause="DataFrame contains none of the canonical corpus columns.",
            hint=f"Expected at least one of: {', '.join(CANONICAL_COLUMNS)}.",
        )
    return df.loc[:, keep].copy()


class StorageAdapter:
    """Read/write corpus datasets across SQLite, Parquet, or MySQL."""

    def __init__(self, config: StorageConfig) -> None:
        self.config = config
        if config.backend in ("sqlite", "mysql"):
            validate_identifier(config.table, origin="storage.table")

    def _create_sql_engine(self) -> Engine:
        if self.config.backend == "sqlite":
            db_path = Path(self.config.path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            url = URL.create(drivername="sqlite", database=str(db_path.resolve()))
            return create_engine(url)
        if self.config.backend == "mysql":
            return create_engine(build_mysql_url(self.config))
        raise StorageError(
            code="YAM-STO-004",
            origin="storage.backend",
            cause=f"SQL engine requested for non-SQL backend '{self.config.backend}'.",
        )

    def write(
        self,
        df: pd.DataFrame,
        *,
        write_mode: str | None = None,
        extra_columns: tuple[str, ...] = (),
    ) -> int:
        """Persist ``df`` using configured backend and idempotent default ``replace``."""
        mode = write_mode or self.config.write_mode
        if mode not in ("replace", "append"):
            raise StorageError(
                code="YAM-STO-005",
                origin="storage.write_mode",
                cause=f"Unsupported write_mode '{mode}'.",
                hint="Use 'replace' or 'append'.",
            )
        clean_df = filter_canonical_columns(df, extra_columns=extra_columns)

        if self.config.backend == "parquet":
            pq_path = Path(self.config.path)
            pq_path.parent.mkdir(parents=True, exist_ok=True)
            if mode == "append" and pq_path.exists():
                existing = pd.read_parquet(pq_path)
                clean_df = pd.concat([existing, clean_df], ignore_index=True)
            clean_df.to_parquet(pq_path, index=False)
            return len(clean_df)

        engine = self._create_sql_engine()
        try:
            clean_df.to_sql(
                self.config.table,
                con=engine,
                if_exists=mode,
                index=False,
                chunksize=self.config.chunk_size,
            )
            return len(clean_df)
        finally:
            engine.dispose()

    def read(self) -> pd.DataFrame:
        """Load the full corpus DataFrame from the configured backend."""
        if self.config.backend == "parquet":
            pq_path = Path(self.config.path)
            if not pq_path.exists():
                raise StorageError(
                    code="YAM-STO-006",
                    origin=str(pq_path),
                    cause=f"Parquet corpus file not found: {pq_path}",
                    hint="Run the preprocessing stage first or check storage.path.",
                )
            return pd.read_parquet(pq_path)

        engine = self._create_sql_engine()
        try:
            return pd.read_sql_table(self.config.table, engine)
        except Exception as exc:
            raise StorageError(
                code="YAM-STO-007",
                origin=self.config.table,
                cause=f"Failed to read table '{self.config.table}': {exc}",
                hint="Ensure preprocessing ran and the configured table exists.",
            ) from exc
        finally:
            engine.dispose()

    def iter_chunks(self, *, chunk_size: int | None = None) -> Iterator[pd.DataFrame]:
        """Yield DataFrame chunks from storage (true batch streaming on Parquet & SQL)."""
        size = chunk_size or self.config.chunk_size
        if self.config.backend == "parquet":
            pq_path = Path(self.config.path)
            if not pq_path.exists():
                raise StorageError(
                    code="YAM-STO-006",
                    origin=str(pq_path),
                    cause=f"Parquet corpus file not found: {pq_path}",
                )
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=size):
                yield batch.to_pandas()
            return

        engine = self._create_sql_engine()
        try:
            for chunk in pd.read_sql_table(self.config.table, engine, chunksize=size):
                yield chunk
        finally:
            engine.dispose()
