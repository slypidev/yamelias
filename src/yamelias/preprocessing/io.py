"""Safe input file readers for CSV, Excel, JSON, and Parquet datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from yamelias.core.errors import DataError


def read_input_file(data_path: str | Path) -> pd.DataFrame:
    """Read a tabular dataset into a DataFrame with UTF-8/emoji support."""
    path = Path(data_path)
    if not path.exists():
        raise DataError(
            code="YAM-DAT-001",
            origin=str(path),
            cause=f"Input dataset file not found: {path}",
            hint="Verify the file path in preprocessing.datasets[].file.",
        )

    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path, encoding="utf-8")
    if ext in {".xlsx", ".xls", ".xlsm", ".xlsb"}:
        # pd.read_excel does not accept an encoding keyword argument.
        return pd.read_excel(path)
    if ext == ".json":
        return pd.read_json(path, encoding="utf-8")
    if ext == ".parquet":
        return pd.read_parquet(path)

    raise DataError(
        code="YAM-DAT-001",
        origin=str(path),
        cause=f"Unsupported dataset file extension '{ext}'.",
        hint="Use .csv, .xlsx/.xls/.xlsm/.xlsb, .json, or .parquet.",
    )
