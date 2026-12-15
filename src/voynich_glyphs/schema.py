"""Versioned table schemas (``schemas/*.json``) and validation on write."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

TYPES = {
    "string": pa.string(),
    "int64": pa.int64(),
    "float64": pa.float64(),
    "bool": pa.bool_(),
    "list<string>": pa.list_(pa.string()),
    "list<float64>": pa.list_(pa.float64()),
    "list<int64>": pa.list_(pa.int64()),
}


class SchemaError(ValueError):
    pass


def load_schema(path: Path) -> tuple[pa.Schema, dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    fields = [pa.field(c["name"], TYPES[c["type"]], nullable=c["nullable"]) for c in doc["columns"]]
    meta = {"schema_name": doc["name"], "schema_version": doc["version"]}
    return pa.schema(fields, metadata=meta), doc


def to_table(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    names = set(schema.names)
    for i, row in enumerate(rows):
        unknown = set(row) - names
        missing = names - set(row)
        if unknown or missing:
            raise SchemaError(f"row {i}: unknown columns {sorted(unknown)}, missing {sorted(missing)}")
        for f in schema:
            if not f.nullable and row[f.name] is None:
                raise SchemaError(f"row {i}: column {f.name} is null")
    return pa.Table.from_pylist(rows, schema=schema)


# Columns that describe how a run was executed, not what it produced. They stay in memory for logs and
# reports but are never stored, so replaying a build from the cache reproduces its tables byte for byte.
EXECUTION_COLUMNS = frozenset({"cached"})


def stored(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` without execution-only columns (see EXECUTION_COLUMNS)."""
    return [{k: v for k, v in r.items() if k not in EXECUTION_COLUMNS} for r in rows]


def write_parquet(rows: list[dict[str, Any]], schema: pa.Schema, path: Path, group_by: str | None = None
                  ) -> pa.Table:
    return write_table(to_table(rows, schema), path, group_by)


def write_table(table: pa.Table, path: Path, group_by: str | None = None) -> pa.Table:
    """Write an already validated table (see to_table) atomically. With ``group_by``, each run of equal values
    in that column becomes its own row group, so readers filtering on it decode only the matching pages."""
    if group_by is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(table, tmp)
        tmp.replace(path)
        return table
    with TableWriter(path, table.schema) as w:
        keys = table.column(group_by).to_pylist()
        start = 0
        for i in range(1, len(keys) + 1):
            if i == len(keys) or keys[i] != keys[start]:
                w.write(table.slice(start, i - start))
                start = i
    return table


class TableWriter:
    """Streams validated tables into one parquet file, one row group per ``write`` call; the file appears at
    ``path`` only when the writer closes without an error."""

    def __init__(self, path: Path, schema: pa.Schema):
        self.path, self.schema = path, schema
        self.tmp = path.with_name(path.name + ".tmp")
        self.rows = 0

    def __enter__(self) -> "TableWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._w = pq.ParquetWriter(self.tmp, self.schema)
        return self

    def write(self, table: pa.Table) -> None:
        if table.num_rows:
            self._w.write_table(table, row_group_size=table.num_rows)
            self.rows += table.num_rows

    def __exit__(self, exc_type, exc, tb) -> None:
        self._w.close()
        if exc_type is None:
            self.tmp.replace(self.path)
        else:
            self.tmp.unlink(missing_ok=True)
