"""Isolate Arrow's native libraries from PyTorch, including on Windows."""

import json
import os
import subprocess
import sys
from pathlib import Path


def parquet(path, rows, columns=None):
    # This is a bounded summary. Large streams are written in batches by their own reader.
    subprocess.run(
        [sys.executable, "-B", "-m", "planning.long_horizon.tables", str(path)],
        input=json.dumps([rows, columns], allow_nan=False).encode(),
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def write_rows(path, rows, columns=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if columns:
        schema = pa.schema(
            [(k, pa.type_for_alias(dtype)) for k, dtype in columns.items()]
        )
        table = pa.Table.from_pylist(rows, schema=schema)
    elif rows:
        keys = sorted({key for row in rows for key in row})
        table = pa.table({key: [r.get(key) for r in rows] for key in keys})
    else:
        raise ValueError("an empty table requires explicit column types")
    temp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, temp, compression="zstd")
    if pq.read_metadata(temp).num_rows != len(rows):
        raise IOError("table readback")
    os.replace(temp, path)


if __name__ == "__main__":
    write_rows(Path(sys.argv[1]), *json.load(sys.stdin.buffer))
