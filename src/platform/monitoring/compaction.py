"""Compact one ``dt`` partition of Silver inference logs into a few large Parquet files.

The log monitor writes one object per (flush, dt, Kafka partition), so a day accumulates many
small files. ``compact_dt``:

1. reads every ``.parquet`` under ``<prefix>/dt=<dt>/`` (earlier compacted files included, so
   it can be re-run);
2. sorts by (kafka_partition, kafka_offset) and drops duplicate ``request_id`` keeping the
   lowest offset, the same rule as ``read_logs``;
3. writes ``compacted-<digest>-<i>.parquet`` chunks of at most ``max_rows_per_file`` rows
   (``digest`` = sha256 of the sorted input keys, so a re-run over the same inputs writes the
   same names);
4. re-reads the chunks and checks the row count and that ``request_id`` is unique;
5. only then deletes the input objects.

A crash between 3 and 5 leaves inputs and outputs side by side: ``read_logs`` drops the
duplicate rows and the next run merges everything again. Today's partition (UTC) is refused
unless ``force=True``, because the monitor may still be writing into it.

``max_rows_per_file`` default 1 000 000: at the measured ~28 req/s one gateway logs ~2.4 M rows
a day, so a day is 3 files. Compacted rows measured 42 B/row on the S2 E2E logs (820 files /
5.25 MB -> 1 file / 0.198 MB for 4760 rows), so a full file is ~42 MB on disk: large enough to
avoid the small-file overhead, small enough to read whole on this laptop (the drift job does).

CLI::

    python -m src.platform.monitoring.compaction --store local:/tmp/silver --dt 2026-12-18
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from src.platform.monitoring.log_monitor_service import (
    PREFIX,
    LocalObjectStore,
    ObjectStore,
    S3ObjectStore,
)

logger = logging.getLogger(__name__)

MAX_ROWS_PER_FILE = 1_000_000


@dataclass
class CompactionResult:
    dt: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    rows_in: int = 0
    rows_out: int = 0

    @property
    def duplicates_dropped(self) -> int:
        return self.rows_in - self.rows_out


def _today_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def compact_dt(
    store: ObjectStore, dt: str, *, prefix: str = PREFIX,
    max_rows_per_file: int = MAX_ROWS_PER_FILE, force: bool = False, today: str | None = None,
) -> CompactionResult:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    datetime.strptime(dt, "%Y-%m-%d")  # ValueError on a malformed dt
    if max_rows_per_file < 1:
        raise ValueError("max_rows_per_file must be >= 1")
    if not force and dt >= (today or _today_utc()):
        raise ValueError(f"dt={dt} is today or in the future (UTC); pass force=True")

    res = CompactionResult(dt=dt)
    base = f"{prefix}/dt={dt}/"
    res.inputs = [k for k in store.list(base) if k.endswith(".parquet")]
    if len(res.inputs) <= 1:
        logger.info("dt=%s: %d file(s), nothing to compact", dt, len(res.inputs))
        return res

    tables = [pq.read_table(io.BytesIO(store.get(k))) for k in res.inputs]
    table = pa.concat_tables(tables)
    res.rows_in = table.num_rows
    table = table.sort_by([("kafka_partition", "ascending"), ("kafka_offset", "ascending")])
    keep = ~pd.Index(table.column("request_id").to_pandas()).duplicated(keep="first")
    table = table.filter(pa.array(keep))
    res.rows_out = table.num_rows

    digest = hashlib.sha256("\n".join(sorted(res.inputs)).encode()).hexdigest()[:12]
    for i, start in enumerate(range(0, table.num_rows, max_rows_per_file)):
        key = f"{base}compacted-{digest}-{i:04d}.parquet"
        buf = io.BytesIO()
        pq.write_table(table.slice(start, max_rows_per_file), buf)
        store.put(key, buf.getvalue())
        res.outputs.append(key)

    # Verify before deleting anything.
    written = pa.concat_tables([pq.read_table(io.BytesIO(store.get(k))) for k in res.outputs])
    ids = written.column("request_id").to_pandas()
    if written.num_rows != res.rows_out or ids.duplicated().any():
        raise RuntimeError(f"dt={dt}: verification failed, inputs kept ({res.outputs} written)")

    outputs = set(res.outputs)
    for key in res.inputs:
        if key not in outputs:
            store.delete(key)
    logger.info("dt=%s: %d files / %d rows -> %d files / %d rows (%d duplicates dropped)",
                dt, len(res.inputs), res.rows_in, len(res.outputs), res.rows_out,
                res.duplicates_dropped)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compact one dt partition of Silver inference logs")
    p.add_argument("--store", default="s3", help="'s3' (apcl-silver) or 'local:<dir>'")
    p.add_argument("--dt", required=True, help="YYYY-MM-DD (UTC)")
    p.add_argument("--max-rows-per-file", type=int, default=MAX_ROWS_PER_FILE)
    p.add_argument("--force", action="store_true", help="allow today's (still open) partition")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    store = (LocalObjectStore(args.store.split(":", 1)[1]) if args.store.startswith("local:")
             else S3ObjectStore())
    try:
        res = compact_dt(store, args.dt, max_rows_per_file=args.max_rows_per_file,
                         force=args.force)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    print(f"dt={res.dt} inputs={len(res.inputs)} outputs={len(res.outputs)} "
          f"rows_in={res.rows_in} rows_out={res.rows_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
