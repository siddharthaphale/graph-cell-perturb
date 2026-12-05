"""Acquire exact drug-response source cells and separate development and held-out data.

Uses the pinned Tahoe-100M release. Training-partition gene selection, transforms
and graph construction remain in the experiment preparation workflows.
"""

import argparse
import io
import json
import shutil
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
from pydantic import NonNegativeInt, PositiveInt

from graphperturb.data_loaders.compound_generalisation import verify_frozen_extension
from graphperturb.data_loaders.source_files import (
    TAHOE_REPO,
    TAHOE_REVISION,
    load_dataset_files,
    load_dataset_metadata,
)
from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.configuration_io import read_experiment_configuration
from graphperturb.utils.paths import CONFIG_DIR
from graphperturb.utils.validation import StrictModel, validate_arguments

if TYPE_CHECKING:
    import pyarrow as pa


SHARD_COLUMNS = [
    "genes",
    "expressions",
    "drug",
    "sample",
    "BARCODE_SUB_LIB_ID",
    "cell_line_id",
    "plate",
]


class _TransferBudget:
    """Budget planned reads and returned response bodies across extraction workers."""

    def __init__(self, cap: int):
        """Start with no fetched or reserved bytes.

        Args:
            cap (int): Limit applied to planned reads and counted response bodies.

        Returns:
            None: Initialize the shared counter.
        """
        self.cap = cap
        self.fetched = 0
        self.reserved = 0
        self.requests = 0
        self.aborted = False
        self.lock = threading.Lock()

    def abort(self) -> None:
        """Refuse every later reservation after a worker fails.

        Returns:
            None: Mark the budget as aborted.
        """
        with self.lock:
            self.aborted = True

    def reserve(self, planned: int, label: str) -> None:
        """Reserve planned bytes, refusing work that could pass the cap.

        Args:
            planned (int): Estimated bytes for the reserved work.
            label (str): Work item named in the error message.

        Returns:
            None: Record the reservation.
        """
        with self.lock:
            if self.aborted:
                raise RuntimeError(f"Extraction stopped before {label} after an earlier failure.")
            if self.fetched + self.reserved + planned > self.cap:
                raise ValueError(
                    f"Fetching {label} could exceed the transfer cap: {self.fetched} fetched, "
                    f"{self.reserved} reserved, {planned} planned, cap {self.cap}."
                )
            self.reserved += planned

    def release(self, planned: int) -> None:
        """Return a reservation after its work finishes or fails.

        Args:
            planned (int): Bytes previously reserved.

        Returns:
            None: Update the reservation total.
        """
        with self.lock:
            self.reserved -= planned

    def add(self, received: int) -> None:
        """Count a returned response body and check the shared limit.

        Args:
            received (int): Body bytes returned by the HTTP helper.

        Returns:
            None: Update the fetched total.
        """
        with self.lock:
            self.fetched += received
            self.requests += 1
            if self.fetched > self.cap:
                raise ValueError(f"Fetched {self.fetched} bytes, beyond the cap {self.cap}.")


class _HubRangeSource:
    """Fetch byte ranges of one pinned shard after a single resolver call."""

    def __init__(self, shard: str, revision: str, size: int):
        """Resolve the shard once to its download location and check its size.

        Args:
            shard (str): Repository-relative shard path.
            revision (str): Pinned dataset revision.
            size (int): Expected shard size from the pinned index.

        Returns:
            None: Store the resolved location.
        """
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        self.url = hf_hub_url(TAHOE_REPO, shard, repo_type="dataset", revision=revision)
        metadata = get_hf_file_metadata(self.url, retry_on_errors=True)
        if metadata.size is not None and metadata.size != size:
            raise ValueError(f"{shard} is {metadata.size} bytes, not the indexed {size}.")
        self.location = metadata.location
        self.size = size

    def fetch(self, start: int, stop: int, budget: _TransferBudget) -> bytes:
        """Fetch bytes ``[start, stop)`` with the library's documented backoff.

        ``http_backoff`` waits on 429 using the Retry-After and RateLimit headers and
        retries transient failures without adding concurrency. Only its returned body
        is counted; traffic consumed inside its retry loop is not exposed here.

        Args:
            start (int): First byte offset.
            stop (int): Byte offset after the last requested byte.
            budget (_TransferBudget): Shared transfer counter.

        Returns:
            bytes: Exactly the requested bytes.
        """
        from huggingface_hub.utils import hf_raise_for_status, http_backoff

        response = http_backoff(
            "GET",
            self.location,
            headers={"Range": f"bytes={start}-{stop - 1}"},
            follow_redirects=True,
            timeout=120,
            max_wait_time=120,
        )
        budget.add(len(response.content))
        hf_raise_for_status(response)
        expected_range = f"bytes {start}-{stop - 1}/{self.size}"
        if (
            response.status_code != 206
            or len(response.content) != stop - start
            or response.headers.get("Content-Range") != expected_range
        ):
            raise ValueError(f"Range request for {self.url} returned an unexpected body.")
        return response.content


class _SparseFile(io.RawIOBase):
    """Serve reads from fetched byte ranges of a file, refusing any unfetched byte."""

    def __init__(self, size: int, ranges: dict[int, bytes]):
        """Store fetched ranges keyed by start offset.

        Args:
            size (int): Full file size.
            ranges (dict[int, bytes]): Fetched bytes keyed by their start offset.

        Returns:
            None: Initialize the file at position zero.
        """
        self.size, self.ranges, self.position = size, ranges, 0

    def readable(self) -> bool:
        """Report that the file can be read.

        Returns:
            bool: Always true.
        """
        return True

    def seekable(self) -> bool:
        """Report that the file supports seeking.

        Returns:
            bool: Always true.
        """
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move the read position.

        Args:
            offset (int): Offset relative to ``whence``.
            whence (int): Seek origin.

        Returns:
            int: New absolute position.
        """
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def tell(self) -> int:
        """Return the read position.

        Returns:
            int: Absolute position.
        """
        return self.position

    def read(self, size: int = -1) -> bytes:
        """Read from one fetched range.

        Args:
            size (int): Bytes requested, or all remaining bytes.

        Returns:
            bytes: Requested bytes.
        """
        stop = self.size if size is None or size < 0 else min(self.size, self.position + size)
        for start, data in self.ranges.items():
            if start <= self.position and stop <= start + len(data):
                chunk = data[self.position - start : stop - start]
                self.position = stop
                return chunk
        raise ValueError(f"Bytes {self.position}-{stop} were not fetched; refusing to read.")

    def readinto(self, buffer) -> int:
        """Read into a caller buffer.

        Args:
            buffer (memoryview): Destination buffer.

        Returns:
            int: Bytes copied.
        """
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


_FOOTER_PROBE = 1 << 20


def _range_source(shard: str, revision: str, size: int):
    """Return the byte-range source for one shard; tests replace this with a local reader.

    Args:
        shard (str): Repository-relative shard path.
        revision (str): Pinned dataset revision.
        size (int): Expected shard size.

    Returns:
        _HubRangeSource: Range reader with ``fetch(start, stop, budget)``.
    """
    return _HubRangeSource(shard, revision, size)


def _chunk_span(group, names: list[str], columns: list[str]) -> tuple[int, int]:
    """Return the byte span covering the selected column chunks of one row group.

    Args:
        group (pq.RowGroupMetaData): Row-group metadata.
        names (list[str]): Leaf column paths in schema order.
        columns (list[str]): Selected top-level columns.

    Returns:
        tuple[int, int]: Start and stop byte offsets.
    """
    starts, stops = [], []
    for position, name in enumerate(names):
        if name.split(".")[0] not in columns:
            continue
        chunk = group.column(position)
        start = chunk.data_page_offset
        if chunk.has_dictionary_page and chunk.dictionary_page_offset is not None:
            start = min(start, chunk.dictionary_page_offset)
        starts.append(start)
        stops.append(start + chunk.total_compressed_size)
    return min(starts), max(stops)


def _parse_cells(
    table: "pa.Table", cell_ids: set[str], token_to_column: dict[int, int]
) -> tuple[dict, int]:
    """Keep selected cells of one row-group table and validate their token-count lists.

    Args:
        table (pa.Table): Shard rows with ``SHARD_COLUMNS``.
        cell_ids (set[str]): Selected cell identifiers.
        token_to_column (dict[int, int]): Registered gene tokens mapped to column positions.

    Returns:
        tuple[dict, int]: Parsed selected cells and the number of selected rows.
    """
    import pyarrow as pa

    if missing := set(SHARD_COLUMNS) - set(table.column_names):
        raise ValueError(f"Shard rows lack columns {sorted(missing)}.")
    ids = table.column("BARCODE_SUB_LIB_ID").to_pylist()
    keep = [position for position, cell in enumerate(ids) if cell in cell_ids]
    selected = table.take(pa.array(keep, type=pa.int64())) if keep else table.slice(0, 0)
    for name in SHARD_COLUMNS:
        if selected.column(name).null_count:
            raise ValueError(f"Selected cells have missing {name} values.")
    parsed = {name: [] for name in ("cell", "plate", "sample", "cell_line", "drug")}
    parsed.update(columns=[], counts=[], leading_token=[], leading_value=[])
    for row in selected.to_pylist():
        cell = row["BARCODE_SUB_LIB_ID"]
        genes = np.asarray(row["genes"], dtype=np.int64)
        values = np.asarray(row["expressions"], dtype=np.float64)
        if len(genes) != len(values) or len(genes) < 2:
            raise ValueError(f"Malformed token and count lists for cell {cell}.")
        # The first entry marks the CLS token; its paired value is not a gene count.
        tokens, counts = genes[1:], values[1:]
        if (
            not np.isfinite(counts).all()
            or (counts < 0).any()
            or not np.equal(counts, np.floor(counts)).all()
            or (counts >= 2**31).any()
        ):
            raise ValueError(f"Counts must be nonnegative integers for {cell}.")
        try:
            columns = np.fromiter((token_to_column[int(t)] for t in tokens), dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"Unregistered gene token {error} in {cell}.") from None
        if len(np.unique(columns)) != len(columns):
            raise ValueError(f"Repeated gene token in {cell}.")
        parsed["cell"].append(cell)
        parsed["plate"].append(row["plate"])
        parsed["sample"].append(row["sample"])
        parsed["cell_line"].append(row["cell_line_id"])
        parsed["drug"].append(row["drug"])
        parsed["columns"].append(columns.astype(np.int32))
        parsed["counts"].append(counts.astype(np.int32))
        parsed["leading_token"].append(int(genes[0]))
        parsed["leading_value"].append(float(values[0]))
    return parsed, len(keep)


def _parse_shard(
    shard: str,
    row_groups: list[int],
    size: int,
    planned: int,
    revision: str,
    cell_ids: set[str],
    token_to_column: dict[int, int],
    budget: _TransferBudget,
) -> tuple[list[dict], list[dict], dict]:
    """Fetch one shard's footer and selected row groups once, then parse selected cells.

    Args:
        shard (str): Repository-relative shard path.
        row_groups (list[int]): Selected row-group positions within the shard.
        size (int): Shard size from the pinned index.
        planned (int): Read-size estimate reserved before any read.
        revision (str): Pinned dataset revision.
        cell_ids (set[str]): Selected cell identifiers.
        token_to_column (dict[int, int]): Registered gene tokens mapped to column positions.
        budget (_TransferBudget): Shared transfer counter and cap.

    Returns:
        tuple[list[dict], list[dict], dict]: Parsed cells per row group, row-group
        accounting, and shard transfer accounting.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    budget.reserve(planned, shard)
    try:
        source = _range_source(shard, revision, size)
        probe = min(size, _FOOTER_PROBE)
        tail = source.fetch(size - probe, size, budget)
        footer_bytes = len(tail)
        footer = int.from_bytes(tail[-8:-4], "little") + 8
        if tail[-4:] != b"PAR1" or footer > size:
            raise ValueError(f"{shard} does not end with a Parquet footer.")
        if footer > probe:
            prefix = source.fetch(size - footer, size - probe, budget)
            footer_bytes += len(prefix)
            tail = prefix + tail
        ranges = {size - len(tail): tail}
        metadata = pq.read_metadata(pa.BufferReader(tail))
        names = [metadata.schema.column(i).path for i in range(metadata.num_columns)]
        spans = []
        for index in row_groups:
            start, stop = _chunk_span(metadata.row_group(index), names, SHARD_COLUMNS)
            if spans and start <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], stop)
            else:
                spans.append([start, stop])
        for start, stop in spans:
            ranges[start] = source.fetch(start, stop, budget)
        parquet = pq.ParquetFile(_SparseFile(size, ranges), metadata=metadata)
        parsed, records = [], []
        for index in row_groups:
            group = metadata.row_group(index)
            cells, selected = _parse_cells(
                parquet.read_row_group(index, columns=SHARD_COLUMNS), cell_ids, token_to_column
            )
            parsed.append(cells)
            records.append(
                {
                    "shard": shard,
                    "row_group": index,
                    "rows": group.num_rows,
                    "uncompressed_bytes": group.total_byte_size,
                    "compressed_bytes": sum(
                        group.column(i).total_compressed_size for i in range(group.num_columns)
                    ),
                    "selected": selected,
                }
            )
    except BaseException:
        budget.abort()
        raise
    finally:
        budget.release(planned)
    range_bytes = sum(stop - start for start, stop in spans)
    transfer = {
        "shard": shard,
        "footer_bytes": footer_bytes,
        "range_bytes": range_bytes,
        "range_requests": len(spans),
        "successful_fetched_bytes": footer_bytes + range_bytes,
    }
    return parsed, records, transfer


def _ordered_window(pool, function, tasks: list, *, window: int, on_error):
    """Yield results in task order while keeping at most ``window`` tasks in flight.

    Args:
        pool (ThreadPoolExecutor): Executor running the tasks.
        function (Callable): Work applied to each task.
        tasks (list): Ordered tasks.
        window (int): Maximum submitted but unconsumed tasks, bounding held results.
        on_error (Callable[[], None]): Called before re-raising so queued work stops.

    Yields:
        object: Each task's result in order.
    """
    pending = deque()
    iterator = iter(tasks)
    try:
        for task in iterator:
            pending.append(pool.submit(function, task))
            if len(pending) >= window:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    except BaseException:
        on_error()
        for future in pending:
            future.cancel()
        raise


@validate_arguments
def extract_cell_subset(
    index: pl.DataFrame,
    selection: pl.DataFrame,
    gene_metadata: pl.DataFrame,
    output_dir: str | Path,
    *,
    revision: str = TAHOE_REVISION,
    workers: PositiveInt,
    byte_cap: PositiveInt,
    expected_leading_token: NonNegativeInt | None = None,
) -> dict:
    """Fetch selected row groups per shard with planned-read and returned-body limits.

    Each shard is resolved once, its footer is read with one tail request, and its selected
    row groups are fetched as coalesced byte ranges of the needed column chunks. Counted
    bodies include footer reads but exclude traffic hidden by the HTTP helper's retries
    or interrupted responses. This is not a complete network meter or a strict wire-byte
    cap. The preflight estimate uses shard and uncompressed row-group sizes.

    Args:
        index (pl.DataFrame): Shard index from ``index_expression_shards``.
        selection (pl.DataFrame): Selected cells with ``BARCODE_SUB_LIB_ID`` and ``sample``.
        gene_metadata (pl.DataFrame): Registered gene table with ``token_id`` and ``ensembl_id``.
        output_dir (str | Path): New directory receiving ``cells.parquet`` and provenance.
        revision (str): Pinned dataset revision.
        workers (int): Concurrent shards; each shard is read by one worker.
        byte_cap (int): Limit for the preflight estimate and returned response bodies.
        expected_leading_token (int | None): Required marker token, or any constant token.

    Returns:
        dict: Provenance with read estimates, partial byte accounting, and shard digests.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty extraction directory: {output_dir}")
    cell_ids = set(selection["BARCODE_SUB_LIB_ID"].to_list())
    if len(cell_ids) != len(selection) or selection["BARCODE_SUB_LIB_ID"].null_count():
        raise ValueError("Selected cell identifiers must be unique and present.")
    samples = sorted(set(selection["sample"].to_list()))
    chosen = index.filter(
        pl.any_horizontal(
            [(pl.col("sample_min") <= s) & (pl.col("sample_max") >= s) for s in samples]
        )
    ).sort("shard", "row_group")
    planned_bytes = int(chosen["bytes"].sum())
    shards = (
        chosen.group_by("shard", maintain_order=True)
        .agg(
            pl.col("row_group"),
            pl.col("bytes").sum().alias("uncompressed"),
            pl.col("shard_bytes").first(),
            pl.col("shard_sha256").first(),
        )
        .with_columns(
            pl.min_horizontal(pl.col("shard_bytes"), pl.col("uncompressed") + _FOOTER_PROBE).alias(
                "planned"
            )
        )
        .sort("shard")
    )
    planned_transfer = int(shards["planned"].sum())
    if planned_transfer > byte_cap:
        raise ValueError(
            f"Planned read estimate {planned_transfer} exceeds the cap {byte_cap}; "
            "investigate another selective route."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    genes = gene_metadata.sort("token_id")
    token_to_column = {
        int(token): column for column, token in enumerate(genes["token_id"].to_list())
    }
    schema = pa.schema(
        [
            ("BARCODE_SUB_LIB_ID", pa.string()),
            ("plate", pa.string()),
            ("sample", pa.string()),
            ("cell_line", pa.string()),
            ("drug", pa.string()),
            ("gene_columns", pa.list_(pa.int32())),
            ("counts", pa.list_(pa.int32())),
            ("library_size", pa.int64()),
            ("detected_genes", pa.int32()),
        ]
    )
    expected = {
        row["BARCODE_SUB_LIB_ID"]: row
        for row in selection.select(
            [
                c
                for c in ("BARCODE_SUB_LIB_ID", "plate", "sample", "cell_line")
                if c in selection.columns
            ]
        ).to_dicts()
    }
    budget = _TransferBudget(byte_cap)
    started = time.perf_counter()
    accounting, transfers, seen = [], [], set()
    leading_tokens, leading_values = set(), []
    written = 0
    tasks = list(shards.select("shard", "row_group", "shard_bytes", "planned").iter_rows())
    with (
        pq.ParquetWriter(output_dir / "cells.parquet", schema) as writer,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        results = _ordered_window(
            pool,
            lambda task: _parse_shard(
                task[0], task[1], task[2], task[3], revision, cell_ids, token_to_column, budget
            ),
            tasks,
            window=2 * workers,
            on_error=budget.abort,
        )
        for groups, records, transfer in results:
            accounting.extend(records)
            transfers.append(transfer)
            for parsed in groups:
                if not parsed["cell"]:
                    continue
                for cell, plate, sample, line in zip(
                    parsed["cell"],
                    parsed["plate"],
                    parsed["sample"],
                    parsed["cell_line"],
                    strict=True,
                ):
                    if cell in seen:
                        raise ValueError(f"Cell {cell} appears in more than one source row.")
                    seen.add(cell)
                    observed = {"plate": plate, "sample": sample, "cell_line": line}
                    if any(
                        expected[cell][k] != v for k, v in observed.items() if k in expected[cell]
                    ):
                        raise ValueError(f"Source identifiers for {cell} differ from selection.")
                leading_tokens.update(parsed["leading_token"])
                leading_values.extend(parsed["leading_value"])
                libraries = [int(counts.sum(dtype=np.int64)) for counts in parsed["counts"]]
                writer.write_table(
                    pa.table(
                        {
                            "BARCODE_SUB_LIB_ID": parsed["cell"],
                            "plate": parsed["plate"],
                            "sample": parsed["sample"],
                            "cell_line": parsed["cell_line"],
                            "drug": parsed["drug"],
                            "gene_columns": parsed["columns"],
                            "counts": parsed["counts"],
                            "library_size": libraries,
                            "detected_genes": [len(c) for c in parsed["columns"]],
                        },
                        schema=schema,
                    )
                )
                written += len(parsed["cell"])
    if written != len(cell_ids) or seen != cell_ids:
        raise ValueError(f"Extracted {written} cells but {len(cell_ids)} were selected.")
    if len(leading_tokens) != 1 or (
        expected_leading_token is not None and leading_tokens != {expected_leading_token}
    ):
        raise ValueError(f"Leading marker tokens were not constant: {sorted(leading_tokens)}.")
    if any(token in token_to_column for token in leading_tokens):
        raise ValueError("The leading marker token collides with a registered gene token.")
    compressed = int(sum(record["compressed_bytes"] for record in accounting))
    provenance = {
        "repository": TAHOE_REPO,
        "revision": revision,
        "route": "one resolver call and coalesced HTTP range reads per plate/sample-sorted shard",
        "selected_samples": samples,
        "selected_cells": len(cell_ids),
        "extracted_cells": written,
        "row_groups_read": len(accounting),
        "rows_scanned": int(sum(record["rows"] for record in accounting)),
        "planned_row_group_bytes": planned_bytes,
        "planned_read_estimate_bytes": planned_transfer,
        "logical_uncompressed_row_group_bytes": planned_bytes,
        "compressed_column_chunk_bytes": compressed,
        # Kept for older readers: the compressed column-chunk total, not wire bytes.
        "compressed_bytes_read": compressed,
        "returned_response_body_bytes": budget.fetched,
        "returned_range_calls": budget.requests,
        "fetched_bytes_measured": None,
        "transfer_measurement_complete": False,
        "transfer_accounting": (
            "returned_response_body_bytes counts bodies returned by the HTTP helper, "
            "including footer probes. Internal retry and interrupted-response traffic "
            "is not measured, so total fetched bytes and strict transfer-cap compliance "
            "are unknown. Compressed and uncompressed column sizes are metadata totals."
        ),
        "byte_cap": byte_cap,
        "leading_token": sorted(leading_tokens)[0],
        "leading_value_min": float(min(leading_values)),
        "leading_value_max": float(max(leading_values)),
        "gene_columns": "positions in gene_metadata sorted by token_id; the marker is excluded",
        "shards": shards.select("shard", "shard_bytes", "shard_sha256").to_dicts(),
        "shard_transfers": transfers,
        "seconds": time.perf_counter() - started,
    }
    (output_dir / "row_groups.json").write_text(json.dumps(accounting, indent=1) + "\n")
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


class ExtensionExtractionSettings(StrictModel):
    """Declare the bounded selective transfer and local partitioning resources."""

    workers: PositiveInt
    byte_cap: PositiveInt
    partition_batch_size: PositiveInt
    expected_leading_token: NonNegativeInt | None


def _write_json(path: Path, value: dict) -> None:
    """Write one structured artifact without implicit source access.

    Args:
        path (Path): Output JSON path.
        value (dict): JSON-serializable resolved metadata.

    Returns:
        None: Save the metadata.
    """
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


@validate_arguments
def partition_extracted_cells(
    extraction: Path,
    selection: pl.DataFrame,
    output: Path,
    batch_size: PositiveInt,
) -> dict:
    """Separate outer rows by frozen identity without computing expression summaries.

    Args:
        extraction (Path): One-pass extraction containing exactly the frozen selected cells.
        selection (pl.DataFrame): Unique cell IDs with train, validation, outer or control roles.
        output (Path): New directory receiving development and sealed_outer subdirectories.
        batch_size (int): Maximum rows per streaming partition batch.

    Returns:
        dict: Row counts and hashes of disjoint physical output files.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    required = {"BARCODE_SUB_LIB_ID", "split"}
    if not required.issubset(selection.columns) or selection[
        "BARCODE_SUB_LIB_ID"
    ].n_unique() != len(selection):
        raise ValueError("Sealing requires unique frozen cell IDs and explicit roles.")
    if selection.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("Sealing metadata must not contain missing identifiers or roles.")
    if set(selection["split"]) != {"train", "validation", "outer", "control"}:
        raise ValueError("Sealing requires all four frozen cohort roles.")
    if output.exists():
        raise FileExistsError(output)
    roles = dict(selection.select("BARCODE_SUB_LIB_ID", "split").iter_rows())
    output.mkdir(parents=True)
    for name in ("development", "sealed_outer"):
        (output / name).mkdir()
    parquet = pq.ParquetFile(extraction)
    seen: set[str] = set()
    counts = {"development": 0, "sealed_outer": 0}
    paths = {name: output / name / "cells.parquet" for name in counts}
    with (
        pq.ParquetWriter(paths["development"], parquet.schema_arrow) as development,
        pq.ParquetWriter(paths["sealed_outer"], parquet.schema_arrow) as outer,
    ):
        for batch in parquet.iter_batches(batch_size=batch_size):
            table = pa.Table.from_batches([batch])
            ids = table.column("BARCODE_SUB_LIB_ID").to_pylist()
            if any(identity not in roles or identity in seen for identity in ids) or len(
                set(ids)
            ) != len(ids):
                raise ValueError("Source extraction contains unknown or repeated cell IDs.")
            seen.update(ids)
            held = np.asarray([roles[identity] == "outer" for identity in ids])
            for name, writer, mask in (
                ("development", development, ~held),
                ("sealed_outer", outer, held),
            ):
                if mask.any():
                    writer.write_table(table.filter(pa.array(mask)))
                    counts[name] += int(mask.sum())
    if seen != set(roles):
        raise ValueError("Source extraction omitted frozen selected cells.")
    result = {
        "schema_version": "sealed_expression_partition_1",
        "counts": counts,
        "sha256": {name: compute_file_sha256(path) for name, path in paths.items()},
        "outer_status": "sealed_not_released_for_preparation_or_scoring",
        "expression_statistics_computed": False,
    }
    _write_json(output / "partition_manifest.json", result)
    return result


@validate_arguments
def extract_frozen_extension(
    cohort: Path,
    shard_index: Path,
    gene_metadata: Path,
    output: Path,
    settings: ExtensionExtractionSettings,
) -> dict:
    """Range-read one frozen cohort once, then isolate and seal its outer responses.

    Args:
        cohort (Path): Frozen metadata directory with exact cell indices.
        shard_index (Path): Local pinned Tahoe row-group index.
        gene_metadata (Path): Registered token-to-gene table.
        output (Path): New extraction destination; never an existing derived registration.
        settings (ExtensionExtractionSettings): Explicit source-transfer and partition limits.

    Returns:
        dict: Source provenance and separate development/outer file identities.
    """

    frozen = verify_frozen_extension(cohort)
    if output.exists():
        raise FileExistsError(output)
    for name, path in (
        ("shard_index.parquet", shard_index),
        ("gene_metadata.parquet", gene_metadata),
    ):
        if compute_file_sha256(path) != frozen["source_file_sha256"][name]:
            raise ValueError(f"Pinned source metadata checksum mismatch: {name}")
    index = pl.read_parquet(shard_index)
    genes = pl.read_parquet(gene_metadata)
    selected = pl.read_parquet(cohort / "selected_cells.parquet")
    output.mkdir(parents=True)
    combined = output / "temporary_combined"
    provenance = extract_cell_subset(
        index,
        selected,
        genes,
        combined,
        revision=frozen["source_revision"],
        workers=settings.workers,
        byte_cap=settings.byte_cap,
        expected_leading_token=settings.expected_leading_token,
    )
    partition = partition_extracted_cells(
        combined / "cells.parquet",
        selected.select("BARCODE_SUB_LIB_ID", "split"),
        output / "partitioned",
        settings.partition_batch_size,
    )
    for name in ("development", "sealed_outer"):
        destination = output / name
        (output / "partitioned" / name).rename(destination)
        shutil.copy2(combined / "row_groups.json", destination / "row_groups.json")
        _write_json(
            destination / "provenance.json",
            {
                **provenance,
                "partition": name,
                "selected_cells": partition["counts"][name],
                "extracted_cells": partition["counts"][name],
                "shared_one_pass_transfer_accounting": True,
                "cohort_manifest_sha256": compute_file_sha256(cohort / "cohort.json"),
                "parent_extraction_sha256": compute_file_sha256(combined / "cells.parquet"),
                "outer_status": partition["outer_status"] if name == "sealed_outer" else "excluded",
            },
        )
    (output / "partitioned" / "partition_manifest.json").rename(output / "partition_manifest.json")
    (output / "partitioned").rmdir()
    _write_json(output / "source_provenance.json", provenance)
    combined.joinpath("cells.parquet").unlink()
    shutil.rmtree(combined)
    summary = {
        "settings": settings.model_dump(mode="json"),
        "cohort_manifest_sha256": compute_file_sha256(cohort / "cohort.json"),
        "shard_index_sha256": compute_file_sha256(shard_index),
        "gene_metadata_sha256": compute_file_sha256(gene_metadata),
        "partition": partition,
        "source_provenance": provenance,
        "outer_released": False,
    }
    _write_json(output / "extraction_manifest.json", summary)
    return summary


class DevelopmentExtractionSettings(StrictModel):
    """Bound the selective source transfer for the frozen development cells."""

    workers: PositiveInt
    byte_cap: PositiveInt
    expected_leading_token: NonNegativeInt | None


class DataPreparationSettings(StrictModel):
    """Declare portable source locations and both fixed extraction designs."""

    registry: str
    data_root: str
    datasets: list[str]
    shard_index: str
    development_cohort: str
    additional_cohort: str
    development_output: str
    additional_output: str
    development: DevelopmentExtractionSettings
    additional: ExtensionExtractionSettings


def _path(base: Path, value: str) -> Path:
    """Resolve a configured location beside its YAML file.

    Args:
        base (Path): Configuration directory.
        value (str): Absolute path or configuration-relative location.

    Returns:
        Path: Absolute expanded location.
    """
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _verify_digest(path: Path, expected: str) -> None:
    """Verify one frozen source identity before interpreting its contents.

    Args:
        path (Path): Existing frozen metadata or registered source file.
        expected (str): Recorded SHA-256 identity.

    Returns:
        None: Raise for a missing file or a changed source.
    """
    if compute_file_sha256(path) != expected:
        raise ValueError(f"Frozen source checksum mismatch: {path}")


def _frozen_cohort(directory: Path, shard_index: Path) -> dict:
    """Verify every selected-cell and split payload against its frozen manifest.

    Args:
        directory (Path): Metadata-only cohort directory.
        shard_index (Path): Saved index of pinned expression-shard row groups.

    Returns:
        dict: Verified manifest with fixed memberships and source identities.
    """
    manifest = json.loads((directory / "cohort.json").read_text())
    hashes = manifest["artifact_sha256"]
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("A frozen cohort must identify its metadata payloads.")
    if manifest["source_revision"] != TAHOE_REVISION:
        raise ValueError("The frozen cohort does not use the published Tahoe revision.")
    for name, expected in hashes.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Frozen metadata payloads must stay inside the cohort directory.")
        _verify_digest(directory / relative, expected)
    _verify_digest(shard_index, manifest["source_file_sha256"]["shard_index.parquet"])
    return manifest


def _check_sources(registry: Path, data_root: Path, datasets: list[str]) -> dict:
    """Report missing sources and verify every source that is already present.

    Args:
        registry (Path): Filtered source registry for the release.
        data_root (Path): Root containing source paths from that registry.
        datasets (list[str]): Explicit dataset identifiers to inspect.

    Returns:
        dict: Verified and missing sources with no network requests or writes.
    """
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Source datasets must be a nonempty list of unique identifiers.")
    verified, missing = {}, {}
    for dataset in datasets:
        records = load_dataset_metadata(dataset, manifest_path=registry)["files"]
        for source in records:
            path = (data_root / source["path"]).resolve()
            if not path.is_relative_to(data_root):
                raise ValueError("Registered source paths must remain inside the data root.")
            identity = f"{dataset}/{source['name']}"
            if path.is_file():
                _verify_digest(path, source["sha256"])
                verified[identity] = str(path)
            else:
                missing[identity] = str(path)
    return {"verified": verified, "missing": missing}


def _extract_development(
    cohort: Path,
    frozen: dict,
    index: Path,
    genes: Path,
    output: Path,
    settings: DevelopmentExtractionSettings,
) -> dict:
    """Extract frozen development cells and publish only complete validated files.

    Args:
        cohort (Path): Verified selected-cell metadata directory.
        frozen (dict): Verified cohort manifest.
        index (Path): Verified expression-shard row-group index.
        genes (Path): Verified token-to-gene metadata.
        output (Path): Source directory that may already contain downloaded metadata.
        settings (DevelopmentExtractionSettings): Explicit transfer resource limits.

    Returns:
        dict: Resolved extraction settings and source/output identities.
    """
    names = ("cells.parquet", "provenance.json", "row_groups.json", "extraction_manifest.json")
    if any((output / name).exists() for name in names):
        raise FileExistsError(f"Development extraction already exists in {output}.")
    _verify_digest(genes, frozen["source_file_sha256"]["gene_metadata.parquet"])
    selection_path = cohort / "selected_cells.parquet"
    if selection_path.name not in frozen["artifact_sha256"]:
        raise ValueError("The selected-cell table must be hashed by the frozen manifest.")
    selection = pl.read_parquet(selection_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tahoe-extraction-", dir=output.parent) as temporary:
        staging = Path(temporary) / "complete"
        provenance = extract_cell_subset(
            pl.read_parquet(index),
            selection,
            pl.read_parquet(genes),
            staging,
            revision=frozen["source_revision"],
            workers=settings.workers,
            byte_cap=settings.byte_cap,
            expected_leading_token=settings.expected_leading_token,
        )
        result = {
            "schema_version": "frozen_development_extraction_1",
            "settings": settings.model_dump(mode="json"),
            "selected_cells_sha256": compute_file_sha256(selection_path),
            "frozen_manifest_sha256": compute_file_sha256(cohort / "cohort.json"),
            "shard_index_sha256": compute_file_sha256(index),
            "gene_metadata_sha256": compute_file_sha256(genes),
            "cells_sha256": compute_file_sha256(staging / "cells.parquet"),
            "source_provenance": provenance,
        }
        (staging / "extraction_manifest.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        output.mkdir(parents=True, exist_ok=True)
        for name in names:
            if (output / name).exists():
                raise FileExistsError(output / name)
        for name in names:
            (staging / name).rename(output / name)
    return result


def run(
    configuration: Path,
    stage: Literal["check", "download", "development", "additional", "extract"],
) -> dict:
    """Check prerequisites, download metadata or extract the frozen source cells.

    Args:
        configuration (Path): Explicit data-preparation YAML file.
        stage (str): Read-only check, metadata download, or one or both cell extractions.

    Returns:
        dict: Checked metadata, downloaded paths or complete extraction summaries.
    """
    if stage not in {"check", "download", "development", "additional", "extract"}:
        raise ValueError(f"Unsupported data-preparation stage: {stage}")
    configuration = configuration.resolve()
    settings = DataPreparationSettings.model_validate(
        read_experiment_configuration(configuration, "data_preparation")
    )
    base = configuration.parent
    registry = _path(base, settings.registry)
    data_root = _path(base, settings.data_root)
    index = _path(base, settings.shard_index)
    development = _path(base, settings.development_cohort)
    additional = _path(base, settings.additional_cohort)
    original = _frozen_cohort(development, index)
    fresh = _frozen_cohort(additional, index)
    if original["source_file_sha256"] != fresh["source_file_sha256"]:
        raise ValueError("Both frozen cohorts must share identical source metadata.")
    if stage == "check":
        sources = _check_sources(registry, data_root, settings.datasets)
        return {
            "frozen_metadata_verified": True,
            "ready_for_extraction": not sources["missing"],
            **sources,
        }
    if stage == "download":
        _check_sources(registry, data_root, settings.datasets)
        return {
            dataset: {
                name: str(path)
                for name, path in load_dataset_files(
                    dataset, data_dir=data_root, manifest_path=registry, download=True
                ).items()
            }
            for dataset in settings.datasets
        }
    paths = load_dataset_files(
        "tahoe_100m", data_dir=data_root, manifest_path=registry, download=False
    )
    genes = paths["gene_metadata"]
    _verify_digest(genes, original["source_file_sha256"]["gene_metadata.parquet"])
    original_output = _path(base, settings.development_output)
    fresh_output = _path(base, settings.additional_output)
    if stage in {"development", "extract"} and any(
        (original_output / name).exists()
        for name in (
            "cells.parquet",
            "provenance.json",
            "row_groups.json",
            "extraction_manifest.json",
        )
    ):
        raise FileExistsError(original_output)
    if stage in {"additional", "extract"} and fresh_output.exists():
        raise FileExistsError(fresh_output)
    result = {}
    if stage in {"development", "extract"}:
        result["development"] = _extract_development(
            development, original, index, genes, original_output, settings.development
        )
    if stage in {"additional", "extract"}:
        result["additional"] = extract_frozen_extension(
            additional, index, genes, fresh_output, settings.additional
        )
    return result


def main(argv: list[str] | None = None) -> None:
    """Parse the source-preparation stage before importing extraction dependencies.

    Args:
        argv (list[str] | None): Explicit arguments or the process command line.

    Returns:
        None: Print verified prerequisite status or saved extraction metadata.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="check",
        choices=("check", "download", "development", "additional", "extract"),
        help="Check local metadata, download metadata, or extract the frozen cell sets.",
    )
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "data_preparation.yaml")
    arguments = parser.parse_args(argv)

    print(json.dumps(run(arguments.config, arguments.stage), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
