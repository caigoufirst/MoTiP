"""Lossless versioned graph-witness bytes; compatible with historical TEXT.

Only the UTF-8 storage encoding changes. Original JSON bytes, relation fields,
segments, exact endpoints, ties, bridge attributes and unknown values survive
round-trip byte-for-byte. No scientific field is inferred or omitted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import time
import zlib

from . import common as c

MAGIC = b"KJW\x01"
DICTIONARY = (
    b'{"segments_px":[],"endpoints_px":[],"tie":false,"tie_rule":"lexicographic (ax,ay,bx,by), endpoint a is lesser region_id",'
    b'"point_touch":false,"window_truncated_witness":false,"bridge":{'
    b'"length_um":0.0,"length_px":0.0,"D_complement_length_um":0.0,"D_complement_length_px":0.0,'
    b'"third_region_length_um":0.0,"third_region_length_px":0.0,"region_lengths_um":{},"region_lengths_px":{},'
    b'"state_lengths_um":{},"state_lengths_px":{},"known_D_gap":false,"QC":null,"missing":null,'
    b'"unknown":null,"not_measured":null,"source_status":"not_available","interpretation":"representative bridge only",'
    b'"third_region_states":{},"QC_length_px":null,"missing_data_length_px":null,'
    b'"source_attribution_status":"not_computed; D complement is not classified as QC or missing","applies_to":"representative_bridge_only"}}'
)
CODEC = "v16_3k_json_utf8_zlib_fixed_dictionary_v1"


def witness_bytes(value):
    if isinstance(value, str):
        return value.encode("utf-8")
    raw = bytes(value)
    if raw.startswith(MAGIC):
        decoder = zlib.decompressobj(zdict=DICTIONARY)
        result = decoder.decompress(raw[len(MAGIC):]) + decoder.flush()
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Truncated or trailing bytes in compressed graph witness")
        return result
    # Legacy callers may supply UTF-8 bytes instead of a SQLite TEXT string.
    if raw.startswith((b"{", b"[")):
        raw.decode("utf-8")
        return raw
    raise ValueError("Unknown graph witness encoding")


def encode_witness(value):
    raw = witness_bytes(value)
    encoder = zlib.compressobj(level=3, wbits=zlib.MAX_WBITS, zdict=DICTIONARY)
    return MAGIC + encoder.compress(raw) + encoder.flush()


def loads_witness(value):
    return json.loads(witness_bytes(value))


def _ident(name):
    return '"' + name.replace('"', '""') + '"'


def _field_bytes(value):
    if value is None:
        return b"n"
    if isinstance(value, int):
        return b"i" + str(value).encode()
    if isinstance(value, float):
        return b"f" + struct.pack("<d", value)
    if isinstance(value, str):
        return b"s" + value.encode("utf-8")
    return b"b" + bytes(value)


def _logical_digest(conn, table, columns, digest):
    count = 0
    for row in conn.execute("SELECT " + ",".join(map(_ident, columns)) + " FROM " + _ident(table) + " ORDER BY rowid"):
        for name, value in zip(columns, row):
            raw = b"s" + witness_bytes(value) if table == "edges" and name == "witness_json" else _field_bytes(value)
            digest.update(struct.pack("<Q", len(raw))); digest.update(raw)
        count += 1
    return count


def _completed_graph(conn):
    if conn.execute("SELECT 1 FROM graph_metadata WHERE key='graph_complete'").fetchone() is None:
        raise ValueError("Offline witness migration requires graph_complete")
    if conn.execute("SELECT COUNT(*) FROM windows WHERE status!='complete'").fetchone()[0]:
        raise ValueError("Offline witness migration refuses incomplete windows")
    if conn.execute("SELECT COUNT(*) FROM edges e LEFT JOIN windows w USING(window_id) WHERE w.window_id IS NULL OR w.status!='complete'").fetchone()[0]:
        raise ValueError("An edge lacks a complete source window")


def migrate_completed_graph(source_path, destination_path, max_output_bytes=None, resume=False, commit_rows=100000):
    """Write a separate verified compact copy; never mutate/publish the source.

    Root scheduling must ensure source writers have finished before calling.
    A SQLite read transaction captures a consistent source; data_version is
    checked after copy to refuse a source changed by any concurrent writer.
    Publishing/replacing a production path is deliberately a separate root
    controller action after checking this concrete verification receipt.
    """
    source_path, destination_path = Path(source_path), Path(destination_path)
    if (destination_path.parent / "witness_migration_not_started_hold.json").exists():
        raise RuntimeError("New witness migration held by root scope steering; existing source/pending retained")
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Migration destination must differ from source")
    if destination_path.exists():
        raise FileExistsError(destination_path)
    pending = destination_path.with_name(destination_path.name + ".pending")
    if pending.exists() and not resume:
        raise FileExistsError(pending)
    if commit_rows < 1:
        raise ValueError("Positive transaction row count required")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    source = sqlite3.connect(source_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=120)
    source.execute("PRAGMA query_only=ON")
    version = source.execute("PRAGMA data_version").fetchone()[0]
    source.execute("BEGIN")
    try:
        _completed_graph(source)
    except BaseException:
        source.close()
        raise
    target = sqlite3.connect(str(pending), timeout=120)
    target.execute("PRAGMA journal_mode=DELETE")
    target.execute("PRAGMA synchronous=FULL")
    target.execute("PRAGMA temp_store=FILE")
    schema = list(source.execute("SELECT type,name,tbl_name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type,name"))
    # K graph tables use ordinary rowid storage; preserving rowid preserves all
    # internal ordering too. Refuse unreviewed DDL rather than silently change it.
    tables = [(name, sql) for kind, name, _, sql in schema if kind == "table"]
    receipts = {}
    try:
        target_schema = dict(target.execute("SELECT name,sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"))
        for name, sql in tables:
            if "WITHOUT ROWID" in sql.upper():
                raise ValueError("Unreviewed WITHOUT ROWID table in graph migration")
            if name in target_schema:
                if target_schema[name] != sql:
                    raise ValueError("Resumed pending schema differs from source: " + name)
            else:
                target.execute(sql)
        for table, _ in tables:
            columns = [row[1] for row in source.execute("PRAGMA table_info(" + _ident(table) + ")")]
            select = "SELECT rowid," + ",".join(map(_ident, columns)) + " FROM " + _ident(table) + " ORDER BY rowid"
            insert = "INSERT INTO " + _ident(table) + "(rowid," + ",".join(map(_ident, columns)) + ") VALUES(" + ",".join("?" for _ in range(len(columns) + 1)) + ")"
            cursor = source.execute(select)
            witness_column = columns.index("witness_json") + 1 if table == "edges" else None
            before = hashlib.sha256()
            n = raw_bytes = encoded_bytes = resumed_rows = 0
            # Verify each committed destination row against the corresponding
            # source rowid prefix before resuming. A hot journal is recovered
            # by SQLite opening the writable private pending connection.
            for stored in target.execute(select):
                original = next(cursor, None)
                if original is None or original[0] != stored[0]:
                    raise AssertionError("Pending table is not the source rowid prefix: " + table)
                for name, left, right in zip(columns, original[1:], stored[1:]):
                    left_bytes = b"s" + witness_bytes(left) if table == "edges" and name == "witness_json" else _field_bytes(left)
                    right_bytes = b"s" + witness_bytes(right) if table == "edges" and name == "witness_json" else _field_bytes(right)
                    if left_bytes != right_bytes:
                        raise AssertionError("Pending logical prefix differs from source: " + table + "." + name)
                    before.update(struct.pack("<Q", len(left_bytes))); before.update(left_bytes)
                if witness_column is not None:
                    raw_bytes += len(witness_bytes(original[witness_column]))
                    encoded_bytes += len(stored[witness_column])
                n += 1
                resumed_rows += 1
            if resumed_rows:
                c.write_json(pending.with_suffix(pending.suffix + ".resume.json"), {"table": table, "verified_source_prefix_rows": resumed_rows,
                             "prefix_logical_sha256": before.hexdigest(), "all_fields_identical": True, "UTC": c.now()})
            transformed, batch_bytes, transaction_rows = [], 0, 0
            def flush():
                nonlocal transformed, batch_bytes, transaction_rows
                target.executemany(insert, transformed)
                transaction_rows += len(transformed)
                if transaction_rows >= commit_rows:
                    target.commit()
                    transaction_rows = 0
                size = target.execute("PRAGMA page_count").fetchone()[0] * target.execute("PRAGMA page_size").fetchone()[0]
                if max_output_bytes is not None and size > max_output_bytes:
                    raise RuntimeError("Declared bounded migration output exceeded; original source is untouched")
                transformed, batch_bytes = [], 0
            for row in cursor:
                values = list(row)
                for name, value in zip(columns, values[1:]):
                    raw = b"s" + witness_bytes(value) if table == "edges" and name == "witness_json" else _field_bytes(value)
                    before.update(struct.pack("<Q", len(raw))); before.update(raw)
                if witness_column is not None:
                    raw_bytes += len(witness_bytes(values[witness_column]))
                    values[witness_column] = encode_witness(values[witness_column])
                    encoded_bytes += len(values[witness_column])
                transformed.append(values)
                batch_bytes += sum(len(_field_bytes(value)) for value in values)
                n += 1
                # Bounded by payload as well as row count. One exact witness
                # is indivisible; no entire high-segment window batch is held.
                if len(transformed) >= 4096 or batch_bytes >= 4_000_000:
                    flush()
            if transformed:
                flush()
            target.commit()
            after = hashlib.sha256()
            copied = _logical_digest(target, table, columns, after)
            if copied != n or before.digest() != after.digest():
                raise AssertionError("Exact logical migration verification failed: " + table)
            receipts[table] = {"rows": n, "logical_sha256": before.hexdigest(), "verified": True,
                               "raw_witness_bytes": raw_bytes, "encoded_witness_bytes": encoded_bytes,
                               "resumed_prefix_rows_verified": resumed_rows}
            c.write_json(pending.with_suffix(pending.suffix + ".progress.json"), {"tables": receipts, "UTC": c.now()})
        for kind, name, table, sql in schema:
            if kind in ("index", "view", "trigger"):
                existing = target.execute("SELECT sql FROM sqlite_master WHERE type=? AND name=?", (kind, name)).fetchone()
                if existing is not None:
                    if existing[0] != sql:
                        raise AssertionError("Resumed SQLite object DDL differs: " + name)
                else:
                    target.execute(sql)
        target.execute("INSERT OR REPLACE INTO graph_metadata VALUES('witness_codec',?)", (json.dumps({"codec": CODEC, "magic_hex": MAGIC.hex(), "dictionary_sha256": hashlib.sha256(DICTIONARY).hexdigest(), "logical_source_verified": True}),))
        target.commit()
        if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise AssertionError("Migrated graph failed SQLite integrity_check")
        source.commit()
        if source.execute("PRAGMA data_version").fetchone()[0] != version:
            raise RuntimeError("Source graph changed during offline copy; destination is not published")
        target.close(); source.close()
        pending.replace(destination_path)
        result = {"status": "complete", "codec": CODEC, "source": str(source_path), "destination": str(destination_path),
                  "source_untouched": True, "logical_graph_fields_identical": True, "all_witness_json_bytes_identical": True,
                  "tables": receipts, "destination_bytes": destination_path.stat().st_size,
                  "resumed": bool(resume), "transaction_rows": commit_rows,
                  "wall_seconds": time.monotonic() - started, "UTC": c.now()}
        c.write_json(destination_path.with_suffix(destination_path.suffix + ".migration.json"), result)
        return result
    except BaseException as exc:
        target.close(); source.close()
        c.write_json(pending.with_suffix(pending.suffix + ".failed.json"), {"status": "failed", "error": repr(exc), "source_untouched": True, "UTC": c.now()})
        raise
