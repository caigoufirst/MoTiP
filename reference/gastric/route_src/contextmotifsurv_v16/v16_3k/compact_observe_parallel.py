"""Disjoint complete-window observation shards; same numeric contract and records.

Workers may only enter a complete graph. Modulo addresses windows, never nodes,
edges, states or motif types. Existing committed observation shards are reused.
The ordinary compact aggregator checks every receipt and performs all loci.
"""
import fcntl
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import common as c
from .compact import _table, iter_numeric_window


def observe_shard(db, out, shard_index, shard_count):
    if not 0 <= shard_index < shard_count:
        raise ValueError("Invalid window shard")
    out = Path(out)
    obs_dir = out / 'observations'
    obs_dir.mkdir(parents=True, exist_ok=True)
    lock = (out / f'observation_shard_{shard_index}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True, timeout=120)
    conn.row_factory = sqlite3.Row
    windows = [dict(r) for r in conn.execute('SELECT window_id,i,j,status FROM windows ORDER BY i,j')]
    contract = json.loads(conn.execute("SELECT value FROM graph_metadata WHERE key='contract'").fetchone()[0])
    if len(windows) != contract['expected_windows'] or any(w['status'] != 'complete' for w in windows):
        raise ValueError('Graph must be fully committed before any observation shard')
    if not conn.execute("SELECT 1 FROM graph_metadata WHERE key='graph_complete'").fetchone():
        raise ValueError('Missing graph completion receipt')
    own_windows = 0
    observations = 0
    for ordinal, window in enumerate(windows):
        if ordinal % shard_count != shard_index:
            continue
        destination = obs_dir / f'w{ordinal:07d}.parquet'
        receipt = destination.with_suffix('.json')
        if receipt.exists() and destination.exists():
            record = c.read_json(receipt)
            if record['window_ordinal'] != ordinal or record['window_id'] != window['window_id']:
                raise AssertionError('Observation receipt has a different window')
        else:
            nodes = dict(conn.execute('SELECT r.region_id,r.state FROM window_nodes n JOIN regions r USING(region_id) WHERE window_id=? AND n.area_px>0', (window['window_id'],)))
            relations = {(a,b): relation for a,b,relation in conn.execute('SELECT a,b,relation FROM edges WHERE window_id=?', (window['window_id'],))}
            pending = destination.with_suffix('.pending.parquet')
            writer = None
            count = 0
            type_counts, view_counts = Counter(), Counter()
            try:
                for array in iter_numeric_window(nodes, relations, ordinal):
                    table = _table(array)
                    if writer is None:
                        writer = pq.ParquetWriter(pending, table.schema, compression='zstd', compression_level=3)
                    writer.write_table(table, row_group_size=65536)
                    count += len(array)
                    values, numbers = np.unique(array[:, 5], return_counts=True)
                    type_counts.update(dict(zip(map(int, values), map(int, numbers))))
                    values, numbers = np.unique(array[:, 3], return_counts=True)
                    view_counts.update(dict(zip(map(int, values), map(int, numbers))))
                if writer is None:
                    pq.write_table(_table(np.empty((0,8), np.int64)), pending, compression='zstd')
                else:
                    writer.close()
                    writer = None
                pending.replace(destination)
                record = {'window_id':window['window_id'], 'window_ordinal':ordinal, 'observations':count,
                          'type_counts':dict(type_counts), 'view_counts':dict(view_counts)}
                c.write_json(receipt, record)
            finally:
                if writer is not None:
                    writer.close()
        own_windows += 1
        observations += record['observations']
        c.write_json(out / f'observation_progress_shard{shard_index}.json',
                     {'stage':'numeric_observations', 'shard_index':shard_index, 'shard_count':shard_count,
                      'completed_windows_this_shard':own_windows, 'total_windows':len(windows),
                      'observations_this_shard':observations, 'UTC':c.now()})
    conn.close()
    result = {'status':'observation_shard_complete', 'shard_index':shard_index, 'shard_count':shard_count,
              'windows':own_windows, 'observations':observations, 'loci':'not_measured_by_this_entry', 'UTC':c.now()}
    c.write_json(out / f'observation_shard{shard_index}_complete.json', result)
    return result
