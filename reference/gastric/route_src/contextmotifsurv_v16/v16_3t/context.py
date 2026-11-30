"""Frozen task inputs and direct PackedD/patch-S lookup, with no O dependency."""
from dataclasses import dataclass
from pathlib import Path
import json
import os
import hashlib

from .budget import StorageBudget, NS, atomic_json

SOURCE_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path('/data01/yixuandai/project/routes/contextmotifsurv_v1_6')
DICTIONARY = 'v16_2i_full_P356_seed011'
ASSIGNMENT = 'patch_to_frozen_seed11_prototype_probe_v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class TaskContext:
    task: dict
    data_root: Path = DATA_ROOT
    source_root: Path = SOURCE_ROOT

    def __post_init__(self):
        object.__setattr__(self, 'data_root', Path(self.data_root).resolve())
        object.__setattr__(self, 'source_root', Path(self.source_root).resolve())
        if self.task['kind'] != 'baseline' or self.task['dictionary_id'] != DICTIONARY or self.task['assignment_contract_id'] != ASSIGNMENT:
            raise ValueError('task is not a frozen development baseline')
        if not self.data_root.is_relative_to(Path('/data01/yixuandai').resolve()):
            raise ValueError('unauthorized output root')

    @property
    def root(self): return self.source_root
    @property
    def wsi_id(self): return self.task['wsi_id']
    @property
    def patient_id(self): return self.task['patient_id']
    @property
    def results_dir(self): return self.data_root / 'results' / NS
    @property
    def result_dir(self): return self.results_dir / 'wsis' / self.wsi_id
    @property
    def manifest_dir(self): return self.data_root / 'manifests' / NS / 'wsis' / self.wsi_id
    @property
    def log_dir(self): return self.data_root / 'logs' / NS
    @property
    def provenance_dir(self): return self.data_root / 'provenance' / NS
    @property
    def scratch_dir(self): return self.data_root / 'scratch' / NS / self.wsi_id
    @property
    def budget(self): return StorageBudget(self.data_root, self.source_root)

    @classmethod
    def from_wsi(cls, wsi_id, data_root=None, source_root=SOURCE_ROOT):
        import pandas as pd
        rows = pd.read_csv(Path(source_root) / 'manifests/v16_3g_frozen_prototype_patch_assignment_v1/tasks_365.tsv', sep='\t', keep_default_na=False)
        selected = rows[(rows.kind == 'baseline') & (rows.wsi_id == wsi_id)]
        if len(selected) != 1:
            raise ValueError('expected exactly one frozen baseline')
        return cls(selected.iloc[0].to_dict(), Path(data_root or os.environ.get('V16_3T_DATA_ROOT', DATA_ROOT)), Path(source_root))


class PatchStateOracle:
    """query_points/query_grid -> (patch ordinal, 0 assigned / 1 outside / 2 unknown)."""
    def __init__(self, context):
        import numpy as np
        import pandas as pd
        from ..v16_3.spatial import PackedSupport
        self.task = context.task
        self.support = PackedSupport.open(self.task['acquisition_dir'])
        self.packed = self.support.packed
        self.shape = self.support.shape
        origin = np.asarray(self.support.origin, dtype=np.float64) * 2
        if not np.array_equal(origin, origin.astype(np.int64)):
            raise ValueError('D origin does not match half-micron grid')
        self.origin_px = origin.astype(np.int64)
        self.frame = pd.read_parquet(Path(self.task['assignment_dir']) / 'patch_assignments.parquet')
        manifest = pd.read_parquet(self.task['acquisition_manifest_path'])
        # The acquisition manifest contains the entire original optical grid;
        # G assigns only the already frozen positive-effective-D patches.
        if manifest.patch_id.duplicated().any():
            raise ValueError('duplicate acquisition patch identity')
        manifest = manifest[manifest.effective_valid_tissue_area_um2 > 0].copy()
        if len(self.frame) != int(self.task['n_patches']) or len(manifest) != len(self.frame):
            raise ValueError('incomplete patch input')
        if self.frame.patch_id.duplicated().any() or set(self.frame.patch_id) != set(manifest.patch_id):
            raise ValueError('patch identity mismatch')
        if set(self.frame.wsi_id) != {context.wsi_id} or set(self.frame.patient_id) != {context.patient_id}:
            raise ValueError('patient or WSI mismatch')
        if set(self.frame.dictionary_id) != {DICTIONARY} or set(self.frame.assignment_contract_id) != {ASSIGNMENT}:
            raise ValueError('frozen G assignment mismatch')
        a = self.frame.set_index('patch_id')
        b = manifest.set_index('patch_id').loc[a.index]
        for column in ('global_grid_row', 'global_grid_column'):
            if not np.array_equal(a[column], b[column]):
                raise ValueError('acquisition grid mismatch: ' + column)
        self.frame = self.frame.sort_values(['global_grid_row', 'global_grid_column', 'patch_id'], kind='stable').reset_index(drop=True)
        states = self.frame.probe_state.to_numpy()
        if not np.isfinite(states).all() or not np.equal(states, states.astype(int)).all() or ((states < 0) | (states > 19)).any():
            raise ValueError('illegal or unknown G state')
        self.lookup = np.full(tuple((int(v) + 223) // 224 for v in self.shape), -2, np.int64)
        rr = self.frame.global_grid_row.to_numpy(np.int64)
        cc = self.frame.global_grid_column.to_numpy(np.int64)
        if self.frame[['global_grid_row', 'global_grid_column']].duplicated().any():
            raise ValueError('duplicate grid owner')
        if ((rr < 0) | (cc < 0) | (rr >= self.lookup.shape[0]) | (cc >= self.lookup.shape[1])).any():
            raise ValueError('grid owner outside support')
        self.lookup[rr, cc] = np.arange(len(self.frame))
        self.patch_ids = self.frame.patch_id.to_numpy(str)
        self.states = states.astype(np.int8)

    def query_grid(self, gx, gy):
        import numpy as np
        gx, gy = np.broadcast_arrays(np.asarray(gx, np.int64), np.asarray(gy, np.int64))
        shape = gx.shape
        x = gx.ravel() - self.origin_px[0]
        y = gy.ravel() - self.origin_px[1]
        owners = np.full(len(x), -1, np.int64)
        statuses = np.ones(len(x), np.int8)
        inside = (x >= 0) & (y >= 0) & (x < self.shape[1]) & (y < self.shape[0])
        indices = np.flatnonzero(inside)
        if len(indices):
            valid = ((self.packed[y[indices], x[indices] // 8] >> (x[indices] % 8)) & 1).astype(bool)
            indices = indices[valid]
            owner = self.lookup[y[indices] // 224, x[indices] // 224]
            owners[indices] = owner
            statuses[indices] = np.where(owner >= 0, 0, 2)
        return owners.reshape(shape), statuses.reshape(shape)

    def query_points(self, x_um, y_um):
        import numpy as np
        x, y = np.broadcast_arrays(np.asarray(x_um, np.float64), np.asarray(y_um, np.float64))
        finite = np.isfinite(x) & np.isfinite(y)
        owner, status = self.query_grid(np.floor(np.where(finite, x, 0) * 2).astype(np.int64), np.floor(np.where(finite, y, 0) * 2).astype(np.int64))
        return np.where(finite, owner, -2), np.where(finite, status, 2).astype(np.int8)

    def points_in_D(self, x_um, y_um):
        return self.query_points(x_um, y_um)[1] == 0
