"""Serialize shared support commits; explicitly attest old cache provenance.

Numerical graph code and every existing receipt remain unchanged. A changed
support receipt is accepted only after a separately saved complete CPU replay
has exactly reproduced the existing patch geometry from the current support.
"""
from .runtime import *
import fcntl

_installed=False


def install():
    global _installed
    if _installed:return
    from . import graph_build
    original_prepare=graph_build.prepare

    def prepare(row):
        path=WORK/'locks/support_commits'/(row['file_id']+'.lock');path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            rp=WORK/'datasets/support'/row['file_id']/'COMPLETE.json'
            if rp.exists():
                identity=dict(acquisition_receipt_sha256=sha(WORK/'datasets/acquisition'/row['file_id']/'COMPLETE.json'),
                    adapter_sha256=sha(graph_build.__file__),support_source_sha256=sha(Path(graph_build.__file__).with_name('spatial.py')))
                if not reusable(rp,identity):raise ValueError('Committed shared support changed; preserve and independently diagnose '+row['file_id'])
            return original_prepare(row)

    graph_build.prepare=prepare
    from . import reusable_geometry
    reusable_geometry.prepare=prepare
    original_pairs=reusable_geometry.patch_pairs

    def pairs(row,destination=None):
        if destination is not None:return original_pairs(row,destination)
        root=WORK/'datasets/patch_geometry_v2'/row['file_id'];rp=root/'COMPLETE.json'
        if rp.exists():
            prepared=prepare(row);r=read(rp);current=artifact(prepared.directory/'COMPLETE.json')
            expected=dict(support_receipt=current,code_sha256=sha(reusable_geometry.__file__),
                geometry_sha256=sha(Path(reusable_geometry.__file__).with_name('geometry.py')),
                inclusive_query_sha256=sha(Path(reusable_geometry.__file__).with_name('geometry_exact.py')),
                contract='complete_patch_pairs_C_priority_P_distance_le_224_v1')
            if reusable(rp,expected):return root
            if r['input']['support_receipt']!=current:
                if dict(r['input'],support_receipt=current)!=expected:raise ValueError('Geometry algorithm/input changed beyond support receipt identity')
                resolution=WORK/'audit/geometry_receipt_resolutions'/row['file_id']/'COMPLETE.json'
                identity=dict(original_geometry=artifact(rp),current_support=current,guard_code=artifact(__file__),
                    geometry_code=artifact(reusable_geometry.__file__))
                if not reusable(rp,r['input']) or not reusable(resolution,identity):raise ValueError('Changed geometry source receipt needs complete CPU replay: '+row['file_id'])
                if not read(resolution).get('all_pairs_and_patch_rows_bitwise_equal'):raise ValueError('Missing complete geometry equivalence proof')
                return root
        return original_pairs(row,destination)

    reusable_geometry.patch_pairs=pairs
    _installed=True
