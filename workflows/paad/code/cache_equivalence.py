"""Replay every engineering graph after adding label-free support caching."""
from pathlib import Path
import time,resource
import numpy as np
from common import read,write,sha,now,log
from graphs import open_support,native
from scopes import load
from algorithms.graph_primitives import compare_features

def run(c):
    root=Path(c['work_root']);assets=Path(c['output_root']);native(c);records=read(root/'audit/PILOT_FRONTEND.json')['cases'];results=[]
    old_source=sha(root/'audit/engineering_reference/graphs_before_support_cache.py')
    old_reference=sha(root/'audit/engineering_reference/graph_primitives_before_support_cache.py')
    for r in records:
        start=time.monotonic();src=open_support(c,r['feature_root']);folder=assets/'engineering'/r['patient_id']
        path=Path(r['feature_root'])/'geometry/GEOMETRY_COMPLETE.json';old=read(path);inputs=src.geometry_inputs()
        if old['inputs']!=inputs:
            assert old['inputs']['algorithm_sha256']==old_source and old['inputs']['reference_sha256']==old_reference
            assert all(old['inputs'][k]==inputs[k] for k in ['mapping_sha256','support_stats_sha256','support_sha256','reference_sha256'])
            assert all(sha(path.parent/k)==v for k,v in old['artifacts'].items())
            with np.load(path.parent/'geometry.npz') as a:
                src.geometry={tuple(map(int,p)):(int(v[0]),int(v[1]),(),False) for p,v in zip(a['pairs'],a['values'])}
            assert sorted(src.geometry)==src.all_pairs
        else:src.primitives()
        with np.load(folder/'assignment/assignment.npz') as a:labels=a['states'].copy();runner=a['runner_up'].copy()
        baseline=src.rebuild(labels,'cached_original');old_features=load(folder/'baseline_features.pkl.gz');compare_features(old_features,baseline.base_features)
        old_receipt=read(folder/'GRAPH_PILOT_COMPLETE.json');assert baseline.graph_hash==old_receipt['original_graph_hash']
        labels[0]=runner[0];edited=src.rebuild(labels,'cached_one_patch');compare_features(load(folder/'edit_features.pkl.gz'),edited.base_features)
        labels[0]=baseline.labels[0];restored=src.rebuild(labels,'cached_actual_restore');compare_features(baseline.base_features,restored.base_features)
        assert baseline.graph_hash==restored.graph_hash and baseline.canonical_loci()==restored.canonical_loci()
        if old['inputs']!=inputs:
            write(root/'audit/engineering_reference'/(r['patient_id']+'_prior_GEOMETRY_COMPLETE.json'),old)
            write(path,dict(old,inputs=inputs,cache_input_schema_migration=dict(at=now(),old_inputs=old['inputs'],
                unchanged_patch_support_and_geometry=True,baseline_and_patch_edit_all_original_features_equal=True)))
        results.append(dict(patient_id=r['patient_id'],passed=True,seconds=time.monotonic()-start,
            baseline_performance=baseline.performance,edited_performance=edited.performance,baseline_graph_hash=baseline.graph_hash,
            all_previous_features_equal=True,real_restore=True,layout_bytes=sum(p.stat().st_size for p in (Path(r['feature_root'])/'support_layout').iterdir()),
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        src.handle.close();log('CACHE_EQUIVALENCE',**results[-1]);del src,baseline,edited,restored
    write(root/'audit/CACHE_EQUIVALENCE.json',dict(at=now(),passed=True,cases=results,scientific_algorithm_changed=False,
        change='persist exact label-free run rectangles/support moments; reuse exact support-pair threshold decisions',source_sha256=sha(Path(__file__))))
