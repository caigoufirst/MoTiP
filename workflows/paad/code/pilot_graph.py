"""Three-case label-free engineering only: dictionary, graph and edit replay."""
from pathlib import Path
import gzip,pickle,resource,time
import numpy as np
from common import read,write,sha,now,room,log
from dictionary import local,fit,assign
from graphs import native,open_support
from algorithms.graph_primitives import compare_features
from graph_fixtures import independent_window

def run(c):
    from runtime import enter_cpu
    enter_cpu(4);root=Path(c['work_root']);audit=root/'audit';pilot=read(audit/'PILOT_FRONTEND.json')
    assert pilot['passed'] and len(pilot['cases'])<=3
    assert read(audit/'GRAPH_FIXTURES.json')['passed'] and read(audit/'MODEL_COMPONENT_FIXTURES.json')['passed']
    records=pilot['cases'];eng=Path(c['output_root'])/'engineering';eng.mkdir(exist_ok=True)
    write(audit/'ENGINEERING_ONLY_LOCK.json',dict(at=now(),patients=[r['patient_id'] for r in records],
        purpose='label_free_engineering_storage_runtime_and_rebuild_only',survival_models_fitted=False,outcomes_used=False,
        scientific_parameters={'local_K':50,'global_G':20,'SVD':32,'kmeans_seed':11,'n_init':20,'max_iter':300,'tol':1e-4},
        source_files={p.name:sha(p) for p in sorted((root/'code').glob('*.py'))},shared_protocol_sha256=sha(Path(c['shared_protocol']))))
    for r in records:local(c,r['feature_root'])
    scope=dict(training_ids=sorted(r['patient_id'] for r in records),evaluation_ids=[],purpose='engineering_only_never_used_for_formal_models')
    dictionary=eng/'G20';fit(c,records,dictionary,scope);native(c);results=[]
    for r in records:
        started=time.monotonic();out=eng/r['patient_id'];out.mkdir(exist_ok=True)
        assignment=out/'assignment';assign(r['feature_root'],dictionary,assignment)
        with np.load(assignment/'assignment.npz') as a:labels=a['states'].copy();runner=a['runner_up'].copy()
        src=open_support(c,r['feature_root']);src.primitives();zero=src.rebuild(labels,'engineering_original')
        windows=[w for w,ps in src.window_patches.items() if len(ps)]
        checks=[]
        for k in sorted({0,len(windows)//2,len(windows)-1}):independent_window(src,zero,windows[k]);checks.append(windows[k])
        path=out/'baseline_features.pkl.gz'
        with gzip.open(path,'wb',compresslevel=3) as f:pickle.dump(zero.base_features,f,protocol=5)
        changed=labels.copy();changed[0]=runner[0];edit=src.rebuild(changed,'engineering_one_patch')
        editpath=out/'edit_features.pkl.gz'
        with gzip.open(editpath,'wb',compresslevel=3) as f:pickle.dump(edit.base_features,f,protocol=5)
        changed[0]=labels[0];restored=src.rebuild(changed,'engineering_actual_restore')
        errors=compare_features(zero.base_features,restored.base_features)
        assert zero.graph_hash==restored.graph_hash and zero.canonical_loci()==restored.canonical_loci()
        feature_bytes=max(path.stat().st_size,editpath.stat().st_size)
        result=dict(patient_id=r['patient_id'],passed=True,patches=len(labels),parents=zero.np,windows=len(src.windows),
            loci=len(zero.base_loci),AP_types=len(zero.base_features['AP_all_counts']),AP_instances=sum(zero.base_features['AP_all_counts'].values()),
            geometry_bytes=sum(p.stat().st_size for p in (Path(r['feature_root'])/'geometry').rglob('*') if p.is_file()),
            baseline_or_edit_measurement_bytes=feature_bytes,one_state_delta_bytes=int(2*8),
            all_feature_files_bytes=sum(p.stat().st_size for p in Path(r['feature_root']).rglob('*') if p.is_file()),
            seconds=time.monotonic()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            independently_verified_windows=checks,restored_graph_exact=True,restored_loci_exact=True,feature_errors=errors,
            original_graph_hash=zero.graph_hash,original_input_hash=zero.input_hash,edited_input_hash=edit.input_hash,
            graph_performance=zero.performance,resources=room(c))
        write(out/'GRAPH_PILOT_COMPLETE.json',result);results.append(result);src.handle.close()
        del zero,edit,restored,src
        write(audit/'PILOT_GRAPH_PROGRESS.json',dict(at=now(),completed=results,expected=len(records)))
        log('GRAPH_PILOT_CASE_COMPLETE',patient=r['patient_id'],seconds=result['seconds'])
    write(audit/'PILOT_GRAPH.json',dict(at=now(),passed=True,cases=results,outcomes_used=False,
        formal_dictionary_reused=False,formal_training_started=False,full_cohort_admitted=False,
        resources=room(c),code_release_and_analysis_lock_pending=True))
