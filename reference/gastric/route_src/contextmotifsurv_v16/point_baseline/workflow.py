"""Registration, bounded slide transactions, and paired prediction preparation."""
from pathlib import Path
from collections import Counter
import os,json,time,shutil,resource,hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
from . import common as c

def admission():
    checkpoint=Path('/data01/yixuandai/project/routes/contextmotifsurv_v1_6/results/v16_3t_development_cell_graphs_2tb_v1/controller_checkpoint.json')
    cell=c.read_json(checkpoint);process=psutil.Process(cell['pid']);assert process.create_time()==cell['create_time']
    specpath=Path(process.environ()['V16_3T_STREAMING_SPEC']);spec=c.read_json(specpath)
    assert all(c.digest(c.ROOT/n)==h for n,h in spec['source_sha256'].items())
    conflicts=[]
    for p in psutil.process_iter():
        try:
            if p.pid==os.getpid() or p.uids().real!=os.getuid() or 'python' not in p.name().lower():continue
            if set(p.cpu_affinity())&set(range(64,81)):conflicts.append(p.pid)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    assert not conflicts,('requested CPU lane occupied',conflicts)
    assert shutil.disk_usage(c.DATA).free>50*10**9+17*1024**3
    assert psutil.virtual_memory().available>40*1024**3
    return {'UTC':c.now(),'cell':cell,'cell_runtime_spec':str(specpath),'cell_source_sha256':spec['source_sha256'],
        'worker_CPUs':list(range(64,80)),'coordinator_CPU':80,'max_workers':16,'GPU':0,'library_threads':1,'THP':0,
        'cell_locks_signals_mutations':False,'project_quota':None,'joint_python_limit':None,
        'disk_available_bytes':shutil.disk_usage(c.DATA).free,'disk_floor_bytes':50*10**9,
        'concurrent_write_allowance_bytes':17*1024**3,'memory_available_bytes':psutil.virtual_memory().available}

def register():
    for p in ['manifests','results','provenance','logs','scratch','slides','protocol','prediction/inputs','prediction/protocol','prediction/provenance','prediction/results','prediction/folds','prediction/logs']:(c.DATA/p).mkdir(parents=True,exist_ok=True)
    a=admission();c.write_json(c.DATA/'provenance/latest_resource_admission.json',a)
    if (c.MANIFEST/'input_lock.json').exists():c.check_inputs();return
    c.write_json(c.DATA/'provenance/resource_admission.json',a)
    old=c.read_json(c.TISSUE/'results/summary.json');assert old['complete']==356 and old['full_cohort_complete']
    source=pd.read_csv(c.TISSUE/'manifests/tasks_356.tsv',sep='\t');tasks=[];receipts={}
    fields=['task_id','patient_id','wsi_id','prepared_dir','acquisition_dir','parent_region_dir','parent_patch_mapping','expected_parents','support_pixels','dictionary_id','state_assignment_id','state_schema','n_patches','source_fingerprint']
    for wsi in source.wsi_id:
        r=c.read_json(c.TISSUE/'manifests/wsis'/wsi/'resolved_task.json');out=Path(r['output_dir'])
        rec=c.read_json(out/'complete.json');assert rec['status']=='complete' and rec['scientific_verification']=='passed'
        task={k:r[k] for k in fields};task['o_output_dir']=str(out)
        required=[out/'complete.json',out/'support/atoms.parquet',out/'support/factorization.json',out/'parents/regions.parquet',Path(r['parent_patch_mapping']),Path(r['acquisition_dir'])/'effective_core_support_global_0p5um.packbits.npy']
        task['input_stats']={str(p):{'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'inode':p.stat().st_ino} for p in required}
        receipts[str(out/'complete.json')]=c.digest(out/'complete.json');tasks.append(task)
    assert len(tasks)==356 and len({t['patient_id'] for t in tasks})==356
    c.write_json(c.MANIFEST/'tasks_356.json',tasks)
    pd.DataFrame([{k:t[k] for k in ['patient_id','wsi_id','expected_parents','n_patches','o_output_dir']} for t in tasks]).to_csv(c.MANIFEST/'tasks_356.tsv',sep='\t',index=False)
    historical=[t['wsi_id'] for t in tasks if (c.ROOT/'results/v16_3q_region_point_motif_v1/slides'/t['wsi_id']).exists()]
    fresh=sorted([t for t in tasks if t['wsi_id'] not in historical],key=lambda t:(t['expected_parents'],t['wsi_id']))
    pilot=fresh[len(fresh)//2]['wsi_id']
    config={'namespace':c.NAMESPACE,'user_authorization':'基础的质点做一版，用来做对比/baseline，请你完成',
        'point_contract':c.POINT_CONTRACT,'graph_contract':c.GRAPH_CONTRACT,'radius_um':224,'radius_px':448,
        'states':'same frozen G20 and parents as original 356 CP assets; raw labels S0..S19',
        'support_role':'source_region_union','cell_carrier_defined':False,'source_patients':356,
        'predictive_feature_definitions':['source_area_fraction','log1p_instance_density','presence'],
        'no_radius_search':True,'no_new_state_fit':True,'historical_regression_WSIs':historical,'first_new_whole_WSI':pilot,
        'pilot_rule':'median parent count among 353 non-historical sources, tie WSI ID',
        'predictive_analysis':'reuse original 345 patients, split identities, tau, grids; conditional developmental comparison',
        'strict_validation':False,'stage2_cell_analysis':False,'formal_adoption':False,'selected_G':None}
    c.write_json(c.MANIFEST/'config.json',config)
    lock={'UTC':c.now(),'task_manifest_sha256':c.digest(c.MANIFEST/'tasks_356.json'),'config_hash':c.key('',config),
          'source_complete_receipts':receipts,'region_stage1_registration_sha256':c.digest(c.REGION_STATS/'protocol/registration.json')}
    lock['binding_hash']=c.key('',lock);c.write_json(c.MANIFEST/'input_lock.json',lock)
    shutil.copy2(c.ROOT/'protocol/V16_TISSUE_POINT_BASELINE_WORK_ORDER_20260922.md',c.DATA/'protocol/WORK_ORDER.md')

def run_slide(wsi):
    from .points import build_points
    from .graph import build_graph
    from .catalogue import build
    from .verify import verify_slide
    task=next(t for t in c.tasks() if t['wsi_id']==wsi);out=c.DATA/'slides'/wsi;out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return c.read_json(out/'complete.json')
    for name,stat in task['input_stats'].items():
        st=Path(name).stat();assert {'size':st.st_size,'mtime_ns':st.st_mtime_ns,'inode':st.st_ino}==stat,('source changed',name)
    assert shutil.disk_usage(c.DATA).free>50*10**9+17*1024**3
    initial=bool((out/'points_complete.json').exists());started=time.monotonic();cpu0=time.process_time();phases=[]
    def phase(name,fn):
        before=time.monotonic();c.write_json(out/'progress.json',{'status':'running','phase':name,'UTC':c.now(),'pid':os.getpid()})
        result=fn();phases.append({'stage':name,'wall_seconds':time.monotonic()-before});return result
    points=phase('points',lambda:build_points(task,out));graph=phase('graph',lambda:build_graph(task,out))
    cat=phase('catalogue',lambda:build(task,out));verification=phase('verification',lambda:verify_slide(task,out))
    files={str(p.relative_to(out)):c.digest(p) for p in out.rglob('*') if p.is_file() and p.name not in ('progress.json','complete.json')}
    allocated=sum(p.stat().st_blocks*512 for p in out.rglob('*') if p.is_file())
    result={'status':'complete','scientific_verification':'passed','patient_id':task['patient_id'],'wsi_id':wsi,
        'nodes':graph['nodes'],'edges':graph['edges'],'isolates':graph['isolates'],'instances':cat['instances'],'types':cat['types'],
        'shape_counts':cat['shape_counts'],'source_area_px':cat['source_area_px'],'wall_seconds':time.monotonic()-started,
        'CPU_seconds':time.process_time()-cpu0,'process_lifetime_peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'allocated_bytes':allocated,'new_whole_WSI':not initial,'phases':phases,'files':files,
        'source_binding':str(c.DATA/'provenance/source_binding.json'),'point_contract':c.POINT_CONTRACT,
        'graph_contract':c.GRAPH_CONTRACT,'historical_Q_regression':verification['historical_Q_regression'],'UTC':c.now()}
    c.write_json(out/'complete.json',result);return result

def aggregate_assets():
    tasks=c.tasks();types={};features=[];receipts=[]
    for t in tasks:
        out=c.DATA/'slides'/t['wsi_id'];r=c.read_json(out/'complete.json');assert r['scientific_verification']=='passed';receipts.append(r)
        for row in pq.read_table(out/'catalogue/types.parquet').to_pylist():
            k=row['type_key'];assert k not in types or types[k]==row;types[k]=row
        features.append(pd.read_parquet(out/'catalogue/patient_type_features.parquet'))
    out=c.RESULT/'cohort';out.mkdir(exist_ok=True)
    dictionary=pd.DataFrame([dict(type_numeric=i,view='point_proximity',**types[k]) for i,k in enumerate(sorted(types))])
    dictionary.to_parquet(out/'motif_dictionary.parquet',index=False)
    values=pd.concat(features,ignore_index=True);assert not values.duplicated(['patient_id','type_key']).any()
    values.to_parquet(out/'observed_patient_type_features.parquet',index=False)
    ids=sorted(t['patient_id'] for t in tasks);keys=dictionary.type_key.tolist()
    for field in ['source_area_fraction','instance_density_per_mm2','presence']:
        wide=values.pivot(index='patient_id',columns='type_key',values=field).reindex(index=ids,columns=keys).fillna(0).astype(float)
        assert np.isfinite(wide.to_numpy()).all();wide.to_parquet(out/(field+'_matrix.parquet'))
    pd.DataFrame([{'patient_id':t['patient_id'],'wsi_id':t['wsi_id'],'complete':True} for t in tasks]).to_parquet(out/'patient_completeness_mask.parquet',index=False)
    shutil.copy2(c.TISSUE/'results/cohort/patient_composition.parquet',out/'patient_composition.parquet')
    total={'status':'complete','patients':356,'motif_types':len(types),'nodes':sum(r['nodes'] for r in receipts),
        'edges':sum(r['edges'] for r in receipts),'instances':sum(r['instances'] for r in receipts),
        'isolates':sum(r['isolates'] for r in receipts),'allocated_slide_bytes':sum(r['allocated_bytes'] for r in receipts),
        'source_area_px':sum(r['source_area_px'] for r in receipts),'shape_counts':dict(sum((Counter(r['shape_counts']) for r in receipts),Counter())),
        'all_scientific_verifications_passed':True,'UTC':c.now()}
    c.write_json(c.RESULT/'asset_summary.json',total);return total

def prepare_prediction():
    d=c.DATA/'prediction';old=c.REGION_STATS;out=c.RESULT/'cohort'
    if (d/'protocol/registration.json').exists():return
    for name in ['patients.parquet','clinical_endpoint_audit_356.parquet','splits.json','outer_folds.tsv','patient_composition.parquet']:
        shutil.copy2(old/'inputs'/name,d/'inputs'/name)
    shutil.copy2(old/'results/endpoint_exclusions.tsv',d/'results/endpoint_exclusions.tsv')
    shutil.copy2(old/'protocol/time_support.json',d/'protocol/time_support.json')
    patients=pd.read_parquet(d/'inputs/patients.parquet');dictionary=pd.read_parquet(out/'motif_dictionary.parquet')
    assert len(patients)==345 and int(patients.event.sum())==134
    keys=dictionary.type_key.tolist();k=len(keys);defs=[];matrices=[];n356=None
    for definition,name in [('source_area_fraction','source_area_fraction'),('log1p_instance_density','instance_density_per_mm2'),('presence','presence')]:
        f=pd.read_parquet(out/(name+'_matrix.parquet'));assert len(f)==356 and list(f.columns)==keys
        a=f.loc[patients.index].to_numpy(float);assert np.isfinite(a).all() and (a>=0).all()
        if name=='source_area_fraction':assert (a<=1).all()
        if name=='instance_density_per_mm2':a=np.log1p(a)
        if name=='presence':assert np.isin(a,[0,1]).all();n356=f.sum(0)
        matrices.append(a);offset=len(defs)
        defs.extend({'feature_id':offset+i,'type_index':i,'type_key':key,'definition':definition} for i,key in enumerate(keys))
    assert np.array_equal(matrices[0]>0,matrices[2]>0) and np.array_equal(matrices[1]>0,matrices[2]>0)
    np.save(d/'inputs/motif_features.npy',np.column_stack(matrices),allow_pickle=False)
    pd.DataFrame(defs).to_parquet(d/'inputs/feature_definitions.parquet',index=False)
    dictionary.to_parquet(d/'inputs/motif_dictionary.parquet',index=False)
    pd.DataFrame({'type_key':keys,'n_patients_present':n356.to_numpy(),'coverage':n356.to_numpy()/356}).to_parquet(d/'inputs/motif_coverage_no_outcomes.parquet',index=False)
    reg=c.read_json(old/'protocol/registration.json');reg.update(UTC=c.now(),namespace=c.NAMESPACE+'_prediction',
        user_authorization='基础的质点做一版，用来做对比/baseline，请你完成',source_motifs=k,
        feature_definitions=['source_area_fraction','log1p_instance_density','presence'],
        graph_contract=c.GRAPH_CONTRACT,point_contract=c.POINT_CONTRACT,
        feature_comparison_limitation='point whole-parent source area and instance counts differ from CP local footprint and locus counts',
        region_baseline_registration_sha256=c.digest(old/'protocol/registration.json'),
        paired_representation_comparisons=['point_M0-region_M0','point_M1-region_M1','point_T1-region_T1'])
    c.write_json(d/'protocol/registration.json',reg)
    c.write_json(d/'provenance/input_lock.json',{'registration_sha256':c.digest(d/'protocol/registration.json'),
        'derived_inputs':{str(p):c.digest(p) for p in (d/'inputs').iterdir() if p.is_file()},
        'paired_patient_order_sha256':c.digest(d/'inputs/patients.parquet'),'paired_splits_sha256':c.digest(d/'inputs/splits.json')})
    assert c.digest(d/'inputs/patients.parquet')==c.digest(old/'inputs/patients.parquet')
    assert c.digest(d/'inputs/splits.json')==c.digest(old/'inputs/splits.json')
    c.write_json(d/'results/asset_acceptance.json',{'status':'passed','source_patients':356,'patients':345,'events':134,'types':k,'same_patients_splits_tau_clinical':True})
