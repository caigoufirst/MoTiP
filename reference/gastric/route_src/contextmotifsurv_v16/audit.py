"""Read-only metadata/cache audit. Never loads models or opens WSI image content."""
import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
import numpy as np
import pyarrow.parquet as pq
import yaml
from .contracts import validate_roles, trial_eligible, normalize_scales

ROOT=Path(__file__).resolve().parents[2]
RUN='v16_0_asset_contract_audit_v1'
RESULT=ROOT/'results'/RUN
MANIFEST=ROOT/'manifests'/RUN
REG=ROOT/'protocol/registrations'/f'{RUN}.yaml'
LEGACY=ROOT.parent/'contextmotifsurv_v1_3'
ALLOWED={
 'legacy_slide_metadata':['patient_id','slide_id','relative_path','native_mpp_x','native_mpp_y','mpp_source','mpp_status','mpp_resolution_status','mpp_resolution_evidence','experimental_strategy','specimen_type','is_ffpe','preservation_method','local_present','local_file_size_bytes','openslide_vendor'],
 'legacy_grid':['patient_id','slide_id','relative_path','object_id','patch_id','roi_id','grid_shift_id','qc_pass','qc_exclusion_reason','mask_ref','mask_row','core_tissue_fraction','core_um','context_um','target_mpp','native_mpp_x','native_mpp_y','center_x_um','center_y_um','center_x_level0_px','center_y_level0_px','global_grid_row','global_grid_column'],
 'legacy_roi':['patient_id','slide_id','roi_id','grid_shift_id','grid_side_patches','actual_qc_pass_positions','numeric_mask_sha256','roi_available'],
 'legacy_embedding_mapping':['patient_id','slide_id','embedding_row','object_id','roi_id','grid_shift_id','center_x_um','center_y_um'],
 'legacy_thumbnail_qc':['patient_id','slide_id','technical_qc_pass','source_slide_manifest_sha256','qc_config_sha256'],
}
FORBIDDEN={'OS','OS.time','event','death','stage','risk','vital_status','followup','treatment','prior_treatment_gdc_2023_04_27','days_to_sample_procurement','state_id','domain_id','motif_association'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):
            h.update(b)
    return h.hexdigest()


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def dump(path,value):
    path=Path(path)
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError('output outside route')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(value,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def table(path, rows):
    path=Path(path)
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError('output outside route')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t'); w.writeheader()
        for row in rows:
            w.writerow({k:'null' if v is None else json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def projected(path, name, patients, log):
    fields=ALLOWED[name]
    if set(fields)&FORBIDDEN:
        raise ValueError('forbidden projection')
    schema=pq.read_schema(path)
    if not set(fields)<=set(schema.names):
        raise ValueError('missing required columns: '+name)
    # Schema first; filter and projection supplied BEFORE materialization.
    frame=pq.read_table(path,columns=fields,filters=[('patient_id','in',sorted(patients))]).to_pandas()
    log.append({'source':str(path),'schema_fields':schema.names,'projected_fields':fields,'patient_filter':sorted(patients),'rows':len(frame)})
    return frame


def identity_document(path, development=False):
    """Compose YAML without constructing unrequested record values (confirmation identity only)."""
    node=yaml.compose(Path(path).read_text())
    top={k.value:v for k,v in node.value}
    def scalar(n):
        return yaml.safe_load(yaml.serialize(n))
    fields=['patient_id','slide_id','relative_path']
    if development:
        fields+=['native_mpp_x','native_mpp_y','local_file_size_bytes','openslide_vendor']
    rows=[]
    for rec in top['records'].value:
        parts={k.value:v for k,v in rec.value}
        rows.append({k:scalar(parts[k]) for k in fields if k in parts})
    return rows,scalar(top['patient_set_hash'])


def capture_environment():
    packages={}
    for p in ['numpy','pandas','pyarrow','scipy','scikit-learn','PyYAML','torch','torchvision','timm','openslide-python','Pillow','threadpoolctl']:
        try: packages[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError: packages[p]=None
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
        current={'returncode':gpu.returncode,'stdout':gpu.stdout,'stderr':gpu.stderr,'interpretation':'dynamic observation only; query failure does not negate historical GPU validation'}
    except (OSError,subprocess.TimeoutExpired) as e:
        current={'error':str(e),'interpretation':'query unavailable; historical GPU validation preserved'}
    from threadpoolctl import threadpool_info
    return {'captured_at':datetime.now(timezone.utc).isoformat(),'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':packages,'blas':threadpool_info(),'threads':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},'cpu_count':os.cpu_count(),'cpu_affinity':sorted(os.sched_getaffinity(0)),'memory_info':Path('/proc/meminfo').read_text(),'route_disk_bytes':dict(zip(['total','used','free'],shutil.disk_usage(ROOT))),'gpu_current':current,'historical_hardware':read_yaml(LEGACY/'reports/H0a/hardware_inventory.yaml'),'legacy_environment_report_sha256':sha(LEGACY/'reports/H0a/environment_validation.md'),'environment_access':'read_only_no_install','new_model_inference':0}


def locked_files():
    paths=[ROOT/'configs/audit_contract.yaml',ROOT/'configs/runtime/paths.local.yaml',ROOT/'configs/tissue_method.yaml',ROOT/'configs/stages/v16_0.yaml',ROOT/'configs/resource_budget.yaml',ROOT/'manifests/role_sources.yaml',ROOT/'manifests/schemas/tables.yaml',ROOT/'protocol/METRIC_CONTRACT.md',ROOT/'protocol/V16_0_EXECUTION.md',ROOT/'scripts/v16_0_audit.py']
    paths+=sorted((ROOT/'src/contextmotifsurv_v16').glob('*.py'))+sorted((ROOT/'tests').glob('test_v16*.py'))
    paths += [Path(v['path']) for v in read_yaml(ROOT/'manifests/role_sources.yaml')['sources'].values()]
    paths += [LEGACY/'scripts'/x for x in ['v1_5_extract_region_embeddings.py','h0b_extract_spatial_tissue_embeddings.py','v1_5_build_region_first_manifest.py']]
    paths += [LEGACY/'configs/stages/v1_5_region_first.yaml',LEGACY/'protocol/STATUS.yaml',LEGACY/'DECISIONS.md']
    model=Path(read_yaml(ROOT/'configs/runtime/paths.local.yaml')['checkpoints']['uni2_h']['path']).parent
    paths += [model/x for x in ['README.md','config.json','model_api_metadata.official.json']]
    return {str(p):sha(p) for p in paths}


def lock():
    if REG.exists() or RESULT.exists() or MANIFEST.exists():
        raise FileExistsError('existing registration/results: verify only; do not rerun')
    config=read_yaml(ROOT/'configs/audit_contract.yaml')
    paths=read_yaml(ROOT/'configs/runtime/paths.local.yaml')
    # Hash small inputs before numerical audit; large checkpoint hash is a registered audit operation.
    inputs={k:{'path':v,'sha256':sha(v) if Path(v).is_file() else None,'hash_scope':'file_bytes' if Path(v).is_file() else 'directory_pointer_only'} for k,v in paths['read_only_inputs'].items() if k not in ('tcga_wsi_root','legacy_core_masks')}
    record={'schema_version':'contextmotifsurv.v16.registration.1.0.0','registration_id':RUN,'run_id':RUN,'route_id':'contextmotifsurv_v1_6_local50_global_states','status':'locked_before_metadata_cache_audit','locked_at':datetime.now(timezone.utc).isoformat(),'authorization_record':'User V16-0 worker instruction: metadata/cache audit, contract code and synthetic checks, trial preparation only','analysis_authorized':False,'real_tissue_execution_authorized':False,'confirmation_image_access_authorized':False,'freeze_a_reached':False,'freeze_b_reached':False,'maximum_real_fits':0,'maximum_new_feature_extractions':0,'maximum_new_confirmation_image_accesses':0,'locked_files':locked_files(),'locked_input_files':inputs,'selection_and_metric_rules':config,'environment':capture_environment(),'allowed_columns':ALLOWED,'output_result_directory':str(RESULT),'stop_after':'V16-0 handoff; no automatic V16-1 authorization'}
    dump(REG,record)  # JSON is valid YAML; preserve PREPARED template.
    print(json.dumps({'locked_registration':str(REG),'sha256':sha(REG)}))


def verify_lock():
    reg=read_yaml(REG)
    if reg['analysis_authorized'] is not False or reg['maximum_real_fits'] != 0:
        raise ValueError('authorization drift')
    for p,h in reg['locked_files'].items():
        if sha(p)!=h: raise ValueError('locked file changed: '+p)
    for x in reg['locked_input_files'].values():
        if x['sha256'] and sha(x['path'])!=x['sha256']: raise ValueError('input changed: '+x['path'])
    return reg


def execute():
    reg=verify_lock()
    if RESULT.exists() or MANIFEST.exists():
        raise FileExistsError('existing output: use --verify, no overwrite or automatic rerun')
    RESULT.mkdir(parents=True); MANIFEST.mkdir(parents=True)
    dump(MANIFEST/'registration_identity.json',{'path':str(REG),'sha256':sha(REG)})
    table(MANIFEST/'bootstrap_seed_schedule.tsv',[{'b':b,'sampling_seed':160300+b,'kmeans_seed':170300+b,'patient_draws_generated':False} for b in range(100)])
    env=capture_environment(); dump(RESULT/'environment_snapshot.json',env)
    errors=[]; checks=[]; inventory=[]; readlog=[]
    def check(name,ok,detail=None):
        checks.append({'check':name,'status':'ok' if bool(ok) else 'failed','detail':detail})
        if not ok: errors.append(name)
    runtime=read_yaml(ROOT/'configs/runtime/paths.local.yaml'); inputs=runtime['read_only_inputs']; sources=read_yaml(ROOT/'manifests/role_sources.yaml')['sources']
    groups={}; role_rows=[]; role_stats={}
    for role,source in sources.items():
        rows,claimed=identity_document(source['path'],role!='confirmation'); groups[role]=rows
        ids=sorted(r['patient_id'] for r in rows)
        actual=hashlib.sha256('\n'.join(ids).encode()).hexdigest()
        sourcehash=sha(source['path'])
        check('role_source_hash:'+role,sourcehash==source['sha256_at_setup'])
        check('patient_set_hash:'+role,actual==claimed)
        role_stats[role]={'patient_count':len(set(ids)),'wsi_count':len({r['slide_id'] for r in rows}),'patient_ids':ids,'wsi_ids':sorted(r['slide_id'] for r in rows),'patient_set_hash_claimed':claimed,'patient_set_hash_computed':actual,'source_sha256':sourcehash}
        for r in rows:
            role_rows.append({'patient_id':r['patient_id'],'wsi_id':r['slide_id'],'relative_path':r['relative_path'],'role':role,'source_manifest':source['path'],'source_sha256':sourcehash,'prior_access_status':'historical_QC_preaccess_no_confirmation_embedding_or_domain_evaluation_remains_sequestered' if role=='confirmation' else 'exposed_development_reference' if role=='old_reference' else 'development_training','role_verified':actual==claimed and sourcehash==source['sha256_at_setup'],'shared_fit_allowed':role=='training','new_image_access_authorized':False})
    intersections,role_errors=validate_roles(groups,{k:v['expected_patient_count'] for k,v in sources.items()})
    check('20_6_6_unique_disjoint',not role_errors,role_errors)
    for a,b in itertools.combinations(groups,2):
        check('wsi_disjoint:'+a+':'+b,not ({r['slide_id'] for r in groups[a]}&{r['slide_id'] for r in groups[b]}))
    ledger=Path(inputs['legacy_state_ledger']).read_text()
    historical=[{'line':i,'text':line.strip()} for i,line in enumerate(ledger.splitlines(),1) if any(s in line for s in ['existing_QC_preaccess_no_confirmation','prior_QC_pixel_access_disclosed','new_pixel_mask_ROI_QC_embedding_or_domain_access','confirmation_prior_QC_pixel_preaccess_disclosed','new_confirmation_pixel_mask_ROI_QC_embedding_or_domain_access'])]
    check('historical_preaccess_preserved',any('existing_QC_preaccess' in x['text'] for x in historical))
    role_result={'roles':role_stats,'pairwise_intersections':intersections,'role_errors':role_errors,'historical_access_evidence':{'path':inputs['legacy_state_ledger'],'sha256':sha(inputs['legacy_state_ledger']),'excerpts':historical},'new_confirmation_pixel_mask_qc_embedding_accesses':0,'confirmation_wsi_stat_or_header_accesses':0,'confirmation_access_scope':'identity source manifest and historical ledger only','old_reference_shared_fit':False}
    dump(RESULT/'patient_role_audit.json',role_result); table(RESULT/'patient_roles.tsv',role_rows)
    table(MANIFEST/'patient_roles.tsv',role_rows)
    dev=groups['training']+groups['old_reference']; dev_ids={r['patient_id'] for r in dev}; dev_slides={r['slide_id'] for r in dev}
    if role_errors:
        dev=[]; dev_ids=set(); dev_slides=set() # independently audit environment/contracts; block ambiguous image-derived sources
    frames={}
    for key in ALLOWED:
        try:
            frames[key]=projected(inputs[key],key,dev_ids,readlog)
        except Exception as e:
            check('read:'+key,False,str(e))
    dump(RESULT/'metadata_projection_log.json',readlog)
    metadata=frames.get('legacy_slide_metadata'); grid=frames.get('legacy_grid'); mapping=frames.get('legacy_embedding_mapping'); rois=frames.get('legacy_roi'); qc=frames.get('legacy_thumbnail_qc')
    if grid is not None:
        check('grid_development_only',set(grid.patient_id)<=dev_ids and set(grid.slide_id)<=dev_slides)
        check('grid_ids_unique',not grid.object_id.duplicated().any())
    if mapping is not None:
        check('mapping_ids_unique',not mapping.object_id.duplicated().any())
        check('mapping_rows_contiguous',np.array_equal(mapping.embedding_row,np.arange(len(mapping))))
    cache_report={'status':'not_evaluated','production_reuse_allowed':False}
    arrays=None
    if mapping is not None and grid is not None and not role_errors:
        try:
            with np.load(inputs['legacy_raw_uni_features'],allow_pickle=False) as cache:
                identity=cache['patient_id']
                if not set(identity)<=dev_ids:
                    raise ValueError('cache contains nondevelopment patients; features not accessed')
                check('npz_patient_mapping',np.array_equal(identity,mapping.patient_id.to_numpy()))
                for k in ['object_id','slide_id','grid_shift_id','center_x_um','center_y_um']:
                    check('npz_mapping:'+k,np.array_equal(cache[k],mapping[k].to_numpy()))
                arrays=[cache['z112'],cache['z224']]
            for k,z in zip(['z112','z224'],arrays):
                check(k+':shape',z.shape==(len(mapping),1536),list(z.shape))
                check(k+':finite_nonzero',np.isfinite(z).all() and np.all(np.linalg.norm(z,axis=1)>0))
            selected=grid[grid.qc_pass].sort_values('object_id')
            check('qc_to_embedding_exact_id_coverage',list(selected.object_id)==list(mapping.object_id))
            check('physical_scale_contract',bool((grid.core_um==112).all() and (grid.context_um==224).all() and (grid.target_mpp==.5).all()))
            for coordinate,mpp in [('x','native_mpp_x'),('y','native_mpp_y')]:
                check('physical_coordinate:'+coordinate,np.allclose(grid['center_'+coordinate+'_um'],grid['center_'+coordinate+'_level0_px']*grid[mpp],rtol=1e-12,atol=1e-12))
            normalized=normalize_scales(*arrays)
            summary=json.loads(Path(inputs['legacy_embedding_summary']).read_text())
            check('cache_claimed_hash',sha(inputs['legacy_raw_uni_features'])==summary['output_hashes']['embedding_cache_sha256'])
            check('mapping_claimed_hash',sha(inputs['legacy_embedding_mapping'])==summary['output_hashes']['embedding_mapping_sha256'])
            check('grid_claimed_hash',sha(inputs['legacy_grid'])==summary['input_hashes']['continuous_grid_positions_sha256'])
            cache_report={'status':'audited_existing_ROI','z112_shape':list(arrays[0].shape),'z224_shape':list(arrays[1].shape),'dtype':str(arrays[0].dtype),'npz_keys':cache.files,'normalization_dimension':normalized.shape[1],'finite':bool(np.isfinite(normalized).all()),'exact_distinct_combined_rows':len(np.unique(normalized,axis=0)),'base_rows':int((mapping.grid_shift_id=='base').sum()),'shift_rows':int((mapping.grid_shift_id!='base').sum()),'roi_count':len(rois) if rois is not None else None,'production_reuse_allowed':False,'coverage_scope':'ROI only; existing shifts are not original-grid expansion','legacy_precision':'torch.autocast float16 CUDA -> float32 saved; static code evidence; no inference replay in V16-0','historical_resource_evidence':summary['resource'],'historical_resources_apply_to':'3356 ROI/shift positions only, not v1.6 production','new_extractions':0}
        except Exception as e:
            check('cache_audit',False,str(e)); cache_report['error']=str(e)
    dump(RESULT/'cache_audit.json',cache_report)
    mask_rows=[]
    if grid is not None and not role_errors:
        for ref,g in grid.groupby('mask_ref',sort=True):
            p=(LEGACY/ref).resolve()
            row={'path':str(p),'extent':'legacy_ROI','production_reuse_allowed':False}
            try:
                if not p.is_relative_to(Path(inputs['legacy_core_masks']).resolve()):
                    raise ValueError('mask path outside registered development cache')
                with np.load(p,allow_pickle=False) as f:
                    packed=f['packed_mask']; width=int(f['original_width'][0]); mask=np.unpackbits(packed,axis=2)[:,:,:width]
                    row.update({'sha256':sha(p),'shape':list(mask.shape),'mask_row_set_complete':sorted(g.mask_row)==list(range(len(mask))),'valid_roi_area_um2':float(sum(mask[int(r.mask_row)].sum()*.25 for r in g.itertuples() if r.qc_pass)),'object_id_direct_check':'not_loaded_object_dtype_pickle_legacy; row order traced via source code and manifest','source_contract':'0.5um core raster; full WSI coverage absent'})
                    check('mask_shape:'+p.name,mask.shape==(100,224,224) and row['mask_row_set_complete'])
                    measured=np.array([mask[int(r.mask_row)].mean() for r in g.itertuples()])
                    finite=np.isfinite(g.core_tissue_fraction.to_numpy())
                    check('mask_fraction:'+p.name,np.allclose(measured[finite],g.core_tissue_fraction.to_numpy()[finite],rtol=1e-12,atol=1e-12))
            except Exception as e:
                row['error']=str(e); check('mask:'+p.name,False,str(e))
            mask_rows.append(row)
    dump(RESULT/'mask_audit.json',mask_rows)
    coverage=[]
    for r in sorted(dev,key=lambda x:(x['patient_id'],x['slide_id'],x['relative_path'])):
        pid,sid=r['patient_id'],r['slide_id']; role='training' if r in groups['training'] else 'old_reference'
        path=Path(inputs['tcga_wsi_root'])/r['relative_path']
        record={'patient_id':pid,'wsi_id':sid,'role':role,'relative_path':r['relative_path'],'wsi_path':str(path),'exists':path.is_file(),'size_bytes':path.stat().st_size if path.is_file() else None,'wsi_hash_status':'not_computed_header_and_stat_scope_only','full_grid_status':'unknown_no_registered_full_WSI_manifest','nominal_positions':None,'valid_positions':None,'distinct_valid_feature_rows':None,'valid_area_um2':None,'full_wsi_embedded_core_positions':None,'full_wsi_embedded_context_positions':None,'cache_extent':'100-position ROI plus existing shifted ROI if present','cache_contract_status':'raw_feature_ROI_consistency_audited_production_key_incomplete','trial_eligibility':'provisional_not_input_ready','missing_reason':'full WSI grid/QC/support and >=5000 effective original-grid positions not evidenced','evidence_path':'cache_audit.json; metadata_projection_log.json; mask_audit.json','new_header_reads':0,'new_pixel_reads':0}
        check('wsi_exists:'+sid,record['exists'])
        check('wsi_size_source:'+sid,record['size_bytes']==r.get('local_file_size_bytes'))
        if metadata is not None:
            m=metadata[(metadata.patient_id==pid)&(metadata.slide_id==sid)]
            check('metadata_identity:'+sid,len(m)==1)
            if len(m)==1:
                x=m.iloc[0]; check('metadata_path:'+sid,x.relative_path==r['relative_path'])
                eligibility=x.experimental_strategy=='Diagnostic Slide' and x.specimen_type=='Primary Tumor' and bool(x.is_ffpe)
                check('eligibility_metadata:'+sid,eligibility)
                check('MPP_source_match:'+sid,x.native_mpp_x==r.get('native_mpp_x') and x.native_mpp_y==r.get('native_mpp_y') and x.native_mpp_x>0 and x.native_mpp_y>0)
                record.update({'mpp_x':float(x.native_mpp_x),'mpp_y':float(x.native_mpp_y),'mpp_source':x.mpp_source,'mpp_status':x.mpp_status,'mpp_resolution_evidence':x.mpp_resolution_evidence,'diagnostic_primary_ffpe_status':'metadata_verified' if eligibility else 'conflict','vendor':x.openslide_vendor,'specimen_procedure_and_treatment_timing':'unknown_not_inferred'})
        if qc is not None:
            q=qc[(qc.patient_id==pid)&(qc.slide_id==sid)]
            record['historical_thumbnail_qc_pass']=bool(q.iloc[0].technical_qc_pass) if len(q)==1 else None
        if grid is not None:
            g=grid[grid.slide_id==sid]; base=g[g.grid_shift_id=='base']
            record.update({'legacy_roi_nominal_positions':len(g),'legacy_roi_valid_positions':int(g.qc_pass.sum()),'legacy_base_nominal_positions':len(base),'legacy_base_valid_positions':int(base.qc_pass.sum()),'legacy_shift_valid_positions':int(g[g.grid_shift_id!='base'].qc_pass.sum())})
        if mapping is not None:
            mm=mapping[mapping.slide_id==sid]; n=len(mm)
            record.update({'embedded_core_positions':n if arrays is not None else None,'embedded_context_positions':n if arrays is not None else None,'core_shape':[n,1536] if arrays is not None else None,'context_shape':[n,1536] if arrays is not None else None})
        check('unknown_coverage_not_qualified:'+sid,not trial_eligible(record['full_grid_status'],record['valid_positions'],record['distinct_valid_feature_rows']))
        coverage.append(record)
    table(RESULT/'wsi_coverage.tsv',coverage); table(MANIFEST/'wsi_manifest.tsv',coverage)
    # Deterministic selection rule is in the locked registration before identities are evaluated.
    selections={role:sorted([r for r in coverage if r['role']==role],key=lambda r:(r['patient_id'],r['wsi_id'],r['relative_path'])) for role in ['training','old_reference']}
    def plans(rows):
        return [{'patient_id':r['patient_id'],'wsi_id':r['wsi_id'],'relative_path':r['relative_path'],'role':r['role'],'selection_rule_version':'identity_lexicographic_v1','plan_status':'provisional','minimum_valid_patch_evidence':None,'evidence_path':'wsi_coverage.tsv','prerequisite':'authorized full WSI QC/grid/support; measured >=5000 valid original-grid patches and >=50 distinct normalized feature rows; no automatic replacement'} for r in rows]
    trial=plans(selections['training'][:2]); spatial=plans(selections['training'][:3]+selections['old_reference'][:3])
    table(RESULT/'trial_wsi_plan.tsv',trial); table(RESULT/'spatial_check_plan.tsv',spatial)
    table(MANIFEST/'trial_wsi_plan.tsv',trial); table(MANIFEST/'spatial_check_plan.tsv',spatial)
    check('trial_two_unique_patients',len(trial)==2 and len({r['patient_id'] for r in trial})==2)
    check('spatial_3_plus_3',len(spatial)==6 and sum(r['role']=='training' for r in spatial)==3 and sum(r['role']=='old_reference' for r in spatial)==3)
    checkpoint=runtime['checkpoints']['uni2_h']; print('Hashing UNI2-h checkpoint (no load or inference)',flush=True)
    weight_hash=sha(checkpoint['path']); check('UNI2h_content_hash',weight_hash==checkpoint['expected_sha256'])
    for key,path in inputs.items():
        if key in ['tcga_wsi_root','legacy_core_masks']: continue
        p=Path(path)
        inventory.append({'asset_id':key,'path':path,'asset_kind':'existing_metadata_or_raw_ROI' if key not in ('legacy_state_ledger','legacy_decisions') else 'historical_ledger','exists':p.exists(),'size_bytes':p.stat().st_size if p.is_file() else None,'claimed_sha256':None,'computed_sha256':sha(p) if p.is_file() else None,'content_hash_status':'computed','contract_status':'see_specific_audit','coverage_status':'ROI_only' if key in ['legacy_grid','legacy_roi','legacy_raw_uni_features','legacy_embedding_mapping'] else 'metadata_only','reuse_decision':'audit_evidence_only_no_fitted_assets','evidence_path':'cache_audit.json; metadata_projection_log.json'})
    inventory.append({'asset_id':'UNI2_h','path':checkpoint['path'],'asset_kind':'frozen_checkpoint','exists':True,'size_bytes':Path(checkpoint['path']).stat().st_size,'claimed_sha256':checkpoint['expected_sha256'],'computed_sha256':weight_hash,'content_hash_status':'matches_claim' if weight_hash==checkpoint['expected_sha256'] else 'mismatch','revision':checkpoint['revision'],'contract_status':'official_local_config_and_extractor_static_agree_RGB_bilinear_224_ImageNet; synthetic_preprocess_test_required','coverage_status':'not_applicable','reuse_decision':'checkpoint_reusable_for_future_authorized_extraction','evidence_path':'preprocess_contract_audit.json'})
    for k in ['legacy_scaler','legacy_PCA','legacy_CDF','FH','Potts','centers','states','regions','RAG','partitions','host','conditional_O_Q_F']:
        inventory.append({'asset_id':'excluded:'+k,'path':str(LEGACY),'asset_kind':'fitted_or_route_dependent_'+k,'exists':None,'size_bytes':None,'claimed_sha256':None,'computed_sha256':None,'content_hash_status':'not_loaded_not_required','contract_status':'forbidden_in_v16','coverage_status':'not_applicable','reuse_decision':'must_rebuild_no_import','evidence_path':'configs/audit_contract.yaml'})
    future=runtime['checkpoints']['cellvitpp_future']
    inventory.append({'asset_id':'CellViT_future','path':future['path'],'asset_kind':'future_pointer_only','exists':Path(future['path']).exists(),'size_bytes':None,'claimed_sha256':future['expected_sha256'],'computed_sha256':None,'content_hash_status':'not_computed_pointer_only','contract_status':'deferred_cell_stage','coverage_status':'unknown','reuse_decision':'not_authorized_current_stage'})
    for r in coverage:
        inventory.append({'asset_id':r['wsi_id'],'path':r['wsi_path'],'asset_kind':'development_WSI','exists':r['exists'],'size_bytes':r['size_bytes'],'computed_sha256':None,'content_hash_status':'stat_only','contract_status':r.get('diagnostic_primary_ffpe_status','unknown'),'coverage_status':'full_valid_grid_unknown','reuse_decision':'raw_WSI_source_only_future_QC_required'})
    for r in mask_rows:
        inventory.append({'asset_id':Path(r['path']).stem,'path':r['path'],'asset_kind':'ROI_mask','exists':True,'size_bytes':Path(r['path']).stat().st_size,'computed_sha256':r.get('sha256'),'content_hash_status':'computed','contract_status':'packed_raster_consistent_ID_pickle_not_loaded','coverage_status':'ROI_only','reuse_decision':'engineering_only_not_full_WSI','evidence_path':'mask_audit.json'})
    table(RESULT/'asset_inventory.tsv',inventory)
    dump(RESULT/'preprocess_contract_audit.json',{'status':'static_contract_match_plus_synthetic_transform_test','official_source':str(Path(checkpoint['path']).parent/'config.json'),'official_revision':checkpoint['revision'],'source_hashes':{p:h for p,h in reg['locked_files'].items() if 'uni2_h' in p or 'extract' in p or 'build_region' in p},'encoder_input':'RGB224, PIL bilinear, ImageNet mean/std; equal two scale L2 normalization is new v16 primitive','physical_read':'legacy level0 edge=round(edge_um/native_mpp), origin=round(center-edge/2), direct square resize to224; records preserve rounding; full support raster/physical roundtrip validation pending V16-1','precision':'historical CUDA fp16 autocast, float32 outputs; preserve in cache key; future locked replay required','old_extractor_dependency_review':'extractor -> read_physical_square/build_uni2/infer_images in h0b_extract_spatial_tissue_embeddings; no old imports executed; no scaler/PCA/CDF in raw extraction branch; grid actual allowlisted fields contain no clinical inputs','old_qc_contract':'numeric optical core tissue .65/context .50, focus 100/80, dynamic range30, dark/chroma max.05; legacy ROI selection and strip graph NOT inherited','pending':['new full WSI support and grid','mask ID storage migration without pickle and exact new patch-key correspondence','encoder/cache replay not executed'],'clinical_data_projection':False,'production_reuse_allowed':False})
    contract=read_yaml(ROOT/'configs/audit_contract.yaml')
    dump(RESULT/'contract_resolution.json',{'contract_version':contract['schema_version'],'locked_registration_sha256':sha(REG),'rules':contract,'engineering_rule_status':'locked_before_real_candidate_results','synthetic_validation':'logs/'+RUN+'/synthetic_tests.txt','scientific_tolerances_status':'remaining fields explicitly pending; not invented','production_integration_status':'not_implemented_no_clustering_runner'})
    # Sanity/capacity facts use maximum possible descriptors, not fabricated fitted clusters.
    Mmax=50*sum(r['role']=='training' for r in coverage)
    dump(RESULT/'capacity_precheck.json',{'maximum_descriptors_if_all_selected_training_WSI_qualify':Mmax,'actual_valid_descriptors':None,'basis':'20 selected training WSI, at most 50 local clusters each; no fits executed','G':[{'G':g,'necessary_descriptors':10*int(np.ceil(.8*g)),'status':'data_capacity_insufficient_for_current_20_WSI' if Mmax < 10*int(np.ceil(.8*g)) else 'necessary_ceiling_allows_but_actual_capacity_not_evaluated'} for g in [10,20,30,40,50,75,100,150,200]]})
    dump(RESULT/'audit_checks.json',{'checks':checks,'errors':errors,'count':len(checks),'scope':'metadata/cache audit checks; not scientific measurement'})
    dump(RESULT/'run_summary.json',{'schema_version':'contextmotifsurv.v16.audit_run.1.0.0','route_id':reg['route_id'],'run_id':RUN,'registration_id':RUN,'registration_sha256':sha(REG),'audit_complete':True,'input_ready':False,'trial_plan_ready':len(trial)==2,'run_authorized':False,'analysis_authorized':False,'freeze_a_reached':False,'freeze_b_reached':False,'engineering_status':'passed' if not errors else 'audit_complete_with_check_failures','measurement_status':'not_evaluated','data_capacity_status':'full_WSI_input_unknown_high_G150_200_insufficient_at_20_WSI_ceiling','identifiability_status':'not_evaluated','check_count':len(checks),'check_errors':errors,'actual_operations':{'new_pixel_reads':0,'new_wsi_headers':0,'development_wsi_stats':len(coverage),'new_masks_or_qc':0,'new_encoder_extractions':0,'local_fits':0,'global_fits':0,'bootstrap_draws_or_fits':0,'actual_shifts':0,'confirmation_image_or_derived_accesses':0,'cell_or_O_Q_F_null_or_survival_runs':0},'resource_costs':{'dual_scale_extraction':None,'local_K50':None,'full_assignment_descriptor':None,'global_PCA_and_fits':None,'bootstrap':None,'shift':None,'cell_null_nested':None},'output_hashes':{str(p.relative_to(ROOT)):sha(p) for folder in [RESULT,MANIFEST] for p in sorted(folder.glob('*')) if p.is_file()}})
    # Bind every produced table to common metadata via immutable sidecar.
    for folder in [RESULT,MANIFEST]:
        for p in sorted(folder.glob('*.tsv')):
            dump(p.with_suffix('.tsv.metadata.json'),{'schema_version':'contextmotifsurv.v16.audit_table.1.0.0','route_id':reg['route_id'],'algorithm_version':'v16_audit_and_numeric_v1','asset_version':RUN,'registration_id':RUN,'run_id':RUN,'input_manifest_sha256':sha(ROOT/'manifests/role_sources.yaml'),'config_sha256':sha(ROOT/'configs/audit_contract.yaml'),'code_sha256':sha(Path(__file__)),'table_sha256':sha(p),'registration_sha256':sha(REG),'null_serialization':'literal null, never numeric zero'})
    dump(MANIFEST/'output_integrity.json',{'registration_sha256':sha(REG),'files':{str(p.relative_to(ROOT)):sha(p) for folder in [RESULT,MANIFEST] for p in sorted(folder.glob('*')) if p.is_file()}})
    print(json.dumps({'audit_complete':True,'check_count':len(checks),'errors':errors,'input_ready':False,'trial_plan_ready':len(trial)==2,'run_authorized':False},indent=2))


def verify():
    verify_lock()
    inventory=json.loads((MANIFEST/'output_integrity.json').read_text())
    if inventory['registration_sha256']!=sha(REG):
        raise ValueError('registration mutated')
    for p,h in inventory['files'].items():
        if sha(ROOT/p)!=h: raise ValueError('output changed: '+p)
    print(json.dumps({'verification':'all_locked_inputs_code_config_and_output_hashes_match','files':len(inventory['files']),'writes':0}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--lock',action='store_true'); group.add_argument('--execute',action='store_true'); group.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.lock: lock()
    elif args.execute: execute()
    else: verify()
