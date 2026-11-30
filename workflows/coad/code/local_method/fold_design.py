"""Training calibration and response-free outer evaluation design receipts."""
from .runtime import *
single_threads()
import fcntl
import numpy as np
import pandas as pd
from .stable_state_store import StateStore
from .perturbation_design import triangle_roles,four_arm_design
from .structural_queries import factors,factor_scale,relation_plan
from .same_permission import edge_covariates,matching_scale,controls
from .reusable_geometry import patch_pairs
from .input_probes import pair_catalogue
from .model_identity import fingerprint


def prepare_fold(provider,models,fold,*,destination=None):
    tr=np.asarray(fold['train'],int);te=np.asarray(fold['test'],int);model=models['CT'];target=model['panel']['triangle']['main_target']
    if models['T']['panel']!=model['panel']:raise ValueError('T sensitivity must use the registered CT-selected target panel')
    identity=dict(fold=fold,models={k:dict(model_id=v['model_id'],parameters=fingerprint(v)) for k,v in models.items()},analysis_lock=artifact(provider.lock_path),
                  code={n:sha(Path(__file__).with_name(n)) for n in ['fold_design.py','state_store.py','perturbation_design.py','structural_queries.py','same_permission.py','input_probes.py']})
    out=writable(destination or WORK/'results/fold_designs'/object_sha(identity));out.mkdir(parents=True,exist_ok=True);rp=out/'COMPLETE.json'
    with (out/'run.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if reusable(rp,identity):return out
        if rp.exists():raise ValueError('Committed outer design changed')
        training_ids=[provider.patient_ids[i] for i in tr];calibration=None
        if target:
            af=[];cf=[]
            for i in tr:
                p=provider.physical(tr,int(i),full=True)
                pid=provider.patient_ids[int(i)];dest=out/'training_calibration'/pid;dest.mkdir(parents=True,exist_ok=True)
                ip=dict(fold_design_id=object_sha(identity),measurement=p['receipt']);receipt=dest/'COMPLETE.json'
                if not reusable(receipt,ip):
                    if receipt.exists():raise ValueError('Committed training calibration changed')
                    value=factors(p['root'],p['summary'],target['source_state'],target['fixed_recipient_state'])
                    covariates=edge_covariates(p['task'],patch_pairs(provider.rows[int(i)]),target['source_state'])
                    atomic_json(dest/'factors.json',value);covariates.to_parquet(dest/'matching_pool.parquet',index=False)
                    atomic_json(receipt,dict(passed=True,input=ip,artifacts=[artifact(dest/'factors.json'),artifact(dest/'matching_pool.parquet')],at=now()))
                af.append(read(dest/'factors.json'));cf.append(pd.read_parquet(dest/'matching_pool.parquet'))
                log('training_perturbation_calibration',fold=fold['fold'],patient_id=provider.patient_ids[int(i)],done=len(af),total=len(tr))
            calibration=dict(factor_scale=factor_scale(af,training_ids),matching_scale=matching_scale(cf,training_ids),training_patient_ids=training_ids)
            pd.DataFrame([dict(patient_id=p,**v) for p,v in zip(training_ids,af)]).to_parquet(out/'training_factors.parquet',index=False)
            pd.concat(cf,ignore_index=True).to_parquet(out/'training_matching_pool.parquet',index=False)
        atomic_json(out/'TRAINING_CALIBRATION_LOCK.json',dict(frozen=True,at=now(),target=target,calibration=calibration,outer_response_used=False))
        reports=[];receipts=[]
        for i in te:
            store=StateStore(provider,tr,int(i));path=out/'patients'/(store.row['patient_id']+'.json')
            if path.exists():
                plan=read(path)
                if plan['input']!=dict(fold_design_id=object_sha(identity),baseline_physical_id=store.baseline_id,baseline_receipt=store.base_state['receipt']):raise ValueError('Saved response-free patient design changed')
            else:
                frame=store.frame;root=store.base['root'];ww=pd.read_parquet(root/'parents/windows.parquet').to_dict('records')
                roles=triangle_roles(frame,dict(rows=pd.read_parquet(root/'measurement/loci.parquet').to_dict('records'),windows=ww))
                design=None;relation=None;rl=None;pool_receipt=None
                if target:
                    comp=tuple(target['states']);role=roles.get(comp,{}).get('role_indices',[])
                    design=four_arm_design(frame,store.base['assignment'],target,role,patient_id=store.row['patient_id'],wsi_id=store.row['slide_id'],dictionary_id=model['dictionary_id'],model_id=model['model_id'],baseline_id=store.baseline_id)
                    relation=relation_plan(root,target['source_state'],target['fixed_recipient_state'],store.row['patient_id'],store.row['slide_id'])
                    if design['operable']:
                        pool=edge_covariates(store.base['task'],patch_pairs(store.row),target['source_state']);rl=controls(pool,relation['queries'],calibration['matching_scale'],store.row['patient_id'])
                        pool_path=out/'matching_pools'/(store.row['patient_id']+'.parquet');pool_path.parent.mkdir(parents=True,exist_ok=True);pool.to_parquet(pool_path,index=False);pool_receipt=artifact(pool_path)
                coverage=dict(patient_id=store.row['patient_id'],fold=int(fold['fold']),training_n=len(tr),test_n=len(te),
                              legal_training_candidates=model['panel']['triangle'].get('legal_main_edit_candidates',0),main_target=target,
                              target_present=bool(design and design['target_role_present']),operable=bool(design and design['operable']),
                              actual_tissue_action_at_qmax=bool(design and any(a['changed_pixels']>0 for a in design['aliases'] if a['q']==.025)),
                              all_four_arms_nonempty_at_qmax=bool(design and all(a['changed_pixels']>0 for a in design['aliases'] if a['q']==.025)),
                              same_instance_PCC_available=bool(relation and relation['four_state']),
                              L_supported=bool(rl and rl['L_supported_all_five_seeds']),
                              inoperable_reason='no_legal_training_candidate' if not target else 'source_state_absent' if not design['source_present'] else 'original_PCP_role_absent' if not design['target_role_present'] else None,
                              eligibility_frozen_before_any_response=True)
                plan=dict(input=dict(fold_design_id=object_sha(identity),baseline_physical_id=store.baseline_id,baseline_receipt=store.base_state['receipt']),
                          patient_id=store.row['patient_id'],patient_index=int(i),target=target,coverage=coverage,four_arms=design,relation=relation,same_permission=rl,matching_pool=pool_receipt,
                          original_factors=factors(root,store.base['summary'],target['source_state'],target['fixed_recipient_state']) if target else None,
                          response_used=False,at=now())
                atomic_json(path,plan)
            reports.append(plan['coverage']);receipts.append(artifact(path))
            if plan.get('matching_pool'):receipts.append(plan['matching_pool'])
        catalogs={kind:dict(AP=pair_catalogue(m['increment']['state']['exact_keys']),triangles={g['composition']:pair_catalogue(g['keys']) for g in m['increment']['state']['groups']}) for kind,m in models.items()}
        atomic_json(out/'COUNT_PAIR_CATALOGUE.json',dict(catalogues=catalogs,depends_only_on_frozen_training_panel=True,heldout_response_used=False))
        atomic_json(out/'COVERAGE.json',dict(fold=int(fold['fold']),all_included_test_patients=len(te),training_n=len(tr),legal_candidates=model['panel']['triangle'].get('legal_main_edit_candidates',0),main_target=target,
                      test_operable=sum(r['operable'] for r in reports),test_actual_action_all_four_arms=sum(r['all_four_arms_nonempty_at_qmax'] for r in reports),same_instance_PCC=sum(r['same_instance_PCC_available'] for r in reports),patients=reports,
                      diagnosis_only_no_selection_changes=True,at=now()))
        paths=['TRAINING_CALIBRATION_LOCK.json','COUNT_PAIR_CATALOGUE.json','COVERAGE.json']+(['training_factors.parquet','training_matching_pool.parquet'] if target else [])
        atomic_json(rp,dict(passed=True,frozen=True,input=identity,artifacts=receipts+[artifact(out/n) for n in paths],at=now(),test_responses_used=False))
    return out
