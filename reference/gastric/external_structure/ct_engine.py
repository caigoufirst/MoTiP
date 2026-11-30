"""Gated CT saved-input forwards, complete additive ledgers and CT ranges."""
from frozen_api import *
from ct_decomposition import decompose
migrate('input_support.py',['vectors','audit'])
from frozen_api import vectors,audit
BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags','clinical_fixed']
def clinical_raw(co,state):
    return np.column_stack([co.age.fillna(state['median']),co.male,*[co.stage.eq(s) for s in ['II','III','IV','unknown']],co.age.isna()]).astype(float)
def clinical_state(ds,b):
    bone=load(b['bone_path']);assert 'generators' in bone['features'],'CT requires its full clinical generator'
    cl=load(Path(bone['context'])/'clinical.pkl')['base'];st=cl['state']
    raw=clinical_raw(ds.co,st)[0];z=(raw[st['ids']]-st['mean'])/st['scale']
    return raw,z,cl
def prepare_ranges():
    old=load(EXT/'inputs/frozen_input_ranges.pkl');bounds={k:[{a:v for a,v in c.items() if a!='raw_training'} for c in cs] for k,cs in old.items() if k.startswith('CT/')}
    locked=read(SOURCE/'historical_runtime/inputs_manifest.json')['inputs'];cohort_path=CFG['sources']['cohort'];assert sha(cohort_path)==locked[cohort_path]['sha256']
    cohort=frame(cohort_path).sort_values('row_index').reset_index(drop=True)
    ds=schema(dict(age=np.nan,male=0,stage='unknown'),1);sources=[]
    for key,b in ds.bundles.items():
        if key[1]!='CT':continue
        identity='CT/'+key[2]+'/slot25';_,_,cl=clinical_state(ds,b);st=cl['state'];tr=b['training_rows']
        if 'training_rows' in st:assert np.array_equal(st['training_rows'],tr)
        z=(clinical_raw(cohort,st)[:,st['ids']]-st['mean'])/st['scale']
        assert np.isfinite(z[tr]).all()
        bounds[identity].append(dict(component='clinical_standardized',lo=z[tr].min(0),hi=z[tr].max(0),consumed=np.ones(z.shape[1],bool)))
        bone=load(b['bone_path']);p=Path(bone['context'])/'clinical.pkl';sources.append(dict(model_identity=identity,clinical_parameter_path=str(p),clinical_parameter_sha256=sha(p),cohort_path=CFG['sources']['cohort'],cohort_sha256=sha(CFG['sources']['cohort']),training_rows_sha256=ah(tr),clinical_retained_columns=st['ids'].tolist(),external_refits=0))
    dump(RUN/'protocol/FROZEN_CT_INPUT_RANGES.pkl',bounds);js(RUN/'results/CLINICAL_RANGE_PROVENANCE.json',sources)
    return bounds
def range_prediction(p,z):
    return dict(p,bone=dict(p['bone'],parts=p['bone']['parts']+[dict(standardized=z)]))
def saved_result(row):
    return RUN/'datasets/predictions'/hashlib.sha256(row['science_prediction_key'].encode()).hexdigest()
def mapped_clinical(mapping):
    age=mapping['age_years']
    if age in ['',None,'NA']:
        assert str(mapping.get('age_is_true_missing','')).lower() in ['true','1'],'semantic unknown cannot be imputed'
        age=np.nan
    else:age=float(age)
    return dict(age=age,male=int(mapping['male_known_mapping']),stage=mapping['stage'])
@lru_cache(maxsize=1)
def patient_schema(pid,age,male,stage,total_pixels):
    ds=schema(dict(age=age,male=male,stage=stage),total_pixels);ds.external_patient_id=pid;return ds
def one(row,mapping,baseline,ranges):
    pid=row['patient_id'];folder=saved_result(row);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
    assert row['status']=='verified' and sha(row['features_path'])==row['feature_file_sha256']
    feat=load(row['features_path']);assert feature_hash(feat)==row['input_hash']
    cl=mapped_clinical(mapping);ds=patient_schema(pid,cl['age'],cl['male'],cl['stage'],row['total_support_pixels'])
    model=row['model_identity'];b=ds.bundles[(25,'CT',model.split('/')[1])];raw,z,_=clinical_state(ds,b)
    kind='original_CT' if row['kind']=='original' else 'nonzero_CT'
    try:p=predict(ds,feat,model,kind,row['science_prediction_key'])
    except (OSError,TimeoutError) as ex:
        # At most one same-input transient retry, globally <=48. Numeric or
        # semantic failures are never automatically retried or tolerance-relaxed.
        event('transient_failure',kind,identity=row['science_prediction_key'],error=repr(ex))
        p=predict(ds,feat,model,'retry',row['science_prediction_key'])
    dump(folder/'prediction.pkl',p)
    if row['kind']=='original':
        p0=p;block=dict.fromkeys(BLOCKS,0.);coords=[]
    else:
        p0=load(baseline/'prediction.pkl')
        operation='G_C02_BC_CP' if model.split('/')[1]=='EXT16' else 'G_TRI_REGISTERED'
        if row['kind']=='input_transfer' and row['state_id'].endswith('CP03_BC'):
            terms=(p['raw']-p0['raw'])*ds.rawcoef(b,len(p['raw']));block=dict.fromkeys(BLOCKS,0.);block['other_AP_or_composition']=float(terms.sum())
            coords=[dict(block='other_AP_or_composition',coordinate='AP_raw_'+str(j),raw_before=float(p0['raw'][j]),raw_after=float(p['raw'][j]),delta_eta=float(terms[j])) for j in np.flatnonzero(p['raw']!=p0['raw'])]
            assert all(np.array_equal(a['standardized'],bb['standardized']) for a,bb in zip(p0['bone']['parts'],p['bone']['parts']))
        else:block,coords,_=attribution(ds,b,p0,p,operation)
        assert float(np.asarray(p['bone']['clinical_fixed']).ravel()[0])==float(np.asarray(p0['bone']['clinical_fixed']).ravel()[0])
        assert block['clinical_fixed']==0
    decomposition=decompose(p,model)
    delta=p['eta']-p0['eta'];assert abs(delta-(decomposition['tissue_eta']-decompose(p0,model)['tissue_eta']))<=1e-10
    err=abs(sum(block.values())-delta);assert err<=1e-10
    rcoords,summary=audit(model,range_prediction(p0,z),range_prediction(p,z),ranges,row['state_id'],pid)
    table(folder/'COORDINATE_LEDGER.parquet',coords,columns=None if coords else ['block','coordinate','delta_eta']);table(folder/'RANGE_COORDINATES.parquet',rcoords)
    response=dict(patient_id=pid,state_id=row['state_id'],kind=row['kind'],status='complete',model_identity=model,input_hash=row['input_hash'],clinical_mapping_sha256=sha(RUN/'CLINICAL_MAPPING_VALIDATED.tsv'),evidence_identity='table_mapped_CT',source_semantics_confirmed=False,eta=p['eta'],tissue_eta=decomposition['tissue_eta'],clinical_offset=decomposition['clinical_offset'],additive_reconstruction_error=decomposition['additive_reconstruction_error'],risk730=p['risk730'],survival=json.dumps(np.asarray(p['survival']).ravel().tolist()),delta_eta=delta,delta_risk730_pp=100*(p['risk730']-p0['risk730']),ledger_error=err,**block)
    done=dict(at=now(),passed=True,response=response,range_summary=summary,prediction_sha256=sha(folder/'prediction.pkl'),feature_input_sha256=row['feature_file_sha256'],clinical_raw=raw,clinical_standardized=z,source_state_path=row['folder'])
    js(folder/'COMPLETE.json',done);return clean(done)
def main():
    gate=read(RUN/'locks/MAPPING_LOCK.json')['branches']['CT'];manifest=rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv');m={r['patient_id']:r for r in rows(RUN/'CLINICAL_MAPPING_VALIDATED.tsv')};records=[];range_rows=[];fail=[];completed={}
    if gate['eligible'] is True:
        ranges=load(RUN/'protocol/FROZEN_CT_INPUT_RANGES.pkl')
        for row in manifest:
            if row['model_identity']=='none_A_only':continue
            if row['patient_id'] not in gate['patients_admitted']:
                records.append(dict(patient_id=row['patient_id'],state_id=row['state_id'],kind=row['kind'],model_identity=row['model_identity'],input_hash=row['input_hash'],status='pending_source_semantics',eta=None,risk730=None,survival=None,delta_eta=None,delta_risk730_pp=None,ledger_error=None,**dict.fromkeys(BLOCKS,None)))
                range_rows.append(dict(patient_id=row['patient_id'],mask_id=row['state_id'],model_identity=row['model_identity'],status='pending_source_semantics',both_before_after_within_range=None));continue
            key=row['science_prediction_key']
            if key in completed:
                accepted=copy.deepcopy(completed[key]);accepted['response']['state_id']=row['state_id'];accepted['response']['kind']=row['kind'];accepted['range_summary']['mask_id']=row['state_id'];records.append(accepted['response']);range_rows.append(accepted['range_summary']);continue
            try:
                baseline=next(r for r in manifest if r['patient_id']==row['patient_id'] and r['kind']=='original' and r['model_identity']==row['model_identity'])
                result=one(row,m[row['patient_id']],saved_result(baseline),ranges);completed[key]=result;records.append(result['response']);range_rows.append(result['range_summary'])
            except Exception as ex:
                import traceback
                fail.append(dict(patient_id=row['patient_id'],state_id=row['state_id'],model_identity=row['model_identity'],status='technical_failure_NA',error=repr(ex),traceback=traceback.format_exc()))
    else:
        for row in manifest:
            if row['model_identity']!='none_A_only':
                records.append(dict(patient_id=row['patient_id'],state_id=row['state_id'],kind=row['kind'],model_identity=row['model_identity'],input_hash=row.get('input_hash'),status='pending_source_semantics',eta=None,risk730=None,survival=None,delta_eta=None,delta_risk730_pp=None,ledger_error=None,**dict.fromkeys(BLOCKS,None)))
                range_rows.append(dict(patient_id=row['patient_id'],mask_id=row['state_id'],model_identity=row['model_identity'],status='pending_source_semantics',both_before_after_within_range=None,before_any_outside=None,after_any_outside=None,newly_any_outside=None,full_input_dimensions=None))
    columns=['patient_id','state_id','kind','model_identity','status','eta','risk730','delta_eta','delta_risk730_pp','clinical_fixed']
    table(RUN/'ORIGINAL_PREDICTIONS_CT.tsv',[r for r in records if r['kind']=='original'],columns=None if records else columns)
    table(RUN/'CT_RISK_BLOCKS.tsv',[r for r in records if r['kind']!='original'],columns=None if records else columns)
    table(RUN/'CT_RANGE_SUMMARY.tsv',range_rows,columns=None if range_rows else ['patient_id','state_id','model_identity','status','both_before_after_within_range'])
    table(RUN/'results/CT_TECHNICAL_FAILURES.tsv',fail,columns=None if fail else ['patient_id','state_id','model_identity','status','error'])
    stage('Z2','CT_saved_input_tasks_complete' if gate['eligible'] is True else 'CT_pending_source_semantics_preparation_complete',CT_gate=gate['status'],new_graphs=0,scientific_original_predictions=sum(r['response']['kind']=='original' for r in completed.values()),scientific_nonzero_predictions=sum(r['response']['kind']!='original' for r in completed.values()),technical_failures=len(fail))
if __name__=='__main__':main()
