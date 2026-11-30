"""Scope, preprocessing, identities, provenance and artifact hard checks."""
from representation import *
import pyarrow.parquet as pq
import ast
checks=[]
def check(name,value,**kw):
    checks.append(dict(check=name,passed=bool(value),**kw))
    if not value:js(OUT/'F5_HARD_VALIDATION.json',dict(status='failed',checks=checks));raise AssertionError(name)
def main():
    ds=dataset();freeze=read(OUT/'MODEL_FREEZE.json');num=read(OUT/'F5_NUMERIC_VALIDATION.json');check('independent_numerical_replay',num['all_passed'] and num['full_pipeline_state_replays']==701860)
    lock=read(OUT/'DESIGN_LOCK.json');check('config_frozen_in_design',sha(RUN/'protocol/TRIANGLE_CLOSEOUT_CONFIG.json')==lock['config_sha256']);check('types_operations_frozen',sha(RUN/'protocol/TRIANGLE_CLOSEOUT_TYPES.tsv')==lock['type_catalog_sha256'] and sha(RUN/'protocol/TRIANGLE_CLOSEOUT_OPERATIONS.tsv')==lock['pair_catalog_sha256']);check('design_frozen_before_fit',lock['locked_at']<min(x['started_at'] for x in read(OUT/'fit_attempts.json')));check('design_identity_at_model_freeze',sha(OUT/'DESIGN_LOCK.json')==freeze['design_lock_sha256'])
    js(OUT/'DESIGN_LOCK_RESOLVED.json',dict(resolved_at=now(),original_design_lock_sha256=sha(OUT/'DESIGN_LOCK.json'),original_locked_config_sha256=lock['config_sha256'],note='Expands references already locked by byte hash before training; no change to original design',models=CFG['models'],perturbations=CFG['perturbations'],seeds=CFG['seeds'],training_and_heldout_rows={s:{k:ds['scopes'][s][k] for k in ['train','test','inner']} for s in SLOTS},no_result_based_changes=True))
    inners=read(RUN/'inputs/inner_splits.json');offidx=read(RUN/'inputs/offset_index.json');manifest=frame(OUT/'training_manifest.tsv');check('manifest_only_authorized_fits',len(manifest)==156 and set(manifest.new_or_reused)=={'new'} and set(manifest.representation)==set(REPS));models=frame(OUT/'model_index.tsv');check('12_final_models',len(models)==12)
    # Every actual AP fit uses the exact corresponding original offset and training preprocessing.
    for r in manifest.itertuples():
        b=load(r.asset_path);st=b['state'];slot=int(r.slot);isinner=r.fit_stage=='inner'
        if isinner:
            j=int(Path(r.asset_path).name.split('_inner')[1].split('_')[0]);scope=inners[str(slot)]['splits'][j];rows=np.array(scope['train']);val=np.array(scope['validation']);receipt=load(offidx[str(slot)][r.background][j]['receipt_path']);offset=receipt['train_offset']
        else:
            rows=np.array(ds['scopes'][slot]['train']);val=np.array(ds['scopes'][slot]['test']);offset=load(C23/f'models/final/s{slot}/{r.background}_OLD9.pkl')['training_offset']
        check('exact_fit_rows_and_offsets',np.array_equal(b['training_rows'],rows) and np.array_equal(b['validation_rows'],val) and np.array_equal(b['training_offset'],offset),path=r.asset_path)
        check('scope_hash_manifest',r.training_rows_hash==rh(rows) and r.validation_rows_hash==rh(val) and r.offset_hash==ah(offset))
        raw=raw_matrix(ds,st['groups']);old=legacy_state(ds['raw9'],rows);check('original18_preprocessing_identity',np.array_equal(st['original18_keep'],old['keep']))
        for g in st['groups']:
            mass=g['counts'][rows].sum(0);check('fit_training_pi_only',np.allclose(g['pi'],mass/mass.sum(),rtol=0,atol=1e-14));a=g['a_col'];at=np.flatnonzero(st['keep']==a)[0];sd=raw[rows,a].std();sd=sd if sd>1e-12 else 1.;check('fit_amount_center_scale',abs(st['mean'][at]-raw[rows,a].mean())<=1e-14 and abs(st['scale'][at]-sd)<=1e-14)
            if len(g['x_cols']):
                xx=raw[np.ix_(rows,g['x_cols'])];mu=xx.mean(0);scale=np.sqrt(xx.var(0).mean());scale=scale if scale>1e-12 else 1.;positions=[np.flatnonzero(st['keep']==j)[0] for j in g['x_cols']];check('fit_common_X_center_scale',np.allclose(st['mean'][positions],mu,rtol=0,atol=1e-14) and np.allclose(st['scale'][positions],scale,rtol=0,atol=1e-14))
        check('fit_zero_design_constraints',np.all(b['beta'][st['zero_design_positions']]==0))
        check('frozen_fit_hash',sha(r.asset_path)==r.asset_sha256)
    scores=frame(OUT/'inner_selection.tsv')
    for info in models.itertuples():
        z=scores[(scores.slot==info.slot)&(scores.background==info.background)&(scores.representation==info.representation)];z=z[z.inner.astype(str)!='selection'];matrix=np.array([[z[(z.lambda_value==lam)&(z.inner.astype(str)==str(j))].C730.iloc[0] for j in range(3)] for lam in LAM]);mean=matrix.mean(1);best=max(range(4),key=lambda j:(mean[j],LAM[j]));diff=matrix[best]-matrix;se=diff.std(1,ddof=1)/np.sqrt(3);eligible=diff.mean(1)<=se+1e-12;chosen=max(np.flatnonzero(eligible),key=lambda j:LAM[j]);check('independent_oneSE_selector',info.lambda_value==LAM[chosen])
    trace=frame(OUT/'instance_trace.tsv');cat=frame(OUT/'candidate_types.tsv');check('complete107_type_trace',len(trace)==107 and trace.instance_status.eq('verified_unedited_original').all());check('only9_new_open_records',int(cat.new_open_type.sum())==9 and cat[cat.new_open_type].canonical_key.nunique()==4)
    for r in trace.itertuples():
        x=read(RUN/r.trace_json);check('trace_training_scope',r.row_index in ds['scopes'][r.slot]['train'] and r.row_index not in ds['scopes'][r.slot]['test']);check('trace_identity',x['canonical_identity_verified'] and r.canonical_identity_verified)
        if '0' in r.canonical_key.split('|')[1]:check('new_open_original_coordinates',bool(x['node_coordinate_witnesses']) and len(x['node_coordinate_witnesses'])==3 and x['graph_edits']==x['tissue_edits']==0)
    # Reconstruct unique changed model inputs independently from the saved count states.
    expected={};counts=frame(OUT/'prediction_counts.tsv')
    for info in models.itertuples():
        b=load(info.path);st=b['state'];base=transform110(b['original_raw'],st);sets={r:set() for r in ['heldout','training']}
        for g in st['groups']:
            if not g['target']:continue
            sf=pq.read_table(OUT/'input_states.parquet',filters=[('slot','=',info.slot),('composition','=',g['composition'])]).to_pandas();i=sf.row_index.to_numpy(int);n=np.vstack(sf.counts_after);N=n.sum(1);A=np.log1p(N/ds['D'][i]);p=np.divide(n,N[:,None],out=np.tile(g['pi'],(len(n),1)),where=N[:,None]>0);raw=b['original_raw'][i].copy();raw[:,g['a_col']]=A
            if len(g['x_cols']):raw[:,g['x_cols']]=A[:,None]*((p-g['pi'])@g['H'])
            xx=transform110(raw,st)
            for row,x,role in zip(i,xx,sf.role):
                if np.array_equal(x,base[row]):continue
                sets[role].add(hashlib.sha256(np.asarray([row],dtype='<i8').tobytes()+np.ascontiguousarray(x).tobytes()).hexdigest())
        for role in sets:
            c=counts[(counts.model_identity==info.model_identity)&(counts.role==role)].iloc[0];check('independent_unique_nonzero_input_count',len(sets[role])==c.new_nonzero_input_predictions,model=info.model_identity,role=role,count=len(sets[role]))
    A=frame(OUT/'A_EVALUATION.tsv');check('A_scope185_fixed_weights',all(len(z)==3 and abs(z.fixed_fold_weight.sum()-1)<=1e-12 and z.heldout_n.sum()==185 for _,z in A.groupby(['background','representation'])))
    aq=frame(OUT/'A_paired_comparisons.tsv');check('A_paired_replicates',aq.valid_replicates.between(1,2000).all() and set(aq.resampling)=={'patient','source'})
    for path in (RUN/'code').glob('*.py'):ast.parse(path.read_text())
    js(OUT/'F5_HARD_VALIDATION.json',dict(status='passed',all_passed=True,completed_at=now(),check_count=len(checks),checks=checks,full_pipeline_replays=num['full_pipeline_state_replays'],numerical_check_count=num['check_count'],max_numerical_error=max(num['max_errors'].values()),new_backbone_fits=0,additional_scientific_fits=0,instance_trace_complete=True,planned_scope_executed=True));say('F5_HARD_COMPLETE',checks=len(checks))
if __name__=='__main__':main()
