"""Heldout patient plans, unique physical states, full ledgers and simulations."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from common import read,write,sha,receipt_valid,room,log,now
from scopes import Provider,scope_key,dump,load
from training import final,predict
from operators import plan,execute,same_instance,factors
from matching import scale_fit,extend,covariates
from identification import factor_scale,simulate
from ledger import coefficients,account,symmetric_amount_allocation
from probes import plan as probe_plan,apply as probe_apply
from independent import check_counts,forward
from algorithms.graph_primitives import compare_features

def calibration(provider,fold):
    train=fold['training_ids'];model=final(provider,train,'CT');primary=model['discovery']['triangles']['primary']
    def build():
        measurements=provider.measurements(train,train);fscale=factor_scale(measurements,train,primary)
        rows={}
        if primary:
            for patient in train:
                path=provider.assets/'training_scopes'/provider.code_identity[:16]/fold['scope_id']/'measurements'/patient/'all_source_edge_covariates.pkl.gz'
                rows[patient]=[r for r in load(path) if r['source_state']==primary['source_state']]
        match=scale_fit(rows,train)
        return dict(primary=primary,factor_scale=fscale,match_scale=match,training_ids=train,heldout_used=False,
            response_used_for_scaling=False,matching_input_definitions='original_same_state_physical_P_pair_metadata_49_coordinates')
    return provider.cached(train,'PERTURBATION_CALIBRATION',build)

def save_npz(path,**arrays):
    path=Path(path);temp=path.with_name(path.stem+'.pending.npz');np.savez_compressed(temp,**arrays);temp.replace(path)

def patient(provider,fold,pid):
    assert pid in fold['test_ids'] and pid not in fold['training_ids'];c=provider.c;train=fold['training_ids'];cal=calibration(provider,fold)
    models={kind:final(provider,train,kind) for kind in ['CT','T']};clinical=provider.table([pid]).iloc[0].to_dict()
    directory=provider.assets/'perturbations'/provider.code_identity[:16]/f"fold_{fold['fold']}"/pid;directory.mkdir(exist_ok=True,parents=True)
    inputs=dict(analysis_lock_sha256=sha(provider.root/'locks/ANALYSIS_LOCK.json'),code_identity=provider.code_identity,patient_id=pid,scope_id=fold['scope_id'])
    if receipt_valid(directory/'COMPLETE.json',inputs):
        done=read(directory/'COMPLETE.json');valid=True
        for sid,digest in done['state_receipts'].items():
            receipt=directory/'states'/sid/'COMPLETE.json'
            valid=valid and receipt.is_file() and sha(receipt)==digest and receipt_valid(receipt,read(receipt)['inputs'])
        if valid:return done
    room(c);source=provider.support(pid);labels,runner,distances=provider.labels(train,pid,True);base=source.rebuild(labels,'heldout_original')
    compare_features(provider.measurement(train,pid),base.base_features);wsi=provider.records[pid]['slide_id'];primary=cal['primary']
    p=plan(base,runner,distances,primary,c['protocol'],wsi);p['same_instance']=same_instance(p,base,primary,wsi)
    rows=covariates(base,primary['source_state'],wsi) if primary and p['eligible'] else []
    p['controls']=extend(p,base,rows,cal['match_scale']);p['outer_fold']=fold['fold'];p['training_ids']=train
    write(directory/'MATCH_COVARIATES.json',dict(rows=rows,scale=cal['match_scale'],fold=fold['fold'],patient_id=pid))
    # The plan is fixed before any nonzero state is reconstructed or predicted.
    if (directory/'PLAN.json').exists():
        old=read(directory/'PLAN.json')
        from common import clean
        assert old==clean(p),'Locked original-only plan changed'
    else:write(directory/'PLAN.json',p)
    plan_sha=sha(directory/'PLAN.json');basepred={kind:predict(provider,model,[pid],[base.base_features]) for kind,model in models.items()}
    state_results={};factor_values={};predictions=[];keyset=sorted({k for m in models.values() for k in m['state']['ap_keys']})
    for sid,state in sorted(p['states'].items(),key=lambda pair:(pair[0]!=p['baseline_state_id'],pair[0])):
        folder=directory/'states'/sid;folder.mkdir(parents=True,exist_ok=True);state_inputs=dict(inputs,plan_sha256=plan_sha,state_id=sid)
        receipt=folder/'COMPLETE.json'
        if receipt_valid(receipt,state_inputs):result=read(receipt)
        else:
            room(c);started=time.monotonic();edited,restore=execute(base,state)
            independent_counts=check_counts(edited,primary,keyset);dump(folder/'features.pkl.gz',edited.base_features)
            result=dict(passed=True,inputs=state_inputs,state_id=sid,kind=state['kind'],restore=restore,independent_counts=independent_counts,
                graph_hash=edited.graph_hash,input_hash=edited.input_hash,predictions={},seconds=time.monotonic()-started)
            if primary:result['factors']=factors(edited.base_features,primary['source_state'],primary['recipient_state'])
            files=['features.pkl.gz']
            for kind,model in models.items():
                pred=predict(provider,model,[pid],[edited.base_features]);eta=float(pred['eta'][0]);risk=float(pred['risk730'][0]);eta0=float(basepred[kind]['eta'][0]);risk0=float(basepred[kind]['risk730'][0])
                oracle=forward(model,edited.base_features,clinical)
                assert np.isclose(eta,oracle['eta'],rtol=1e-10,atol=1e-10)
                assert np.isclose(risk,oracle['risk730'],rtol=1e-10,atol=1e-10,equal_nan=True)
                arrays,ledger=account(model,base.base_features,edited.base_features,eta-eta0);file=f'ledger_{kind}.npz';save_npz(folder/file,**arrays);files.append(file)
                result['predictions'][kind]=dict(eta=eta,risk730=risk,risk730_reason=pred['risk730_reason'],delta_eta=eta-eta0,delta_risk730=risk-risk0,
                    independent_eta=oracle['eta'],independent_risk730=oracle['risk730'],ledger=ledger)
            result['artifacts']={f:sha(folder/f) for f in files};write(receipt,result)
            del edited
        state_results[sid]=result
        if primary:factor_values[sid]=result['factors']
        for kind,row in result['predictions'].items():
            predictions.append(dict(patient_id=pid,fold=fold['fold'],model=kind,state_id=sid,kind=result['kind'],
                **{k:v for k,v in row.items() if k!='ledger'},**{k:v for k,v in row['ledger'].items() if k not in ['components','delta_eta']},**row['ledger']['components']))
        write(directory/'PROGRESS.json',dict(at=now(),completed=len(state_results),total=len(p['states'])));log('PATIENT_STATE',patient=pid,complete=len(state_results),total=len(p['states']))
    pd.DataFrame(predictions).to_parquet(directory/'PHYSICAL_RESPONSES.parquet',index=False)
    area=[]
    for alias in p['area_aliases']:
        for kind in models:
            sid=alias.get('state_id');response=state_results[sid]['predictions'][kind] if sid else {}
            area.append(dict(patient_id=pid,fold=fold['fold'],model=kind,**alias,eta=response.get('eta'),risk730=response.get('risk730'),
                delta_eta=response.get('delta_eta'),delta_risk730=response.get('delta_risk730'),risk730_reason=response.get('risk730_reason')))
    pd.DataFrame(area).to_parquet(directory/'AREA_PATHS.parquet',index=False)
    write(directory/'STATE_FACTORS.json',factor_values)
    same=analyze_same_instance(p,models,state_results,directory)
    write(directory/'SAME_INSTANCE.json',same)
    probe_results=conditional(provider,models,pid,fold,base.base_features,directory)
    noise,arrays,summaries,rules,solvers=simulate(pid,p,factor_values,cal['factor_scale']);write(directory/'IDENTIFICATION_DESIGNS.json',noise)
    if noise['available']:
        save_npz(directory/'NOISE_ARRAYS.npz',**arrays)
        pd.DataFrame(summaries).to_parquet(directory/'IDENTIFICATION_PATIENT_SEEDS.parquet',index=False)
        pd.DataFrame(rules).to_parquet(directory/'IDENTIFICATION_RULES.parquet',index=False);write(directory/'GLS_SOLVERS.json',solvers)
    files=[f.name for f in directory.iterdir() if f.is_file() and f.name not in ['COMPLETE.json','PROGRESS.json']]
    result=dict(at=now(),passed=True,inputs=inputs,patient_id=pid,fold=fold['fold'],eligible=p['eligible'],plan_sha256=plan_sha,
        unique_states=len(state_results),all_real_restores=True,independent_counts_and_predictions=True,conditional_probes=probe_results,
        same_instance_status=same['status'],noise_available=noise['available'],state_receipts={sid:sha(directory/'states'/sid/'COMPLETE.json') for sid in state_results},
        artifacts={f:sha(directory/f) for f in files})
    write(directory/'COMPLETE.json',result);return result

def analyze_same_instance(plan,models,state_results,directory):
    target=plan['same_instance']
    if target['status']!='available':return target
    features={corner:load(directory/'states'/sid/'features.pkl.gz') for corner,sid in target['states'].items()};out=dict(target,models={})
    for kind in models:
        preds={corner:state_results[sid]['predictions'][kind] for corner,sid in target['states'].items()}
        Q=preds['00']['eta']-preds['10']['eta']-preds['01']['eta']+preds['11']['eta'];components={}
        for key in preds['00']['ledger']['components']:
            v={s:r['ledger']['components'][key] for s,r in preds.items()};components[key]=v['00']-v['10']-v['01']+v['11']
        assert np.isclose(sum(components.values()),Q,atol=1e-10,rtol=1e-10)
        out['models'][kind]=dict(Q_eta=Q,components=components,states={k:{field:r[field] for field in ['eta','risk730','delta_eta','delta_risk730']} for k,r in preds.items()},risk_additive=False)
    keys=sorted({k for f in features.values() for k in f['type_counts']});out['all_type_count_Q']={str(k):features['00']['type_counts'].get(k,0)-features['10']['type_counts'].get(k,0)-features['01']['type_counts'].get(k,0)+features['11']['type_counts'].get(k,0) for k in keys}
    return out

def conditional(provider,models,pid,fold,baseline,directory):
    # Both models use the same training-selected representation and legal pairs.
    plan=probe_plan(baseline,models['CT']['state']['groups']);write(directory/'CONDITIONAL_PLAN.json',plan);results=[];ledgers=[]
    for kind,model in models.items():
        original=predict(provider,model,[pid],[baseline]);groupmap={tuple(g['composition']):g for g in model['state']['groups']}
        st=model['state'];coefs=coefficients(model)['AP_coefficients'];baseline_raw=original['AP_raw'][0]
        from modeling import ap_raw,ap_transform,logH,risk
        for sid,state in plan['states'].items():
            edited=probe_apply(baseline,state);raw=ap_raw([edited],st['ap_keys'],st['groups'])[0]
            delta=float((raw-baseline_raw)@coefs);eta=float(original['eta'][0])+delta
            try:rr=float(risk(logH(model['baseline'],[eta]))[0])
            except RuntimeError:rr=np.nan
            oracle=forward(model,edited,provider.table([pid]).iloc[0].to_dict());assert np.isclose(eta,oracle['eta'],atol=1e-10,rtol=1e-10)
            parts=symmetric_amount_allocation(model,baseline,edited,groupmap[tuple(state['composition'])]);assert np.isclose(parts['direct'],delta,atol=1e-10,rtol=1e-10)
            group=groupmap[tuple(state['composition'])];bounds=group['training_marginal_ranges'];count=np.array(state['counts']);total=count.sum();D=edited['D_area_mm2'];A=np.log1p(total/D)
            columns=np.r_[group['a_col'],group['x_cols']].astype(int)
            outside=np.any(raw[columns]<st['training_raw_min'][columns]-1e-12) or np.any(raw[columns]>st['training_raw_max'][columns]+1e-12)
            outside=outside or np.any(count/D<bounds['count_density_min']-1e-12) or np.any(count/D>bounds['count_density_max']+1e-12)
            outside=outside or total/D<bounds['total_density_min']-1e-12 or total/D>bounds['total_density_max']+1e-12
            if total:outside=outside or np.any(count/total<bounds['positive_fraction_min']-1e-12) or np.any(count/total>bounds['positive_fraction_max']+1e-12)
            results.append(dict(patient_id=pid,fold=fold['fold'],model=kind,state_id=sid,eta=eta,risk730=rr,delta_eta=delta,
                delta_risk730=rr-float(original['risk730'][0]),symmetric_amount=parts['amount'],symmetric_allocation=parts['allocation'],conditional_input_only=True,
                within_training_marginal_ranges=not outside,range_diagnostic_does_not_guarantee_joint_support=True))
            # Full represented AP coordinates, including zeros; other inputs fixed.
            for j in range(len(raw)):ledgers.append(dict(model=kind,state_id=sid,raw_coordinate=j,before=baseline_raw[j],after=raw[j],coefficient=coefs[j],contribution=(raw[j]-baseline_raw[j])*coefs[j]))
    by_response={(r['model'],r['state_id']):r for r in results};squares={}
    for alias in plan['aliases']:
        if alias['operation']=='square' and alias.get('state_id'):
            key=(tuple(alias['composition']),tuple(alias['square']),alias['k']);squares.setdefault(key,{})[alias['leg']]=alias['state_id']
    square_rows=[]
    for key,legs in squares.items():
        assert set(legs)=={'A_to_C','B_to_D','A_to_B','C_to_D'}
        for kind in models:
            values={leg:by_response[(kind,sid)]['delta_eta'] for leg,sid in legs.items()}
            error=values['A_to_C']-values['B_to_D']-values['A_to_B']+values['C_to_D'];assert abs(error)<1e-10
            square_rows.append(dict(model=kind,composition=key[0],square=key[1],k=key[2],eta_identity_error=error,**values))
    write(directory/'CONDITIONAL_SQUARE_IDENTITIES.json',square_rows)
    pd.DataFrame(results).to_parquet(directory/'CONDITIONAL_RESPONSES.parquet',index=False);pd.DataFrame(ledgers).to_parquet(directory/'CONDITIONAL_LEDGERS.parquet',index=False)
    return dict(unique_states=len(plan['states']),aliases=len(plan['aliases']),physical_graph_realizability_claimed=False,actual_numerical_forwards=len(results))
