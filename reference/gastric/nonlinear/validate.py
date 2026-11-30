#!/usr/bin/env python3
"""Verify saved answers, aggregation and intervals; no inference or fitting."""
from pathlib import Path
import numpy as np,json,csv
from html.parser import HTMLParser
from bench import ROOT,read,save,rows,table,sha,check_sources,now
def main():
    check_sources();pl=read(ROOT/'inputs/results/PATIENT_LOCK.json');patients=pl['full30'];source=pl['patient_sources']
    teachers=rows(ROOT/'inputs/inputs/historical/TEACHERS.tsv');families=[t['family'] for t in teachers]
    truth=np.sign([float(t['bT']) for t in teachers]).astype(int)
    w=np.array([.2/families.count(t) for t in families])
    fw=np.array([(1/3)/families.count(t) if t in ['abundance','low_order','null'] else 0 for t in families])
    with np.load(ROOT/'datasets/REPLICATE_METRICS.npz') as f:
        stored=f['values'].copy();methods=list(f['methods']);maps=list(f['maps']);sigmas=f['sigmas'].copy()
    rebuilt=np.full_like(stored,np.nan);checks=0;classification_checked=0;max_delta=0.
    designs={r['record_id']:r for r in rows(ROOT/'results/DESIGNS.tsv')}
    for pi,p in enumerate(patients):
        sets={}
        with np.load(ROOT/'datasets'/p/'RECOVERY.npz') as f:
            for idx,rid in enumerate(f['record_ids']):
                d=designs[str(rid)];a=f['T_answers'][idx];ident=f['identifiable'][idx]
                val=np.empty((8,5,512))
                for si,sigma in enumerate(sigmas):
                    b=f['beta_mean'][idx,2,:,None]+sigma*f['beta_noise_unit'][idx,2]
                    se=sigma*np.sqrt(max(f['V'][idx,2,2],0))
                    lo=b-1.959963984540054*se;hi=b+1.959963984540054*se
                    ref=np.full(b.shape,2,dtype=np.int8)
                    ref[lo>.001]=1;ref[hi<-.001]=-1;ref[(lo>=-.001)&(hi<=.001)]=0
                    if not ident[2]:ref[:]=3
                    assert np.array_equal(a[si],ref),(rid,si,'saved answer mismatch')
                    classification_checked+=a[si].size
                    val[si,0]=w@(a[si]==truth[:,None]);val[si,1]=w@(np.isin(a[si],[-1,0,1]))
                    val[si,2]=fw@(np.isin(a[si],[-1,1]));val[si,3]=w@(a[si]==2);val[si,4]=w@(a[si]==3)
                sets.setdefault((d['map'],d['method']),[]).append(val);checks+=1
            assert np.array_equal(f['scales'],[.08899668850680147,1.1976561438680182,.1621315192743764])
        for (form,method),arr in sets.items():rebuilt[pi,maps.index(form),methods.index(method)]=np.mean(arr,axis=0)
    assert checks==670 and classification_checked==41164800
    assert np.allclose(rebuilt,stored,atol=1e-14,rtol=0,equal_nan=True)
    assert np.isfinite(rebuilt[:,:,:3]).all()
    # Sum correctness curves using explicit trapezoid segments, independent of production np.trapezoid.
    x=np.log10(sigmas[1:]);areas=np.zeros((30,2,4,512))
    for j in range(6):areas+=(rebuilt[:,:,:,j+1,0]+rebuilt[:,:,:,j+2,0])*(x[j+1]-x[j])/2/(x[-1]-x[0])
    ci_checks=0;FPRchecks=0;gates=[];contrast_rows=[]
    orig=rows(ROOT/'results/PRIMARY_ESTIMATES.tsv');origF=rows(ROOT/'results/FPR_GATES.tsv')
    for comp,mi in [('M-W',1),('M-R',2),('M-L',3)]:
        with np.load(ROOT/'inputs/datasets'/('BOOTSTRAP_'+comp+'.npz')) as f:
            ids=list(f['patient_ids']);weights=[f[k].astype(float) for k in ['patient_weights','cluster_patient_weights']]
        pix=[patients.index(p) for p in ids]
        def ci(d):
            return [np.quantile((a*d[None,:]).sum(axis=1)/a.sum(axis=1),[.0125,.9875]) for a in weights]
        for scope,fi in [('combined',None),('SAT',0),('INT',1)]:
            a=areas[pix].mean(axis=1) if fi is None else areas[pix,fi];delta=(a[:,0]-a[:,mi]).mean(axis=-1)
            intervals=ci(delta);r=next(r for r in orig if r['comparison']==comp and r['scope']==scope)
            for v,k in [(delta.mean(),'difference'),(a[:,0].mean(),'M_score'),(a[:,mi].mean(),'comparator_score'),
                       (intervals[0][0],'patient_lo'),(intervals[0][1],'patient_hi'),(intervals[1][0],'source_lo'),(intervals[1][1],'source_hi')]:
                err=abs(v-float(r[k]));max_delta=max(max_delta,float(err));assert err<1e-12,(comp,scope,k,err);ci_checks+=1
            if scope=='combined':combined_intervals=intervals
        fpass=True
        for fi,form in enumerate(maps):
            for si,sigma in enumerate(sigmas[1:],1):
                delta=(rebuilt[pix,fi,0,si,2]-rebuilt[pix,fi,mi,si,2]).mean(axis=-1)
                ints=ci(delta);r=next(r for r in origF if r['comparison']==comp and r['map']==form and float(r['sigma'])==sigma)
                for val,key in [(delta.mean(),'FPR_diff'),(ints[0][0],'patient_lo'),(ints[0][1],'patient_hi'),(ints[1][0],'source_lo'),(ints[1][1],'source_hi')]:
                    assert abs(float(r[key])-val)<1e-12
                fpass &= ints[0][1]<=.05 and ints[1][1]<=.05;FPRchecks+=1
        gain=comp!='M-L' and all(c[0]>0 for c in combined_intervals) and fpass and len(ids)>=20 and len(set(source[p] for p in ids))>=3
        old=next(r for r in rows(ROOT/'results/SCIENTIFIC_GAIN_GATES.tsv') if r['comparison']==comp)
        assert str(bool(gain))==old['registered_gain_supported']
        gates.append(dict(comparison=comp,registered_gain_supported=bool(gain)))
    check_sources()
    for r in rows(ROOT/'paper_draft/SOURCES.tsv'):
        assert sha(ROOT/'paper_draft'/r['local'])==r['sha256']
        if Path(r['source']).exists():assert sha(r['source'])==r['sha256']
    for rel,h in read(ROOT/'protocol/ENGINEERING_LOCK.json')['files'].items():assert sha(ROOT/rel)==h
    total=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    assert total<1000000000,total
    review=read(ROOT/'clinician_review/CASE_SELECTION_LOCK_TEMPLATE.json');assert review['no_case_selected'] and review['no_doctor_contacted']
    done=read(ROOT/'results/SCIENTIFIC_COMPLETE.json')
    assert all(done[k]==0 for k in ['new_patients','new_masks','new_graphs','OS_model_forwards','survival_fits','representation_fits','auxiliary_response_predictor_fits'])
    manifest=[]
    exclude={'results/VALIDATION_COMPLETE.json','results/DATASET_MANIFEST.tsv'}
    for p in sorted(ROOT.rglob('*')):
        rel=str(p.relative_to(ROOT))
        if p.is_file() and rel not in exclude and '__pycache__' not in rel:
            manifest.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
    table(ROOT/'results/DATASET_MANIFEST.tsv',manifest)
    save(ROOT/'results/VALIDATION_COMPLETE.json',dict(at=now(),status='passed',
      verification='Separate code reclassified every saved scalar T answer from beta mean/unit noise and independently reaggregated metrics/intervals/gates',
      decoded_designs_checked=checks,scalar_T_answers_checked=classification_checked,interval_point_checks=ci_checks,
      FPR_rows_checked=FPRchecks,max_summary_numeric_error=max_delta,
      original_44_source_hashes_unchanged=True,original_scientific_lock_unchanged=True,
      engineering_corrections_preserved=2,original_integer_answer_requirement_unchanged=True,
      new_physical_or_OS_model_experiments=0,new_simulated_nonlinear_experiments=2,
      unique_nonlinear_GLS_designs=670,total_GLS_preparations_including_failed_attempts=881,
      manifest_files=len(manifest),manifest_sha256=sha(ROOT/'results/DATASET_MANIFEST.tsv'),directory_bytes=total,
      registered_gates=gates,external_and_doctor_validation='not_started',stop='bounded run complete'))
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.links=[]
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('href','src'):self.links.append(v)
    for name in ['RESULTS.html','clinician_review/PLAN.html']:
        p=ROOT/name;parser=Links();parser.feed(p.read_text())
        for href in parser.links:
            if not href.startswith(('http','#')):assert (p.parent/href).exists(),href
    print(json.dumps({'status':'passed','files':len(manifest),'answers_verified':classification_checked,'max_summary_error':max_delta,'gates':gates}))
if __name__=='__main__':main()

