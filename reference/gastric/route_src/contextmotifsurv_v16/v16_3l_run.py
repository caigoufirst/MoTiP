"""Only the registered L local windows; no global runner or automatic extension."""
import json,math,time
from pathlib import Path
import numpy as np
import pandas as pd
from . import v16_3l_runtime as c

def check_lock():
    import hashlib
    lock=json.loads((c.MANIFEST/'window_lock.json').read_text())
    for name,digest in lock['sha256'].items():
        assert hashlib.sha256((c.MANIFEST/name).read_bytes()).hexdigest()==digest,('frozen_manifest_changed',name)
    return lock

def task_run(task_id):
    from .v16_3l_geometry import ParentSupport,build
    check_lock()
    tasks=pd.read_csv(c.MANIFEST/'inputs_24.tsv',sep='\t',keep_default_na=False)
    t=tasks[tasks.task_id.eq(task_id)]
    assert len(t)==1
    task=t.iloc[0].to_dict()
    windows=pd.read_csv(c.MANIFEST/'windows_36.tsv',sep='\t',keep_default_na=False)
    windows=windows[windows.patient_id.eq(task['patient_id'])]
    assert len(windows)<=12
    support=ParentSupport(task);receipts=[]
    for w in windows.to_dict('records'):
        out=c.RESULT/'windows'/w['window_id']/task['arm']/task['variant']
        receipt=out/'complete.json'
        if receipt.exists():
            old=json.loads(receipt.read_text());assert old['status']=='complete'
            receipts.append(old);continue
        out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
        g,labels,patches,occurrences=build(task,w,support=support)
        for name,array in [('parent_labels.npy',labels),('patch_labels.npy',patches)]:
            with (out/(name+'.tmp')).open('wb') as stream:np.save(stream,array)
            (out/(name+'.tmp')).replace(out/name)
        occurrences.to_parquet(out/'occurrences.tmp.parquet',index=False)
        (out/'occurrences.tmp.parquet').replace(out/'occurrences.parquet')
        c.write_json(out/'graph.json',g)
        row={'UTC':c.now(),'status':'complete','window_id':w['window_id'],'task_id':task_id,
             'patient_id':task['patient_id'],'arm':task['arm'],'variant':task['variant'],
             'parent_nodes':len(g['nodes']),'C':g['completeness']['C'],'P':g['completeness']['P'],
             'D_area_px':g['support_area_px'],'occurrences':len(occurrences),
             'node_subset_upper_bound':g['all_subset_upper_bound'],
             'wall_seconds':time.monotonic()-started,'output_dir':str(out)}
        c.write_json(receipt,row);receipts.append(row)
        print(json.dumps(row),flush=True)
    c.write_json(c.RESULT/'configuration_receipts'/(task_id.replace('/','__')+'.json'),
                 {'task_id':task_id,'status':'complete','windows':len(receipts),'receipts':receipts})
    return receipts

def driver():
    check_lock()
    verification=json.loads((c.RESULT/'verification/parent_contract.json').read_text())
    assert verification['all_checks_passed'] and verification['parent_contract_configurations']==24 and verification['baseline_conservation_configurations']==6
    assert json.loads((c.RESULT/'verification/geometry_synthetic.json').read_text())['status']=='passed'
    tasks=pd.read_csv(c.MANIFEST/'inputs_24.tsv',sep='\t',keep_default_na=False)
    results=[]
    for patient in ('TCGA-3M-AB47','TCGA-BR-7703','TCGA-CD-8524'):
        jobs=[]
        for task in tasks[tasks.patient_id.eq(patient)].to_dict('records'):
            code='from contextmotifsurv_v16.v16_3l_runtime import execute\nfrom contextmotifsurv_v16.v16_3l_run import task_run\nexecute('+repr('build/'+task['task_id'])+',lambda:task_run('+repr(task['task_id'])+'))'
            jobs.append((task['task_id'],code))
        receipts=c.pool(jobs,workers=8);results.extend(receipts)
        if any(r['returncode'] for r in receipts):raise RuntimeError('same-configuration recovery needed; see attempt records')
    return summarize()

def summarize():
    check_lock()
    tasks=pd.read_csv(c.MANIFEST/'inputs_24.tsv',sep='\t',keep_default_na=False)
    windows=pd.read_csv(c.MANIFEST/'windows_36.tsv',sep='\t',keep_default_na=False)
    rows=[];types=[]
    for w in windows.to_dict('records'):
        arm_support={}
        for t in tasks[tasks.patient_id.eq(w['patient_id'])].to_dict('records'):
            out=c.RESULT/'windows'/w['window_id']/t['arm']/t['variant']
            r=json.loads((out/'complete.json').read_text());g=json.loads((out/'graph.json').read_text())
            labels=np.load(out/'parent_labels.npy',mmap_mode='r')
            mask=labels>=0
            if t['variant'] in arm_support:assert np.array_equal(mask,arm_support[t['variant']])
            else:arm_support[t['variant']]=mask
            assert len(g['nodes'])<=25 and sum(g['nodes'].values())==np.count_nonzero(mask)
            assert r['occurrences']<=g['all_subset_upper_bound']<=7800
            occ=pd.read_parquet(out/'occurrences.parquet')
            assert len(occ)==r['occurrences'] and occ.occurrence_key.nunique()==len(occ)
            for o in occ.itertuples(index=False):
                ids=json.loads(o.parent_ids_json)
                assert sum(g['nodes'][str(n)] for n in ids)==o.footprint_area_px
                canonical=json.loads(o.canonical_json)
                assert t['state_assignment_id'] in canonical['state_schema']
            rows.append({**r,'stratum':w['stratum'],'old_K_node_pairs':w['old_K_node_pairs']})
            if len(occ):
                tab=occ.groupby(['view','node_count','shape','type_key','canonical_json'],dropna=False).size().reset_index(name='occurrences')
                for rec in tab.to_dict('records'):types.append({**rec,'arm':t['arm'],'patient_id':t['patient_id'],'variant':t['variant'],'window_id':w['window_id']})
    ledger=pd.DataFrame(rows);assert len(ledger)==len(windows)*8==288
    ledger.to_csv(c.RESULT/'task_ledger.tsv',sep='\t',index=False)
    pd.DataFrame(types).to_parquet(c.RESULT/'window_type_counts.parquet',index=False)
    summary={'UTC':c.now(),'status':'complete','positions':len(windows),'local_graphs':len(rows),
             'configuration_count':24,'parent_node_observations':int(ledger.parent_nodes.sum()),
             'C_edge_observations':int(ledger.C.sum()),'P_edge_observations':int(ledger.P.sum()),
             'window_motif_occurrences':int(ledger.occurrences.sum()),
             'exact_node_subset_upper_bound':int(ledger.node_subset_upper_bound.sum()),
             'maximum_parent_nodes_per_window':int(ledger.parent_nodes.max()),
             'empty_D_graphs':int(ledger.D_area_px.eq(0).sum()),'single_parent_graphs':int(ledger.parent_nodes.eq(1).sum()),
             'no_edge_graphs':int((ledger.C+ledger.P).eq(0).sum()),'input_unknown_graphs':0,
             'old_G_D_identical_in_all_144_physical_windows':True,
             'full_WSI_graphs_built':0,'loci_built':0,'sum_area_is_independent_exposure':False}
    c.write_json(c.RESULT/'build_summary.json',summary)
    return summary
