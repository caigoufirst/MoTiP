"""Fixed sixteen-worker cohort production; independent cell resources."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import html
import json
import os
import sqlite3
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import common as c
from .inputs import TaskContext, build_parents
from .resources import write_credit, usage, runtime_snapshot

def register_runtime():
    import psutil
    from .resources import disk_capacity
    p=psutil.Process()
    runtime_snapshot('production_start')
    documents=('V16_TISSUE_CELL_MOTIF_TWO_STAGE_PROGNOSIS_PLAN_20260921.md',
        'V16_TISSUE_MOTIF_FULL_COHORT_WORK_ORDER_20260921.md',
        'V16_3O_FIXED_BASELINE_CATALOGUE_CONTRACT.md',
        'V16_3O_CATALOGUE_QUERY_INTERFACE.md','V16_3O_CATALOGUE_MEASUREMENT_POLICY.md',
        'V16_TISSUE_MOTIF_PREDICTION_EVALUATION_ADDENDUM_20260921.md')
    import shutil
    destination=c.PROVENANCE/'protocol_at_start'
    destination.mkdir(exist_ok=True)
    hashes={}
    for name in documents:
        source=c.ROOT/'protocol'/name
        target=destination/name
        if target.exists() and c.digest(target)!=c.digest(source):
            raise RuntimeError('production protocol changed; preserve and register revision explicitly')
        if not target.exists(): shutil.copyfile(source,target)
        hashes[name]=c.digest(target)
    c.write_json(c.MANIFEST/'resolved_runtime.json',{
        'namespace':c.RUN_ID,'UTC':c.now(),'pid':p.pid,'create_time':p.create_time(),
        'data_output_root':str(c.DATA),'source_project':str(c.ROOT),
        'input_mapping':str(c.MANIFEST/'tasks_356.tsv'),'input_coverage':str(c.MANIFEST/'input_coverage.json'),
        'independent_entry':'scripts/run_tissue_full.sh < scripts/v16_tissue_full_entry.py',
        'production_environment':{'TISSUE_MODE':'production'},'protocol_sha256':hashes,
        'frozen_source_binding':str(c.PROVENANCE/'production_source_binding.json'),
        'resources':{'tissue_python_slots':17,'worker_CPUs':list(range(64,80)),'coordinator_CPU':80,'workers':16,'GPU':0,'joint_python_limit':None,
          'cell_original_process_limit_unchanged':48,'independent_cwd':str(c.DATA),
          'scientific_library_threads':1,'all_threads_single_core':True,'PYTHONUTF8':'1',
          'THP_disabled':True,'virtual_memory_hard_limit_bytes_per_process':8*1024**3,
          'stage_write_credit_bytes':16*1024**3,'primary_floor_bytes':c.FLOOR,'disk':disk_capacity()},
        'formal_adoption':False,'selected_G':None,'primary_context':'primary_context_not_frozen',
        'two_stage_plan_preserved':True,'outcomes_authorized':False,'QOF_status':'not_measured',
        'future_prediction_requirements':{'outer_training_models':25,
          'stability':['selection_frequency','coefficient_direction_consistency','coefficient_distribution'],
          'comparison_models':['motif-only','clinical','clinical+motif'],
          'metric':'Uno_IPCW_C_and_paired_deltas','tau':None,
          'status':'not_run_outcomes_not_authorized'}})
    c.write_json(c.MANIFEST/'patient_feature_definitions.json',{
        'support_fraction':'within-type exact atom union area / exact effective D area; types may overlap',
        'locus_density_per_mm2':'four-neighbour locus count / (D_pixel_count * 0.25 / 1e6)',
        'presence':'one or more loci, only known after whole WSI completion',
        'composition':'S0..S19 exact area fractions, effective D area um2, log area',
        'missing_rule':'incomplete or failed WSI is NA; exact absence is zero only in complete WSI',
        'source_representation':c.DICTIONARY+'|'+c.ASSIGNMENT,'strict_fold_asset':False})

def check_sources():
    names = list((c.ROOT / 'src/contextmotifsurv_v16/tissue_full').glob('*.py'))
    names += [c.ROOT / 'scripts/run_tissue_full.sh', c.ROOT / 'scripts/v16_tissue_full_entry.py']
    names += [c.ROOT / 'src/contextmotifsurv_v16' / p for p in
              ('v16_3l_geometry.py','v16_3/spatial.py','v16_3k/graph.py','v16_3k/verify.py','v16_3l_verify.py')]
    binding = {str(p.relative_to(c.ROOT)):c.digest(p) for p in sorted(names)}
    path = c.PROVENANCE / 'production_source_binding.json'
    if path.exists():
        if c.read_json(path)['sha256'] != binding: raise RuntimeError('active tissue source binding changed')
    else: c.write_json(path,{'UTC':c.now(),'sha256':binding,'scientific_contract':c.RUN_ID})
    return binding

def set_state(ctx,status,stage,**extra):
    c.write_json(ctx.manifest / 'checkpoint.json',{'namespace':c.RUN_ID,'UTC':c.now(),'status':status,
        'stage':stage,'patient_id':ctx.task['patient_id'],'wsi_id':ctx.task['wsi_id'],
        'input_fingerprint':ctx.task.get('source_fingerprint'), 'formal_adoption':False,
        'selected_G':None,'primary_context':'primary_context_not_frozen','Q':None,'O':None,'F':None,
        'QOF_status':'not_measured',**extra})

def support_and_queries(ctx):
    from .geometry_support import ParentSupport
    from .compact_support import measure_compact_footprints, build_compact_junction_memberships, CompactMembershipQuery
    from .membership import selection_manifest
    out=ctx.directory
    support=ParentSupport(ctx.task)
    build_compact_junction_memberships(out/'graph.sqlite',out/'compact')
    measured=measure_compact_footprints(out/'graph.sqlite',out/'compact',support,out/'support')
    receipts=[]
    with CompactMembershipQuery(out/'graph.sqlite',out/'compact',support,out/'support') as query:
        rows=pq.read_table(out/'support/engineering_atom_groups.parquet').to_pylist()
        chosen={}
        for row in rows: chosen.setdefault((row['view'],row['node_count'],row['pattern']),row['atom_id'])
        for (view,order,pattern),aid in sorted(chosen.items()):
            atom=query.atoms[aid]
            x0,y0=query.base_x+atom['cell_i']*448,query.base_y+atom['cell_j']*448
            labels=support.read_global(y0,y0+448,x0,x0+448)
            y,x=map(int,np.argwhere(labels==atom['region_id'])[0])
            point=((x0+x+.125)/2,(y0+y+.875)/2)
            selection=selection_manifest(view+'__'+str(order),rules=[{'view':view,'node_count':order}],wsi_id=ctx.task['wsi_id'])
            result=query.query_selected_primary_host(*point,selection)
            if result['status']!={'none':'unassigned','single':'assigned','multi':'ambiguous','unknown':'input_unknown'}[pattern]:
                raise AssertionError('public host query disagrees with exact atom account')
            c.write_json(out/'support/selections'/ (selection['selection_id']+'.json'),selection)
            receipts.append({'atom_id':aid,'point_um':point,'selection_id':selection['selection_id'],
                             'status':result['status'],'locus_ids':[m['locus_id'] for m in result['memberships']]})
        if query.query_selected_primary_host(-.125,-.125)['status']!='invalid_support':
            raise AssertionError('invalid D query precedence')
    c.write_json(out/'support/real_query_receipts.json',{'status':'passed','queries':receipts,'real_cell_data':False})
    return measured

def features(ctx):
    out=ctx.directory
    types=pq.read_table(out/'compact/types.parquet').to_pandas()
    path=out/'support/type_support_summary.parquet'
    exposure=pq.read_table(path).to_pandas() if path.exists() else pd.DataFrame(columns=['type_numeric','union_area_px'])
    counts=Counter()
    from .compact import CompactReader
    reader=CompactReader(out/'compact')
    for shard in reader.summary['locus_shards']:
        for batch in pq.ParquetFile(shard['file']).iter_batches(columns=['type_numeric']):
            counts.update(map(int,batch.column(0).to_numpy()))
    total=int(ctx.task['support_pixels'])
    values=types.merge(exposure[['type_numeric','union_area_px']],on='type_numeric',validate='one_to_one')
    if len(values)!=len(types): raise AssertionError('type exposure incomplete')
    values['patient_id']=ctx.task['patient_id']; values['wsi_id']=ctx.task['wsi_id']
    values['support_fraction']=values.union_area_px / total
    values['locus_count']=[counts[int(n)] for n in values.type_numeric]
    values['locus_density_per_mm2']=values.locus_count / (total*.25/1e6)
    values['presence']=True
    values['completeness']='complete'
    values=values.drop(columns=['canonical_json'])
    values.to_parquet(out/'patient_type_features.parquet',index=False)
    parents=pq.read_table(out/'parents/regions.parquet').to_pandas()
    composition=parents.groupby('final_global_state').effective_support_pixels.sum().reindex(range(20),fill_value=0)
    record={'patient_id':ctx.task['patient_id'],'wsi_id':ctx.task['wsi_id'],'effective_D_area_um2':total*.25,
            'log_effective_D_area_um2':float(np.log(total*.25)),'completed_area_um2':total*.25,'missing_area_um2':0.,
            'excluded_area_um2':None,'excluded_area_reason':'outside_D_not_a_registered_feature_in_this_build',
            'completeness':'complete','fixed_baseline_wsis':1}
    record.update({'S'+str(s)+'_area_fraction':int(n)/total for s,n in composition.items()})
    c.write_json(out/'patient_composition.json',record)
    return {'types':len(types),'loci':sum(counts.values()),'D_area_um2':total*.25}

def atlas(ctx):
    """Exact state rasters and C/P witnesses, using only frozen dependencies."""
    from .geometry_support import ParentSupport
    from .render import categorical_png,COLORS
    windows=pd.read_csv(ctx.manifest/'windows.tsv',sep='\t').sort_values(['i','j'])
    ledger=pd.read_parquet(ctx.directory/'window_graph_ledger.parquet')
    windows=windows[windows.window_id.isin(ledger.loc[ledger.D_area_px.gt(0),'window_id'])].reset_index(drop=True)
    support=ParentSupport(ctx.task)
    selected=sorted(set([0,len(windows)//2,len(windows)-1]))
    out=ctx.directory/'atlas'; out.mkdir(exist_ok=True)
    c.write_json(out/'fixed_selection.json',{'rule':'first/middle/last positive-D windows by canonical (i,j); no motif/outcome selection',
        'window_ids':windows.iloc[selected].window_id.tolist(),'empty_windows_retained_in_catalogue':True})
    figures=[]
    con=sqlite3.connect((ctx.directory/'graph.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)
    for serial,index in enumerate(selected):
        w=windows.iloc[index]
        box=tuple(int(w[x]) for x in ('x0_px','y0_px','x1_px','y1_px'))
        labels,_=support.read_window(box)
        states=np.full(labels.shape,-1,np.int8)
        valid=labels>=0
        lookup=np.full(max(support.states,default=-1)+1,-1,np.int8)
        for rid,state in support.states.items(): lookup[rid]=state
        states[valid]=lookup[labels[valid]]
        name='window_'+str(serial)
        categorical_png(out/(name+'.png'),states)
        graph=json.loads(con.execute('SELECT graph_json FROM windows WHERE window_id=?',(w.window_id,)).fetchone()[0])
        lines=[]
        for edge in graph['edges']:
            witness=json.loads(edge['witness_json'])
            segments=witness['segments_px'] if edge['relation']=='C' else [witness['endpoints_px']]
            for x1,y1,x2,y2 in segments:
                dash=' stroke-dasharray="7 5"' if edge['relation']=='P' else ''
                lines.append(f'<line x1="{x1-box[0]}" y1="{y1-box[1]}" x2="{x2-box[0]}" y2="{y2-box[1]}" stroke="black" stroke-width="2"{dash}/>')
        svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 896 896"><rect width="896" height="896" fill="white"/>'
        svg+=f'<image href="{name}.png" width="896" height="896" image-rendering="pixelated"/>'+''.join(lines)+'</svg>'
        (out/(name+'.svg')).write_text(svg,encoding='utf-8')
        figures.append(f'<figure><object data="{name}.svg" type="image/svg+xml" width="420"></object><figcaption>anchor ({int(w.i)}, {int(w.j)}); box um {tuple(v/2 for v in box)}; parents {len(graph["nodes"])}, edges {len(graph["edges"])}</figcaption></figure>')
    con.close()
    legend=' '.join(f'<span style="background:#{COLORS[s+1]};padding:4px">S{s}</span>' for s in range(20))
    (out/'index.html').write_text('<meta charset="utf-8"><h1>'+html.escape(ctx.task['wsi_id'])+
        '</h1><p>Exact frozen G20 and D. Fixed first/middle/last positive-D anchors; empty windows retained in catalogue. '+
        'Solid: C contact witnesses; dashed: representative P bridge (not support). RGB unavailable; no pathology review claimed.</p>'+
        legend+''.join(figures),encoding='utf-8')

def file_inventory(directory):
    # Only this completed WSI's outputs, once at commit; never scan cell data
    # or a growing project tree. Scientific verification already read arrays.
    files=[]
    for base,dirs,names in os.walk(directory):
        dirs.sort()
        for name in sorted(names):
            p=Path(base)/name
            st=p.stat()
            if p.is_symlink(): raise ValueError('output symlink not allowed')
            files.append({'path':str(p.relative_to(directory)),'bytes':st.st_size,'allocated':st.st_blocks*512,
                          'mtime_ns':st.st_mtime_ns})
    return files

def verify_one(ctx):
    from .verify import verify_graph_catalogue,verify_support,verify_L_regression
    graph=verify_graph_catalogue(ctx.task['task_id'])
    support=verify_support(ctx.task['task_id'])
    if ctx.task['patient_id'] in c.PANEL: verify_L_regression(ctx.task['task_id'])
    return {'status':'passed'}

def process(ctx,pool=None):
    check_sources()
    complete=ctx.directory/'complete.json'
    if complete.exists(): return c.read_json(complete)
    started=time.monotonic(); before=usage(); phases=[]
    pool_cpu_before=pool.cpu_seconds if pool else 0.
    had_outputs=ctx.directory.exists() and any(ctx.directory.iterdir())
    attempt=str(time.time_ns())
    c.write_json(ctx.manifest/'attempts'/(attempt+'.json'),{'UTC':c.now(),'status':'running','pid':os.getpid(),
                 'new_whole_wsi':not had_outputs,'resources':{'WSI_workers':16 if pool else 1,'worker_pool':16,'GPU':0}})
    @contextmanager
    def phase(name,credit=16*1024**3):
        set_state(ctx,'running',name,attempt=attempt)
        t=time.monotonic(); cpu=usage()['cpu_seconds']+(pool.cpu_seconds if pool else 0.)
        with write_credit(ctx.task['wsi_id']+'/'+name,min(credit,1024**3) if pool else credit): yield
        phases.append({'stage':name,'wall_seconds':time.monotonic()-t,
                      'cpu_seconds':usage()['cpu_seconds']+(pool.cpu_seconds if pool else 0.)-cpu})
        c.write_json(ctx.manifest/'timing_progress.json',{'attempt':attempt,'phases':phases,'UTC':c.now()})
    with phase('parents',2*1024**3):
        ctx=TaskContext(pool.call({'op':'parents','task':ctx.task})) if pool else build_parents(ctx)
    from .graphs import graph_shard,merge_graph,enumerate_task
    if pool:
        with phase('graph_16_workers'):
            pool.map([{'op':'graph','task_id':ctx.task['task_id'],'shard':s} for s in range(16)])
    else:
        for shard in range(16):
            with phase('graph_shard_'+str(shard)): graph_shard(ctx.task['task_id'],shard,16)
    with phase('graph_merge'):
        pool.call({'op':'merge','task_id':ctx.task['task_id']}) if pool else merge_graph(ctx.task['task_id'],16)
    with phase('all_motifs_and_loci'):
        pool.call({'op':'enumerate','task_id':ctx.task['task_id']}) if pool else enumerate_task(ctx.task['task_id'])
    with phase('exact_support_and_membership'):
        measured=pool.call({'op':'support','task':ctx.task}) if pool else support_and_queries(ctx)
    with phase('independent_scientific_verification'):
        pool.call({'op':'verify','task':ctx.task}) if pool else verify_one(ctx)
    with phase('patient_features_and_atlas'):
        if pool: measured_features=pool.call({'op':'features','task':ctx.task})
        else: measured_features=features(ctx); atlas(ctx)
    with phase('durable_commit'):
        runtime_snapshot('whole_WSI_verified/'+ctx.task['wsi_id'])
        # Flush the output filesystem before publishing the whole-WSI receipt.
        fd=os.open(ctx.directory,os.O_DIRECTORY)
        try:
            import ctypes
            if ctypes.CDLL(None,use_errno=True).syncfs(fd): raise OSError('syncfs failed')
        finally: os.close(fd)
        inventory=file_inventory(ctx.directory)
        c.write_json(ctx.directory/'inventory.json',{'files':inventory,'scope':'this_WSI_only'})
    graph=c.read_json(ctx.directory/'graph_complete.json')
    compact=c.read_json(ctx.directory/'compact/complete.json')
    result={'status':'complete','namespace':c.RUN_ID,'patient_id':ctx.task['patient_id'],'wsi_id':ctx.task['wsi_id'],
        'source_fingerprint':ctx.task['source_fingerprint'],'new_whole_wsi':not had_outputs,
        'wall_seconds':time.monotonic()-started,'cpu_seconds':usage()['cpu_seconds']-before['cpu_seconds']+(pool.cpu_seconds-pool_cpu_before if pool else 0.),
        'process_lifetime_peak_rss_bytes':usage()['peak_rss_bytes'],'phases':phases,'windows':graph['complete_windows'],
        'pairs':graph['pair_decisions'],'atoms':measured['atoms'],'n_patches':int(ctx.task['n_patches']),
        'observations':compact['observations'],'loci':compact['loci'],
        'allocated_bytes':sum(r['allocated'] for r in inventory),'logical_bytes':sum(r['bytes'] for r in inventory),
        'temporary_peak_bytes':None,'temporary_peak_reason':'bounded credits retained; instantaneous peak not sampled',
        'resource_wait_seconds':0.,'WSI_workers':16 if pool else 1,'allocated_worker_pool':16,
        'tissue_python_processes':17,'GPU':0,
        'worker_peak_RSS_sum_upper_bound':sum(pool.peak_rss.values()) if pool else usage()['peak_rss_bytes'],
        'scientific_verification':'passed','features':measured_features,'formal_adoption':False,'selected_G':None,
        'QOF_status':'not_measured','UTC':c.now()}
    c.write_json(complete,result)
    set_state(ctx,'complete','whole_WSI_committed',complete_receipt=str(complete))
    return result

def aggregate():
    """Full fixed denominator, exact absent zeros only for complete WSIs."""
    tasks=pd.read_csv(c.MANIFEST/'tasks_356.tsv',sep='\t',keep_default_na=False)
    statuses=[]; completed=[]; compositions=[]; type_tables=[]; exposures=[]
    for task in tasks.to_dict('records'):
        ctx=TaskContext(task); path=ctx.directory/'complete.json'; cp=ctx.manifest/'checkpoint.json'
        state=c.read_json(cp) if cp.exists() else {'status':task['catalogue_status'],'stage':'not_started'}
        row={'patient_id':task['patient_id'],'wsi_id':task['wsi_id'],'status':state['status'],
             'stage':state.get('stage'),'reason':state.get('error'), 'result_dir':str(ctx.directory)}
        if path.exists():
            record=c.read_json(path)
            if record['scientific_verification']!='passed': raise ValueError('unverified whole WSI receipt')
            row['status']='complete'; completed.append(record)
            compositions.append(c.read_json(ctx.directory/'patient_composition.json'))
            type_tables.append(pq.read_table(ctx.directory/'compact/types.parquet').to_pandas())
            exposures.append(pq.read_table(ctx.directory/'patient_type_features.parquet').to_pandas())
        statuses.append(row)
    pd.DataFrame(statuses).to_csv(c.MANIFEST/'completion_status_356.tsv',sep='\t',index=False)
    columns=list(statuses[0])
    pd.DataFrame([r for r in statuses if r['status']=='complete'],columns=columns).to_csv(c.MANIFEST/'completed.tsv',sep='\t',index=False)
    pd.DataFrame([r for r in statuses if r['status'].startswith('failed') or r['status']=='input_missing'],columns=columns).to_csv(c.MANIFEST/'failed_or_missing.tsv',sep='\t',index=False)
    out=c.RESULT/'cohort'; out.mkdir(exist_ok=True)
    if type_tables:
        dictionary=pd.concat(type_tables).drop_duplicates().sort_values('type_numeric')
        if dictionary.type_numeric.duplicated().any() or dictionary.type_key.duplicated().any(): raise AssertionError('cross WSI type identity conflict')
        dictionary.to_parquet(out/'motif_dictionary.parquet',index=False)
        all_features=pd.concat(exposures,ignore_index=True)
        all_features.to_parquet(out/'observed_patient_type_features.parquet',index=False)
        pd.DataFrame(compositions).to_parquet(out/'patient_composition.parquet',index=False)
        complete_ids={r['patient_id'] for r in completed}
        patient_ids=tasks.patient_id.tolist(); type_ids=dictionary.type_key.tolist()
        mask=np.asarray([p in complete_ids for p in patient_ids],bool)
        for field in ('support_fraction','locus_density_per_mm2','presence'):
            wide=all_features.pivot(index='patient_id',columns='type_key',values=field).reindex(index=patient_ids,columns=type_ids)
            wide.loc[mask]=wide.loc[mask].fillna(0)
            wide.loc[~mask]=np.nan
            wide.astype(np.float64).to_parquet(out/(field+'_matrix.parquet'),index=True)
        pd.DataFrame({'patient_id':patient_ids,'complete':mask,'missing_reason':[r['status'] if not v else '' for r,v in zip(statuses,mask)]}).to_parquet(out/'patient_completeness_mask.parquet',index=False)
    actual=[r for r in completed if r['new_whole_wsi']]
    remaining=tasks[~tasks.wsi_id.isin([r['wsi_id'] for r in completed])]
    eta=None
    if actual:
        rates=[r['cpu_seconds']/r['n_patches'] for r in actual]
        scale=int(remaining.n_patches.sum())
        eta={'measured_new_whole_WSIs':len(actual),'completed_whole_WSI_seconds':[r['wall_seconds'] for r in actual],
             'remaining_patches':scale,'conditional_days_range':[scale*min(rates)/16/86400,scale*max(rates)*2/16/86400],
             'basis':'actual whole-WSI CPU work including verification/commit, 16 independent workers; 2x slowest rate planning scenario; parallel throughput pending until cohort wave completes',
             'not_confidence_interval':True,'complexity_stratification':'median/Q1/Q3 first; narrow only after enough measured strata',
             'storage_bytes_per_patch':sum(r['allocated_bytes'] for r in actual)/sum(r['n_patches'] for r in actual),
             'storage_bytes_per_window':sum(r['allocated_bytes'] for r in actual)/sum(r['windows'] for r in actual),
             'storage_bytes_per_atom':sum(r['allocated_bytes'] for r in actual)/sum(r['atoms'] for r in actual),
             'failed_or_missing_resolution_and_downtime_excluded':True}
    summary={'namespace':c.RUN_ID,'UTC':c.now(),'complete':len(completed),'source_denominator':356,
        'status_counts':dict(Counter(r['status'] for r in statuses)),'full_cohort_complete':len(completed)==356,
        'new_whole_wsi_measurements':actual,'ETA':eta,'formal_adoption':False,'selected_G':None,'outcomes_accessed':False,
        'strict_fold_training_asset':False,'primary_context':'primary_context_not_frozen','QOF_status':'not_measured'}
    c.write_json(c.RESULT/'summary.json',summary)
    c.write_json(c.RESULT/'measured_eta.json',eta or {'status':'pending_first_new_whole_wsi'})
    return summary

def main():
    if c.read_json(c.RESULT/'verification/necessary_validation.json')['status']!='passed':
        raise RuntimeError('necessary validation must pass before production')
    validated=c.read_json(c.RESULT/'verification/independent16_resources.json')
    if validated['status']!='passed' or any(c.digest(c.ROOT/'src/contextmotifsurv_v16/tissue_full'/n)!=sha for n,sha in validated['source_sha256'].items()):
        raise RuntimeError('independent sixteen-worker resource validation changed')
    check_sources()
    register_runtime()
    aggregate()
    from .resources import POOL
    from .pool import WorkerFailure
    tasks=pd.read_csv(c.MANIFEST/'tasks_356.tsv',sep='\t',keep_default_na=False).set_index('wsi_id')
    pending=[]
    for wsi in c.read_json(c.MANIFEST/'production_order.json')['wsi_ids']:
        ctx=TaskContext(tasks.loc[wsi].to_dict() | {'wsi_id':wsi})
        if ctx.task['catalogue_status']!='input_missing' and not (ctx.directory/'complete.json').exists(): pending.append(ctx)
    POOL.map([{'op':'selftest'} for _ in range(16)])
    def report(result):
        with write_credit('cohort_summary',16*1024**3): summary=aggregate()
        print(json.dumps({'wsi_id':result['wsi_id'],'status':'complete','wall_seconds':result['wall_seconds'],
                          'whole_cohort_complete':summary['complete']},ensure_ascii=False),flush=True)
    # First new complete WSI is measured with 16 graph workers before a cohort
    # wave starts. Later WSIs occupy one persistent worker each, at most 16.
    while pending and not (c.RESULT/'first_new_whole_wsi.json').exists():
        ctx=pending.pop(0)
        try:
            result=process(ctx,pool=POOL); report(result)
            if result['new_whole_wsi']: c.write_json(c.RESULT/'first_new_whole_wsi.json',result)
        except BaseException as error:
            scientific=isinstance(error,AssertionError) or isinstance(error,WorkerFailure) and error.result.get('scientific_failure')
            set_state(ctx,'failed_scientific' if scientific else 'failed_engineering','first_WSI_stopped',
                      error=repr(error),traceback=error.result.get('traceback') if isinstance(error,WorkerFailure) else traceback.format_exc())
            aggregate(); raise
    iterator=iter(pending); failures=[]
    c.write_json(c.MANIFEST/'cohort_wave.json',{'UTC':c.now(),'workers':16,'remaining_at_start':len(pending),
        'new_completed_before_wave':aggregate()['complete']})
    for index,ctx in enumerate(pending[:16]): POOL.submit(index,{'op':'whole_wsi','task':ctx.task})
    iterator=iter(pending[16:])
    while POOL.busy:
        index,job,response=POOL.collect()
        ctx=TaskContext(job['task'])
        if response['ok']: report(response['value'])
        else:
            failures.append(response)
            set_state(ctx,'failed_scientific' if response['scientific_failure'] else 'failed_engineering',
                'stopped_with_evidence',error=response['error'],traceback=response['traceback'])
            aggregate()
        # On a fault, drain existing work and preserve every partial; no new
        # WSI is exposed to a possible shared implementation error.
        if not failures:
            following=next(iterator,None)
            if following is not None: POOL.submit(index,{'op':'whole_wsi','task':following.task})
    if failures: raise WorkerFailure(failures[0])
    aggregate()
    c.write_json(c.RESULT/'stop_receipt.json',{'UTC':c.now(),'status':'fixed_manifest_exhausted','no_child_processes':True,
        'next_stage_started':False,'outcomes_accessed':False})
