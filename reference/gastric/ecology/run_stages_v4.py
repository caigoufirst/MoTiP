"""Frozen PT1→PT2→PT3 queue. Reports after each full repeat; no performance-based dispatch."""
from runtime import *
pin(121);protect()
import traceback,multiprocessing as mp,concurrent.futures as cf
import psutil
from learning import e,f,np,Learner,Scope
import pandas as pd
from reporting import table,stage_report,pt0_report,indexes,final_delivery
DATA=None;LEARNER=None

def init_worker(cores):
    global LEARNER
    index=mp.current_process()._identity[0]-1;pin(cores[index%len(cores)])
    LEARNER=Learner(DATA)
    for thread in psutil.Process().threads():assert psutil.Process(thread.id).cpu_affinity()==psutil.Process().cpu_affinity()

def fit_fold(stage,slot):
    room();started=time.monotonic();d=DATA;learner=LEARNER;spec=d.splits[slot];name=e.original.folder(spec)
    out=ROOT/'predictions'/stage/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return read(out/'complete.json')
    if (out/'predictions.parquet').exists():frames=[pd.read_parquet(out/'predictions.parquet')]
    else:frames=[]
    existing=set(frames[0].model) if frames else set();scope=Scope.outer(d,slot)
    records=table();records=records[records.stage==stage];failures=[]
    for representation in records.representation_id.drop_duplicates():
        for kind in ['T','CT']:
            models=records[(records.representation_id==representation)&(records.branch==kind)]
            assert len(models)==2
            mainrow=models[models.selection=='OFF_OR_ON'].iloc[0];onrow=models[models.selection=='ON'].iloc[0]
            if mainrow.model_id in existing and onrow.model_id in existing:continue
            blocks=[k.replace('MEM1_','ROLE_') for k in mainrow.blocks.split('|')]
            try:
                result=learner.procedure(scope,kind,blocks)
                outputs={mainrow.model_id:result['main_survival'],onrow.model_id:result['on_survival']}
                frame=e.coarse.prior.predictions_frame(d,spec,outputs);frame['evaluation']=spec['evaluation'];frame['source_id']=d.sites[frame.row_index]
                frames.append(frame);existing.update(outputs)
                selection={k:v for k,v in result.items() if not k.endswith('_survival')}
                dest=ROOT/'models/procedures'/stage/name/(kind+'_'+representation)
                write(dest/'selection.json',dict(stage=stage,slot=slot,training_rows=scope.tr,validation_rows=scope.rows,
                    model_ids=models.model_id.tolist(),blocks=blocks,**selection))
                merged=pd.concat(frames,ignore_index=True);assert not merged.duplicated(['row_index','model']).any()
                tmp=out/'predictions.pending.parquet';merged.to_parquet(tmp,index=False);os.replace(tmp,out/'predictions.parquet')
                print('FIT',stage,name,kind,representation,result['main']['candidate'],result['on']['candidate'],flush=True)
            except Exception:
                failure=dict(stage=stage,slot=slot,kind=kind,representation=representation,models=models.model_id.tolist(),
                    error=traceback.format_exc(),status='failed_not_zero_not_skipped',time=time.time())
                failures.append(failure);write(ROOT/'logs/fit_failures'/stage/(name+'_'+kind+'_'+representation+'.json'),failure)
                print('FIT_FAILURE',stage,name,kind,representation,failure['error'].splitlines()[-1],flush=True)
            learner.prune()
            write(out/'progress.json',dict(stage=stage,slot=slot,completed_models=sorted(existing),failures=failures,seconds=time.monotonic()-started))
    item=dict(stage=stage,slot=slot,name=name,status='complete' if set(records.model_id)==existing else 'incomplete',
        models=sorted(existing),failures=failures,seconds=time.monotonic()-started,
        peak_rss_GiB=__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss/1024**2)
    write(out/('complete.json' if item['status']=='complete' else 'incomplete.json'),item)
    return item

def main():
    global DATA
    sys.path.insert(0,str(ROOT/'audit'))
    from fast_null_adapter import install
    adapter=install();write(ROOT/'protocol/active_null_acceleration.json',adapter)
    print('EXACT_NULL_ACCELERATION',adapter,flush=True)
    verification=read(ROOT/'results/scientific_verification.json');assert verification['status']=='passed'
    for path,value in read(ROOT/'protocol/scientific_verification_binding.json')['sources'].items():assert sha(path)==value
    print('SCIENTIFIC_CHECKS',len(verification['checks']),'passed',flush=True)
    if not (ROOT/'results/PT0_complete.json').exists():pt0_report()
    print('PT0_DELIVERY',str(ROOT/'results/PT0_REPORT.md'),flush=True)
    sources={str(p):sha(p) for p in (ROOT/'source').iterdir() if p.suffix in ('.py','.cpp','.so')}
    sources.update({str(ROOT/'audit'/p):sha(ROOT/'audit'/p) for p in ['fast_null_adapter.py','null_kernel_fast.cpp','null_kernel_fast.so','null_kernel_equivalence.json','null_adapter_verification.json']})
    resource_policy=read(ROOT/'protocol/resource_amendment_48.json')
    core_pool=resource_policy['compute_cores']
    write(ROOT/'protocol/training_source_binding.json',dict(sources=sources,pid=os.getpid(),process_create_time=psutil.Process().create_time(),
        cores=core_pool,coordinator_core=121,started=time.time(),candidate_expansion_allowed=False,max_total_CPUs=48))
    DATA=e.load_data();probe=[read(p) for p in (ROOT/'predictions').glob('*/*/complete.json')];workers=2
    for stage in ['PT1','PT2','PT3']:
        if (ROOT/'results'/stage/'complete.json').exists():
            print('RETAIN_COMPLETED_STAGE',stage,flush=True);continue
        # Exactly the original first patient repeat, then repeats 2–5, then original TSS folds.
        groups=[[0,1],[2,3,4],list(range(5,30))] if stage=='PT1' else [list(range(30))]
        delivered_repeats=set()
        for slots in groups:
            room()
            if probe:
                peak=max(v['peak_rss_GiB'] for v in probe)
                headroom=psutil.virtual_memory().available/1024**3-32
                workers=max(1,min(47,int(headroom/(peak*1.5))))
                write(ROOT/'protocol/training_resources.json',dict(workers=workers,measured_peak_GiB=peak,
                    actual_workers=min(workers,len(slots)),available_GiB=psutil.virtual_memory().available/1024**3,
                    cores=core_pool[:min(workers,len(slots))],GPU=0,library_threads=1,memory_reserve_GiB=32,max_total_CPUs=48))
            cores=core_pool[:workers];actual=min(workers,len(slots))
            with cf.ProcessPoolExecutor(max_workers=actual,mp_context=mp.get_context('fork'),initializer=init_worker,initargs=(cores[:actual],)) as pool:
                futures=[pool.submit(fit_fold,stage,slot) for slot in slots]
                for job in cf.as_completed(futures):
                    result=job.result();probe.append(result)
                    write(ROOT/'results/training_progress.json',dict(stage=stage,last=result,completed_fold_jobs=len(probe),updated=time.time()))
                    print('FOLD_FINISHED',stage,result['name'],result['status'],result['seconds'],flush=True)
                    # Arrival order never changes candidate dispatch. Report every completed five-fold range.
                    for repeat in range(6):
                        complete=all((ROOT/'predictions'/stage/e.original.folder(DATA.splits[i])/'complete.json').exists() for i in range(5*repeat,5*repeat+5))
                        if complete and repeat not in delivered_repeats:
                            stage_report(DATA,stage,interim=True);delivered_repeats.add(repeat)
            for p,h in sources.items():assert sha(p)==h,'active source changed: '+p
        stage_report(DATA,stage,interim=False);indexes()
    from atlas import create_atlas
    try:create_atlas(DATA)
    except Exception:write(ROOT/'logs/atlas_failure.json',dict(error=traceback.format_exc()))
    final_delivery()
    print('PT0_PT3_QUEUE_FINISHED',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        write(ROOT/'logs/stages_failure.json',dict(error=traceback.format_exc()))
        raise
