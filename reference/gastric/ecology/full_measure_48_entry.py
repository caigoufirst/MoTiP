"""Resource-only restart; scientific measurement implementation remains frozen."""
from runtime import *
pin(121);protect()
import traceback,multiprocessing as mp,concurrent.futures as cf
import psutil
from full_measure_entry import worker_init,one,pd

def main():
    patients=pd.read_csv(ROOT/'inputs/cohort.tsv',sep='\t').patient_id.tolist()
    pending=[p for p in patients if not (ROOT/'features/patients'/p/'complete.json').exists()]
    amendment=read(ROOT/'protocol/resource_amendment_48.json')
    previous=read(ROOT/'protocol/measurement_source_binding.json')
    for path,value in previous['sources'].items():assert sha(path)==value
    receipts=[read(ROOT/'features/patients'/p/'complete.json') for p in patients if (ROOT/'features/patients'/p/'complete.json').exists()]
    peak=max(r['peak_rss_GiB'] for r in receipts)
    available=psutil.virtual_memory().available/1024**3
    count=min(47,len(pending),int((available-32)/(1.5*peak)))
    assert count>=1
    cores=amendment['compute_cores'][:count]
    sources={**previous['sources'],str(ROOT/'source/full_measure_48_entry.py'):sha(ROOT/'source/full_measure_48_entry.py')}
    binding=dict(sources=sources,previous_binding=previous,cores=cores,controller_core=121,pid=os.getpid(),
        process_create_time=psutil.Process().create_time(),started=time.time(),max_total_CPUs=48,
        measured_peak_GiB=peak,available_GiB=available,reserve_GiB=32,retained_complete=len(receipts))
    write(ROOT/'protocol/measurement_48_source_binding.json',binding)
    print('RESOURCE_ONLY_RESTART',len(receipts),'retained',count,'single-core workers',flush=True)
    failures=[]
    with cf.ProcessPoolExecutor(max_workers=count,mp_context=mp.get_context('fork'),initializer=worker_init,initargs=(cores,)) as pool:
        jobs={pool.submit(one,p):p for p in pending}
        for job in cf.as_completed(jobs):
            item=job.result()
            if item['status']!='complete':failures.append(item)
            done=sum((ROOT/'features/patients'/p/'complete.json').exists() for p in patients)
            write(ROOT/'features/raw_measurement_progress.json',dict(completed=done,total=len(patients),last=item,failures=failures))
            print(item['patient'],item['status'],done,'/',len(patients),item.get('seconds'),flush=True)
    receipts=[read(ROOT/'features/patients'/p/'complete.json') for p in patients if (ROOT/'features/patients'/p/'complete.json').exists()]
    for path,value in sources.items():assert sha(path)==value,'active source changed'
    write(ROOT/'features/raw_measurement_manifest.json',dict(status='complete' if len(receipts)==345 and not failures else 'incomplete',
        patients=patients,receipts=receipts,failures=failures,source_binding=sources,CellViT_read=False,
        original_parent_graph_locus_preserved=True,all_D_covered=True if len(receipts)==345 else None,
        resource_amendment=str(ROOT/'protocol/resource_amendment_48.json')))
    print('RAW_MEASUREMENTS_FINISHED',len(receipts),'failures',len(failures),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        write(ROOT/'logs/full_measure_48_failure.json',dict(error=traceback.format_exc()));raise
