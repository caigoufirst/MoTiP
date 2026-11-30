from runtime import *
pin(121);protect()
import traceback,multiprocessing as mp,concurrent.futures as cf
from measure import measure,pd
import psutil

def worker_init(cores):
    i=mp.current_process()._identity[0]-1;pin(cores[i%len(cores)])

def one(patient):
    try:return measure(patient)
    except BaseException:
        issue=dict(patient=patient,error=traceback.format_exc(),status='input_or_numerical_failure')
        write(ROOT/'logs/measurement_failures'/(patient+'.json'),issue)
        return issue

def main():
    patients=pd.read_csv(ROOT/'inputs/cohort.tsv',sep='\t').patient_id.tolist()
    pending=[p for p in patients if not (ROOT/'features/patients'/p/'complete.json').exists()]
    sources={str(p):sha(p) for p in [ROOT/'source/runtime.py',ROOT/'source/measure.py',ROOT/'source/full_measure_entry.py']}
    write(ROOT/'protocol/measurement_source_binding.json',dict(sources=sources,cores=list(range(112,120)),controller_core=121,
        started=time.time(),pid=os.getpid(),process_create_time=psutil.Process().create_time()))
    results=[]
    for batch,cores in [(pending[:2],[112,113]),(pending[2:],list(range(112,120)))]:
        if not batch:continue
        room()
        if len(cores)>2:
            measured=[v['peak_rss_GiB'] for v in results if v['status']=='complete']
            assert measured and psutil.virtual_memory().available/1024**3>max(measured)*len(cores)*1.5+20
            write(ROOT/'protocol/measurement_worker_scale.json',dict(probe_results=results,workers=len(cores),
                measured_peak_GiB=max(measured),available_GiB=psutil.virtual_memory().available/1024**3,cores=cores))
        with cf.ProcessPoolExecutor(max_workers=len(cores),mp_context=mp.get_context('fork'),initializer=worker_init,initargs=(cores,)) as pool:
            futures={pool.submit(one,p):p for p in batch}
            for future in cf.as_completed(futures):
                item=future.result();results.append(item)
                done=sum((ROOT/'features/patients'/p/'complete.json').exists() for p in patients)
                write(ROOT/'features/raw_measurement_progress.json',dict(completed=done,total=len(patients),last=item,failures=[v for v in results if v['status']!='complete']))
                print(item['patient'],item['status'],done,'/',len(patients),item.get('seconds'),flush=True)
    receipts=[read(ROOT/'features/patients'/p/'complete.json') for p in patients if (ROOT/'features/patients'/p/'complete.json').exists()]
    failures=[v for v in results if v['status']!='complete']
    for p,h in sources.items():assert sha(p)==h,'active source changed'
    write(ROOT/'features/raw_measurement_manifest.json',dict(status='complete' if len(receipts)==345 and not failures else 'incomplete',
        patients=patients,receipts=receipts,failures=failures,source_binding=sources,CellViT_read=False,
        original_parent_graph_locus_preserved=True,all_D_covered=True if len(receipts)==345 else None))
    print('RAW_MEASUREMENTS_FINISHED',len(receipts),'failures',len(failures),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        write(ROOT/'logs/full_measure_failure.json',dict(error=traceback.format_exc()));raise
