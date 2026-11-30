"""Frozen pixel/support QC for remaining locked300, after the X0 gate only."""
from runlib import *
import inspect,concurrent.futures as cf,subprocess
import engineering_pixel_qc as serial
from pixel_qc_parallel import acquisition_results

def one(patient,slot):
    gate=read(RUN/'STAGE_GATE_STATUS.json');assert gate['stages']['X0']['status']=='passed_with_recorded_raw_numeric_discrepancy'
    os.sched_setaffinity(0,set(range(24+4*slot,28+4*slot)))
    source=inspect.getsource(serial.one)
    source=source.replace("rows(RUN/'locks/ENGINEERING_10.tsv')","rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv')")
    old="for index in range(nr*nc):\n            rr,cc=divmod(index,nc);d=original._acquisition_task((index,rr,cc,float(h['mpp_x']),float(h['mpp_y']),tuple(h['dimensions_level0'])))"
    new="for index,d in enumerate(acquisition_results(original,p,h,nr,nc)):\n            rr,cc=divmod(index,nc)"
    assert source.count(old)==1
    ns=dict(serial.__dict__,acquisition_results=acquisition_results);exec(compile(source.replace(old,new),__file__,'exec'),ns)
    return ns['one'](patient)

def worker(slot):
    cohort=rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv')
    for i,r in enumerate(cohort):
        if i%4!=slot:continue
        try:one(r['patient_id'],slot)
        except Exception as e:
            import traceback
            js(RUN/'checkpoints'/('QC_FAILURE_'+r['patient_id']+'.json'),dict(at=now(),patient_id=r['patient_id'],error=repr(e),traceback=traceback.format_exc()))
            log('COHORT_QC_FAILURE',patient_id=r['patient_id'],error=repr(e))

def main():
    def invoke(slot):
        code='import sys\nsys.path.insert(0,'+repr(str(RUN/'code'))+')\nfrom cohort_pixel_qc import worker\nworker('+str(slot)+')\n'
        with (RUN/'logs'/('cohort_QC_slot'+str(slot)+'.log')).open('a') as out:
            p=subprocess.Popen(['bash',str(LAUNCHER)],env=dict(os.environ,V16_CPU_AFFINITY=str(24+4*slot)),stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,text=True);p.communicate(code)
        return dict(slot=slot,exit_code=p.returncode)
    with cf.ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(invoke,range(4)))
    complete=[read(p) for p in (RUN/'datasets/engineering_pixel_QC').glob('*/COMPLETE.json')]
    js(RUN/'results/COHORT_PIXEL_QC_COMPLETE.json',dict(at=now(),successful_cases=len(complete),queue_results=out,selected=300,all_done=len(complete)==300))
if __name__=='__main__':main()
