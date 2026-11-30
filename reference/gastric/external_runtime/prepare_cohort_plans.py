"""One bounded original-only worker overlaps prospective planning with encoding."""
from external_c02_design import *
import traceback,gc

def prepare(patient):
    locks=RUN/'cache/tasklocks';locks.mkdir(exist_ok=True)
    with (locks/(patient+'_prospective_plan.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        plan(patient);return add_c02(patient)

def main():
    assert read(RUN.parent/'STAGE_GATE_STATUS.json')['stages']['X0']['status']=='passed_with_recorded_raw_numeric_discrepancy'
    ids=frame(RUN.parent.parent/'paper_external_validation_EXT3_300_20261026/SELECTED_300_PATIENTS_WSI.tsv').patient_id.astype(str).tolist();done=[];failures=[]
    while True:
        progressed=False
        for patient in ids:
            if patient in done:continue
            if not (RUN/'datasets/originals'/patient/'COMPLETE.json').exists():continue
            try:prepare(patient)
            except Exception as e:
                failures.append(dict(patient_id=patient,error=repr(e),traceback=traceback.format_exc(),original_only=True,scientific_nonzero_calls=0))
                js(OUT/('PROSPECTIVE_PLAN_FAILURE_'+patient+'.json'),failures[-1])
            done.append(patient);progressed=True;gc.collect()
            js(OUT/'PROSPECTIVE_PLANNER_PROGRESS.json',dict(at=now(),cases_attempted=len(done),failures=failures,all_queries_from_originals=True,scientific_nonzero_calls=0))
        if len(done)==300 or all((RUN/'results'/('ORIGINAL_COHORT_WORKER_'+str(i)+'.json')).exists() and read(RUN/'results'/('ORIGINAL_COHORT_WORKER_'+str(i)+'.json')).get('complete') for i in range(10)):break
        if not progressed:time.sleep(5)
    js(OUT/'PROSPECTIVE_PLANNER_COMPLETE.json',dict(at=now(),attempted=done,failures=failures,scientific_nonzero_calls=0))

if __name__=='__main__':main()
