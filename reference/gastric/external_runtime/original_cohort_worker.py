from external_original import *

def run(slot,workers=10):
    EXEC=RUN.parent;cohort=frame(EXEC.parent/'paper_external_validation_EXT3_300_20261026/SELECTED_300_PATIENTS_WSI.tsv');pending=[str(r.patient_id) for i,r in enumerate(cohort.itertuples()) if i%workers==slot];results=[]
    while pending:
        progressed=False
        for patient in list(pending):
            out=RUN/'datasets/originals'/patient/'COMPLETE.json';inp=RUN/'datasets/inputs'/patient
            if out.exists():
                assert read(out)['passed'];results.append(dict(patient_id=patient,status='accepted_reuse'));pending.remove(patient);continue
            if (inp/'ENCODING_NOT_QUALIFIED.json').exists() or (inp/'ENCODING_BLOCKED.json').exists():
                results.append(dict(patient_id=patient,status='upstream_not_qualified_or_blocked'));pending.remove(patient);continue
            if not (inp/'ENCODING_COMPLETE.json').exists():continue
            progressed=True
            try:run_original(patient,engineering=False);results.append(dict(patient_id=patient,status='accepted'))
            except Exception as e:
                js(RUN/'results'/('ORIGINAL_FAILURE_'+patient+'.json'),dict(at=now(),patient_id=patient,error=repr(e),traceback=traceback.format_exc()));results.append(dict(patient_id=patient,status='technical_failure',error=repr(e)))
            pending.remove(patient)
            js(RUN/'results'/('ORIGINAL_COHORT_WORKER_'+str(slot)+'.json'),dict(at=now(),results=results,pending=pending,complete=not pending))
        if pending and not progressed:time.sleep(5)
    js(RUN/'results'/('ORIGINAL_COHORT_WORKER_'+str(slot)+'.json'),dict(at=now(),results=results,complete=True,pending=[]))
if __name__=='__main__':run(int(sys.argv[1]))
