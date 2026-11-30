"""User-authorized CPU concurrency: 28 additional + four existing <=32."""
from common import *
from pipeline import run_tasks

if __name__=='__main__':
    assert read(OUT/'RESOURCE_GATE_WORKERS32.json')['passed']
    targets=read(RUN/'locks/ORIGINAL_TARGET_SELECTION_LOCK.json')['targets'];tasks=[]
    for patient in sorted({r['patient_id'] for typ in ['C02','PCP'] for r in targets[typ]}):
        # This first-generation process started before task-lock instrumentation.
        # Its owning queue finishes it; do not race it with an additional worker.
        if patient=='TCGA-BR-8361':continue
        if not (RUN/'datasets/OPT3'/patient/'COMPLETE.json').exists():tasks.append(('science_opt.py','OPT3',patient))
    for r in targets['PCC']:
        if not (RUN/'datasets/OPT4'/r['patient_id']/'COMPLETE.json').exists():tasks.append(('science_opt.py','OPT4',r['patient_id']))
    for r in read(RUN/'locks/OPT5_LOCK.json')['cases']:
        if not (RUN/'datasets/OPT5'/r['patient_id']/'COMPLETE.json').exists():tasks.append(('mpack_opt.py',r['patient_id']))
    run_tasks(tasks,'SCIENCE_USER32')
