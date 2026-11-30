"""Two additional workers only after measured OPT1 capacity acceptance.

The original cases remain immutable; per-task file locks and COMPLETE guards
ensure each physical scientific state is run once when queues overlap.
"""
from common import *
from pipeline import run_tasks

if __name__=='__main__':
    gate=read(OUT/'RESOURCE_GATE_WORKERS4.json');assert gate['passed']
    targets=read(RUN/'locks/ORIGINAL_TARGET_SELECTION_LOCK.json')['targets'];patients=sorted({r['patient_id'] for typ in ['C02','PCP'] for r in targets[typ]},reverse=True);tasks=[('science_opt.py','OPT3',p) for p in patients]
    tasks += [('science_opt.py','OPT4',r['patient_id']) for r in reversed(targets['PCC'])]
    tasks += [('mpack_opt.py',r['patient_id']) for r in read(RUN/'locks/OPT5_LOCK.json')['cases']]
    run_tasks(tasks,'SCIENCE_EXTRA_POST_CAPACITY')
