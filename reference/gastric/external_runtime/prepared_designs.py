"""Overlap original-only P2 planning with remaining original geometry preparation."""
from common import *
from worker_policy import WorkerGate
from original_pipeline import run_case
from concurrent.futures import ThreadPoolExecutor,as_completed

def main():
    cases=frame(OUT/'actual_cases.tsv');evaluation=cases[cases.cohort.eq('evaluation59')]
    patients=[p for p in evaluation.patient_id if (RUN/'cache'/p/'PREPARED.json').exists()]
    remaining=len(evaluation)-len(patients)
    gate=WorkerGate('P2_PREPARED_DESIGN');gate.workers=min(gate.workers,16)
    reserved=remaining*20*2**30;gate.budget-=reserved
    assert gate.budget>=5*2**30
    def task(patient):
        with gate.patient(patient):return run_case(patient,'design.py',('P2',))
    done=[]
    with ThreadPoolExecutor(max_workers=gate.workers) as pool:
        for future in as_completed([pool.submit(task,p) for p in patients]):
            done.append(future.result());say('P2_ORIGINAL_ONLY_PLAN_PROGRESS',completed=len(done),total=len(patients),patient=done[-1])
    js(OUT/'P2_PREPARED_DESIGN_WORKERS.json',dict(passed=True,at=now(),patients=done,
        remaining_original_cases=remaining,reserved_for_original_workers_bytes=reserved,**gate.receipt(),
        all59_original_gate_still_required=True,nonzero_model_responses_read=False,new_graph_measurements=0))

if __name__=='__main__':main()
