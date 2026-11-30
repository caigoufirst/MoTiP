#!/usr/bin/env python3
"""Four persistent GPU workers; three locked pilots then frozen-encoder cohort QC.

This queue does not fit a cohort dictionary, survival model, or select candidates.
The user-authorized feature-only gate is separate from full graph/C6 acceptance.
"""
from local_method.runtime import *
single_threads()
import argparse
import csv
import fcntl
import signal
import subprocess
import sys
import time


def worker(slot,uuid,cpus):
    os.sched_setaffinity(0,set(cpus))
    from local_method.encoder import open_session,encode,GPUResourceBusy
    from local_method import image_core as core
    import numpy as np
    statepath=WORK/'audit'/f'GPU_WORKER_{slot}.json'
    def state(stage,**kw):
        atomic_json(statepath,dict(at=now(),pid=os.getpid(),slot=slot,GPU_uuid=uuid,stage=stage,CPU_affinity=cpus,**kw))
        log('four_GPU_worker',slot=slot,stage=stage,**kw)
    try:
        state('loading_frozen_encoder')
        session=open_session(uuid)
        import torch
        state('GPU_synthetic_validation',model_resident=True)
        rgb=np.random.RandomState(20261030).randint(20,240,(8,224,224,3),dtype=np.uint8)
        one=core.infer_rgb_batch(session['model'],list(rgb),session['device'])
        two=core.infer_rgb_batch(session['model'],list(rgb.copy()),session['device'])
        if not np.allclose(one,two,rtol=1e-12,atol=1e-12):raise AssertionError('GPU synthetic replay failed')
        output=WORK/'audit'/f'GPU_SYNTHETIC_{slot}.npy';np.save(output,one,allow_pickle=False)
        atomic_json(WORK/'audit'/f'GPU_SYNTHETIC_{slot}.json',dict(at=now(),passed=True,GPU_uuid=uuid,
            input_sha256=array_sha(rgb),output_sha256=array_sha(one),max_repeat_error=float(abs(one-two).max()),
            artifact=artifact(output),FP32=True,TF32=False,AMP=False,batch=8,code_sha256=sha(__file__)))
        # The fourth worker supplies the CPU reference while all four GPU models remain resident.
        if slot==3:
            state('CPU_reference_for_GPU_validation',model_resident=True)
            cpu_model=core.build_uni2(BUNDLE/CONFIG['encoder_checkpoint'],torch.device('cpu'))
            reference=core.infer_rgb_batch(cpu_model,list(rgb[:2]),torch.device('cpu'))
            del cpu_model
            output=WORK/'audit/GPU_CPU_REFERENCE.npy';np.save(output,reference,allow_pickle=False)
            atomic_json(WORK/'audit/GPU_CPU_REFERENCE.json',dict(at=now(),passed=True,artifact=artifact(output),
                input_sha256=array_sha(rgb[:2]),output_sha256=array_sha(reference),atol=1e-4,rtol=1e-4,
                comparison_threshold_frozen_in_code_before_GPU_results=True))
        pilots=read(WORK/'locks/pilot_plan.json')['patients']
        if slot<len(pilots):
            row=pilots[slot];state('pilot_encode',patient_id=row['patient_id'],model_resident=True)
            encode(row,uuid,8,session=session)
            state('pilot_local_K50',patient_id=row['patient_id'],model_resident=True)
            from local_method.dictionary import fit_local
            fit_local(row)
            state('pilot_complete_waiting_feature_gate',patient_id=row['patient_id'],model_resident=True)
        else:state('waiting_feature_gate',model_resident=True)
        gate=WORK/'locks/FEATURE_EXTRACTION_GATE.json'
        while not gate.exists() or not read(gate).get('passed'):
            room();time.sleep(5)
        plan=read(WORK/'locks/FULL_FEATURE_QUEUE.json')
        from local_method.acquisition import acquire
        from local_method.dictionary import fit_local
        completed=0
        for row in plan['rows'][slot::4]:
            state('cohort_pixel_QC',patient_id=row['patient_id'],file_id=row['file_id'],completed=completed,model_resident=True)
            acquired=acquire(row,workers=len(cpus))
            if acquired['valid_positions']<50:
                atomic_json(WORK/'datasets/features'/row['file_id']/'QC_EXCLUDED.json',dict(at=now(),passed=False,
                    reason='fewer_than_50_valid_patches',valid_positions=acquired['valid_positions'],patient_id=row['patient_id']))
                completed+=1;continue
            state('cohort_encode',patient_id=row['patient_id'],file_id=row['file_id'],completed=completed,model_resident=True)
            encode(row,uuid,8,session=session)
            state('cohort_local_K50',patient_id=row['patient_id'],file_id=row['file_id'],completed=completed,model_resident=True)
            fit_local(row);completed+=1
        state('feature_queue_complete',completed=completed,model_resident=True)
        # User requested that model-loaded GPU workers stay available for the next stage.
        # No busy loop, dummy computation, or memory-padding allocation is used.
        while True:time.sleep(30)
    except GPUResourceBusy as ex:
        state('resource_race',error=repr(ex),passed=False);raise SystemExit(75)
    except Exception as ex:
        state('failed',error=repr(ex),passed=False);raise


def make_gate():
    import numpy as np
    pilots=read(WORK/'locks/pilot_plan.json')['patients'];paths=[]
    for row in pilots:
        for kind in ['features','local_dictionary']:
            p=WORK/'datasets'/kind/row['file_id']/'COMPLETE.json'
            if not p.exists() or not read(p).get('passed'):return False
            paths.append(p)
    tests=[WORK/'audit'/f'GPU_SYNTHETIC_{i}.json' for i in range(4)]
    ref=WORK/'audit/GPU_CPU_REFERENCE.json'
    if not ref.exists() or not all(p.exists() for p in tests):return False
    reference=read(ref)
    if not reference['passed']:raise AssertionError('CPU reference failed')
    base=np.load(reference['artifact']['path'],allow_pickle=False)
    comparisons=[]
    for p in tests:
        r=read(p)
        if not r['passed'] or sha(r['artifact']['path'])!=r['artifact']['sha256']:raise AssertionError('GPU test artifact invalid')
        a=np.load(r['artifact']['path'],allow_pickle=False)[:2]
        if not np.allclose(a,base,atol=1e-4,rtol=1e-4):raise AssertionError('CPU/GPU reference comparison failed')
        comparisons.append(dict(GPU_uuid=r['GPU_uuid'],max_abs_error=float(abs(a-base).max())))
    for p in paths:
        r=read(p)
        if not reusable(p,r['input']):raise AssertionError('Pilot receipt artifact mismatch')
    room()
    atomic_json(WORK/'locks/FEATURE_EXTRACTION_GATE.json',dict(at=now(),passed=True,
        scope='fixed per-slide QC, frozen UNI2 features and within-slide K50 only',
        user_authorization='Run formal slides immediately after tests and keep GPUs resident',
        independent_full_graph_pilot_acceptance=False,formal_model_fitting_authorized=False,
        model_candidate_rules_still_required=True,CPU_GPU_comparisons=comparisons,
        pilot_receipts=[artifact(p) for p in paths],tests=[artifact(p) for p in tests]+[artifact(ref)],
        resource_reserves=room(),code_sha256=sha(__file__)))
    return True


def supervisor():
    lease=(WORK/'locks/engineering_continuation.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from local_method.encoder import gpu_snapshot
    devices=[d for d in gpu_snapshot()['devices'] if d['idle']][:4]
    if len(devices)!=4:raise RuntimeError('Four idle GPUs required at launch')
    room();pilot=read(WORK/'locks/pilot_plan.json')['patients']
    if len(pilot)!=3:raise ValueError('Exactly the three locked engineering pilots are required')
    for name in ['FEATURE_EXTRACTION_GATE.json']:
        p=WORK/'locks'/name
        if p.exists():raise RuntimeError('Existing gate: use explicit verified resume rather than overwrite')
    intake=list(csv.DictReader((WORK/'audit/patient_intake.tsv').open(),delimiter='\t'))
    candidates={r['patient_id'] for r in intake if r['preliminary_survival_candidate']=='True'}
    slides=list(csv.DictReader((WORK/'audit/patient_slide_map.tsv').open(),delimiter='\t'))
    rows=[r for r in slides if r['patient_id'] in candidates and r['primary_diagnostic_slide_eligible']=='True' and
          r['identity_checks_passed']=='True' and r['header_opened']=='True' and r['mpp_reference_range_and_isotropy_pass']=='True']
    pilot_ids={r['file_id'] for r in pilot}
    rows=sorted([r for r in rows if r['file_id'] not in pilot_ids],key=lambda r:(r['selection_sha256'],r['file_id']))
    atomic_json(WORK/'locks/FULL_FEATURE_QUEUE.json',dict(at=now(),rows=rows,slides=len(rows),patients=len({r['patient_id'] for r in rows}),
        definition='All technically eligible primary slides of positive-follow-up candidates; no final patient/main-slide selection implied',
        survival_response_used=False,analysis_cohort_not_final=True,not_training_or_candidate_selection=True,
        completed_pilot_slides_retained=sorted(pilot_ids),maximum_GPUs=4))
    atomic_json(WORK/'locks/FOUR_GPU_AUTHORIZATION.json',dict(at=now(),user_requests=['用四张空闲gpu','跑完测试直接跑正式切片，不要释放gpu'],
        max_GPU=4,max_CPU=16,numeric_threads=1,patient_pilot_ceiling=3,retain_loaded_models=True,
        scientific_protocol_changes=False,full_graph_and_C6_acceptance_not_bypassed=True))
    allowed=sorted(os.sched_getaffinity(0));children={};logs=[];stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    for slot,g in enumerate(devices):
        cpus=allowed[slot*4:slot*4+4]
        if not cpus:raise RuntimeError('Insufficient CPU affinity for four workers')
        f=(WORK/'logs'/f'four_GPU_worker_{slot}.log').open('a');logs.append(f)
        child=subprocess.Popen([str(WORK/'env/training/bin/python'),__file__,'--worker',str(slot),'--uuid',g['uuid'],'--cpus',','.join(map(str,cpus))],
            cwd=WORK,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        children[slot]=child
    log('four_GPU_started',pid=os.getpid(),workers={str(k):p.pid for k,p in children.items()},queued_slides=len(rows))
    gated=False
    try:
        while not stopping:
            states=[]
            for slot,child in children.items():
                p=WORK/'audit'/f'GPU_WORKER_{slot}.json'
                states.append(dict(slot=slot,pid=child.pid,exit_code=child.poll(),state=read(p) if p.exists() else None))
            if not gated:gated=make_gate()
            status=dict(at=now(),pid=os.getpid(),active=True,max_GPU=4,workers=states,
                stage='four_GPU_cohort_features' if gated else 'four_GPU_pilot',feature_gate_passed=gated,
                formal_fitting_allowed=False,queued_slides=len(rows),passed=False)
            atomic_json(WORK/'audit/FOUR_GPU_RUN.json',status)
            atomic_json(WORK/'audit/ENGINEERING_CONTINUATION.json',status)
            snap=gpu_snapshot()
            atomic_json(WORK/'audit/GPU_MONITOR.json',dict(snap,pid=os.getpid(),active=True,poll_ok=True,
                poll_seconds=10,owned_GPU_UUIDs=[g['uuid'] for g in devices],idle_devices=[g['uuid'] for g in snap['devices'] if g['idle']],
                scientific_success_claimed=False))
            if all(c.poll() is not None for c in children.values()):raise RuntimeError('All four GPU workers exited; inspect their failure logs')
            time.sleep(10)
    finally:
        if stopping:
            for child in children.values():
                if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        for f in logs:f.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);ap.add_argument('--uuid');ap.add_argument('--cpus');args=ap.parse_args()
    if args.worker is None:supervisor()
    else:worker(args.worker,args.uuid,list(map(int,args.cpus.split(','))))
