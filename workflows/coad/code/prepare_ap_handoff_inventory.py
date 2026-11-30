#!/usr/bin/env python3
"""Build a receipt-identity inventory while the original CPU run keeps working."""
import datetime,json,os,time,hashlib
from pathlib import Path
W=Path('/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1')

def read(p):return json.loads(Path(p).read_text())
def stamp(path):
    p=Path(path);s=p.stat()
    return dict(path=str(p),device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.pending')
    with temp.open('w') as h:json.dump(value,h,sort_keys=True);h.flush();os.fsync(h.fileno())
    os.replace(temp,path)

def main():
    os.sched_setaffinity(0,{31});at=datetime.datetime.now(datetime.timezone.utc).isoformat()
    launch=read(W/'audit/FORMAL_PIPELINE_LAUNCH.json');controller=launch['pid']
    pids={controller,*[read(W/'audit'/f'FORMAL_FOLD_{i}.json')['pid'] for i in range(5)]}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            fields=(p/'stat').read_text().rsplit(')',1)[1].split()
            if int(fields[1]) in pids:pids.add(int(p.name))
        except (FileNotFoundError,ProcessLookupError):pass
    prior=read(W/'audit/DEMAND_EXECUTION_CPU_HANDOFF.json')
    prior_path=Path(prior['receipt']['path']).parent/'CHECKPOINTS_BEFORE.json'
    previous=read(prior_path);known={a['path'] for a in previous['artifacts']}
    lock=read(W/'locks/ANALYSIS_LOCK.json');rows={r['patient_id']:r for r in lock['cohort']['selected_slides']}
    full=set(lock['full_measurement_scope_ids']);logs=[];completed=[]
    for pid in sorted(pids):
        lp=W/'audit/measurement_execution'/f'{pid}.jsonl'
        if not lp.is_file():continue
        count=0
        with lp.open() as h:
            for line in h:
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                if r.get('status') not in ('new_measurement','verified_cache_read'):continue
                if r['at']<launch['at']:continue
                count+=1;fid=rows[r['patient_id']]['file_id']
                if r['scope_id'] in full:
                    rp=W/'datasets/representations'/r['dictionary_id']/fid/'measurement'/('COMPLETE.json' if r['full'] else 'COARSE_COMPLETE.json')
                else:rp=W/'datasets/compact_backbone_inputs_v2'/r['dictionary_id']/fid/'COMPLETE.json'
                known.add(str(rp));completed.append((r['scope_id'],r['patient_id'],r['full']))
        logs.append(dict(path=str(lp),successful_reads=count,bytes_observed=lp.stat().st_size))
    counts={};model_paths=set()
    for category in ('dictionaries','backbones','complete/panels','complete/outer'):
        root=W/'models'/category;n=0
        if root.exists():
            for d in root.iterdir():
                rp=d/'COMPLETE.json'
                if rp.is_file():known.add(str(rp));model_paths.add(str(rp));n+=1
                if category=='backbones' and (d/'tuning').exists():
                    for f in range(3):
                        folder=d/'tuning'/str(f)
                        if folder.exists():
                            for p in folder.iterdir():
                                if p.suffix=='.json':known.add(str(p));model_paths.add(str(p))
        counts[category]=n
    dest=W/'audit/ap_execution/handoff_inventory'/at.replace(':','-');dest.mkdir(parents=True,exist_ok=False)
    identities=[]
    save(dest/'KNOWN_COMPLETED_PATHS.json',dict(paths=sorted(known),source_logs=logs,prior_verified_inventory=str(prior_path)))
    for i,path in enumerate(sorted(model_paths)):
        identities.append(stamp(path))
        if i%500==0:print(json.dumps(dict(model_checkpoints_inventoried=i,model_paths=len(model_paths),known_receipt_paths=len(known))),flush=True)
    record=dict(at=at,finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),controller_pid=controller,
                CPU_processes=sorted(pids),source_logs=logs,prior_verified_inventory=str(prior_path),
                known_committed_file_identities=identities,model_complete_counts=counts,known_completed_paths=str(dest/'KNOWN_COMPLETED_PATHS.json'),
                verification_scope='Model/tuning checkpoint file-identity preservation; measurement paths indexed from successful consumers, without redundant per-file stat. All payload checks remain with consumers. No claim of full measurement reacceptance.',
                no_broad_graph_walk=True,compute_was_not_suspended=True)
    save(dest/'COMPLETE.json',record)
    save(dest/'CURRENT_COMPLETED_KEYS.json',sorted(set(completed)))
    save(W/'audit/AP_HANDOFF_INVENTORY.json',dict(passed=True,receipt=str(dest/'COMPLETE.json'),known_completed_keys=str(dest/'CURRENT_COMPLETED_KEYS.json'),controller_pid=controller,model_checkpoint_identities=len(identities),indexed_committed_paths=len(known)))
    print(json.dumps(dict(passed=True,files=len(identities),models=counts)),flush=True)

if __name__=='__main__':main()
