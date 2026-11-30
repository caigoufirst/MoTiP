"""Resource-only concurrency expansion; immutable masks/predictor code are untouched.

The original 11-worker queue is already running. Additional patients that have
not entered that queue can start now. After an extra worker passes primitives,
hold its geometry mutex until it exits: any later original-queue worker waits
there, then sees the complete mask checkpoints and skips all nonzero work.
"""
from pathlib import Path
import subprocess,concurrent.futures,time,json,fcntl

RUN=Path(__file__).resolve().parents[1]
EXE='/data/yixuandai/project/envs/contextmotifsurv-v16-3p-v1/bin/python'

def run_patient(patient):
    original=RUN/'logs'/('execute_'+patient+'.log')
    if original.exists():return dict(patient=patient,handled_by='original_queue')
    path=RUN/'logs'/('extra_execute_'+patient+'.log')
    with path.open('w') as log:
        process=subprocess.Popen([EXE,'-B','code/roles_execute.py',patient],cwd=RUN,stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            if '"tag": "J3_original_reference"' in path.read_text():break
            time.sleep(.2)
        if process.poll() is not None:return dict(patient=patient,returncode=process.returncode)
        with (RUN/'cache'/patient/'primitive_build.lock').open('a') as mutex:
            fcntl.flock(mutex,fcntl.LOCK_EX)
            # Resolve a startup race while both workers are still at true zero.
            if original.exists() and '"tag": "J3_original_reference"' in original.read_text():
                process.terminate();process.wait();return dict(patient=patient,handled_by='original_queue_startup_race')
            try:code=process.wait()
            finally:fcntl.flock(mutex,fcntl.LOCK_UN)
    result=dict(patient=patient,returncode=code,geometry_mutex_held_until_complete=True)
    print(json.dumps(result),flush=True);return result

def main():
    lines=(RUN/'protocol/NODE_ROLE_CASES.tsv').read_text().splitlines();head=lines[0].split('\t');rank=head.index('selection_rank');patients=[parts[0] for parts in (line.split('\t') for line in lines[1:]) if int(parts[rank])>=13]
    with concurrent.futures.ThreadPoolExecutor(max_workers=13) as pool:results=list(pool.map(run_patient,patients))
    (RUN/'logs/concurrency_expansion_results.json').write_text(json.dumps(results,indent=2)+'\n')
    assert all(r.get('returncode',0)==0 for r in results),results

if __name__=='__main__':main()
