#!/usr/bin/env python3
"""Bounded, reversible I/O-class change on the current own CPU readers only."""
import ctypes
import json
import os
import platform
import time
import sys
from pathlib import Path

W=Path('/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1')

def save(name,value):
    p=W/'audit'/name;t=p.with_suffix('.pending');t.write_text(json.dumps(value,indent=2)+'\n');os.replace(t,p)

def identity(pid):
    s=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return int(s[19])

def main():
    assert platform.machine()=='x86_64'
    libc=ctypes.CDLL(None,use_errno=True)
    def get(pid):
        r=libc.syscall(252,1,pid)
        if r<0:raise OSError(ctypes.get_errno(),'ioprio_get')
        return r
    def set_(pid,value):
        if libc.syscall(251,1,pid,value)<0:raise OSError(ctypes.get_errno(),'ioprio_set')
    validation=int(sys.argv[1]) if len(sys.argv)>1 else 1479142;vid=identity(validation)
    folds={json.loads((W/'audit'/f'FORMAL_FOLD_{f}.json').read_text())['pid'] for f in range(5)}
    readers=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            pid=int(p.name);command=(p/'cmdline').read_bytes().split(b'\0')
            stat=(p/'stat').read_text().rsplit(')',1)[1].split()
            if int(stat[1]) not in folds or b'--multiprocessing-fork' not in command:continue
            assert p.stat().st_uid==os.getuid() and command[0].decode()==str(W/'env/numeric/bin/python')
            readers.append(dict(pid=pid,identity=identity(pid),original_ioprio=get(pid)))
        except (FileNotFoundError,ProcessLookupError):continue
    assert len(readers)==30
    record=dict(started=time.time(),validation_pid=validation,CPU_readers=readers,maximum_seconds=600,GPU_touched=False,processes_suspended_or_killed=False)
    for name in ('IO_VALIDATION_PRIORITY_STARTED.json','IO_VALIDATION_PRIORITY_RESTORED.json'):
        old=W/'audit'/name
        if old.exists():
            archive=W/'audit/io_priority_history';archive.mkdir(exist_ok=True)
            os.replace(old,archive/(str(time.time_ns())+'_'+name))
    save('IO_VALIDATION_PRIORITY_STARTED.json',record)
    changed=[]
    try:
        for r in readers:
            set_(r['pid'],3<<13);changed.append(r)
        deadline=time.monotonic()+600
        while time.monotonic()<deadline:
            try:
                if identity(validation)!=vid:break
                if (Path('/proc')/str(validation)/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z':break
            except FileNotFoundError:break
            time.sleep(5)
    finally:
        restored=[];exited=[]
        for r in changed:
            try:
                if identity(r['pid'])==r['identity']:
                    set_(r['pid'],r['original_ioprio']);assert get(r['pid'])==r['original_ioprio'];restored.append(r['pid'])
                else:exited.append(r['pid'])
            except FileNotFoundError:exited.append(r['pid'])
        save('IO_VALIDATION_PRIORITY_RESTORED.json',dict(record,finished=time.time(),restored=restored,already_exited=exited,passed=len(restored)+len(exited)==len(changed)))

if __name__=='__main__':main()
