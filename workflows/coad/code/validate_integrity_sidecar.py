#!/usr/bin/env python3
"""Fault injection into isolated temporary files; never touch real slice assets."""
from local_method.runtime import *
single_threads()
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import audit_feature_assets as audit
import monitor_integrity as guard


def main():
    checks=[]
    def record(name,passed):
        if not passed:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    with tempfile.TemporaryDirectory(prefix='integrity_fault_fixture_',dir=WORK/'audit') as d:
        root=Path(d);folder=root/'datasets/features/SYNTHETIC';folder.mkdir(parents=True)
        target=folder/'synthetic.bin';target.write_bytes(b'VALID_SYNTHETIC_ASSET')
        row=dict(patient_id='SYNTHETIC_PATIENT',file_id='SYNTHETIC')
        receipt=dict(passed=True,patient_id='SYNTHETIC_PATIENT',artifacts=[artifact(target)])
        with patch.object(audit,'WORK',root):
            audit.verify_receipt(row,'features',receipt);record('valid_committed_artifact_accepted',True)
            target.write_bytes(b'INVALID_SYNTHETIC_ASSET')
            try:audit.verify_receipt(row,'features',receipt)
            except ValueError:rejected=True
            else:rejected=False
            record('corrupted_existing_file_rejected',rejected)
            target.unlink()
            try:audit.verify_receipt(row,'features',receipt)
            except ValueError:rejected=True
            else:rejected=False
            record('missing_committed_file_rejected',rejected)
            target.write_bytes(b'VALID_SYNTHETIC_ASSET')
            for name,r in [('incomplete_receipt',dict(receipt,passed=False)),('wrong_patient',dict(receipt,patient_id='DIFFERENT_PATIENT')),
                           ('artifact_outside_slide',dict(receipt,artifacts=[dict(receipt['artifacts'][0],path=str(root/'outside.bin'))]))]:
                try:audit.verify_receipt(row,'features',r)
                except ValueError:rejected=True
                else:rejected=False
                record(name+'_rejected',rejected)
    GiB=1024**3
    for name,ram,disk,gpu,paused,expected in [
        ('healthy_no_signal',80,200,8000,False,'continue'),('low_RAM_pause_preserve_context',39,200,8000,False,'pause'),
        ('low_disk_pause_preserve_context',80,79,8000,False,'pause'),('low_GPU_memory_pause',80,200,1800,False,'pause'),
        ('recovery_hysteresis_hold',45,200,8000,True,'hold'),('adequate_reserves_resume_same_process',80,200,8000,True,'resume')]:
        record(name,guard.resource_decision(ram*GiB,disk*GiB,gpu,paused)==expected)
    fake=SimpleNamespace(create_time=lambda:1.0,cwd=lambda:str(WORK),cmdline=lambda:['unrelated_process'],status=lambda:'running')
    with patch.object(guard.psutil,'Process',return_value=fake):
        record('unrelated_command_rejected',guard.owned_process(dict(pid=123,created=1.0)) is None)
        record('reused_PID_rejected',guard.owned_process(dict(pid=123,created=2.0)) is None)
    atomic_json(WORK/'audit/INTEGRITY_SIDECAR_VALIDATION.json',dict(at=now(),passed=True,checks=checks,
        real_GPU_processes_signaled=False,real_assets_modified=False,
        code_hashes={str(p.relative_to(WORK)):sha(p) for p in [Path(__file__),WORK/'code/monitor_integrity.py',WORK/'code/audit_feature_assets.py']}))
    log('integrity_sidecar_checks_passed',checks=len(checks))


if __name__=='__main__':main()
