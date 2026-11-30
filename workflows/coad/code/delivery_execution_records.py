"""Include execution locks/gates and exact resume environment in final delivery."""
from local_method.runtime import *
import tarfile


def activate(policy_path):
    from local_method import final_delivery
    policy=read(policy_path)
    if artifact(__file__) not in policy['adapter_files']:raise ValueError('Delivery adapter not in frozen execution lock')
    original_text,original_deliver=final_delivery.atomic_text,final_delivery.deliver
    def text(path,value):
        if Path(path).name=='README_REPRODUCE.txt':
            value+='\nRequired execution environment for the optimized continuation (same scientific analysis lock):\n'
            value+='\n'.join('  export '+k+'='+v for k,v in policy['launch_environment'].items())+'\n'
            value+='See EXECUTION_LOCKS_AND_VALIDATION.tar.gz and code/README_IO_EXECUTION.txt for numerical gates, source attestation, CPU handoff and retained-asset rules.\n'
        return original_text(path,value)
    def deliver():
        out=Path(CONFIG['output_root']);out.mkdir(parents=True,exist_ok=True)
        if not (out/'DELIVERY_COMPLETE.json').exists():
            names=['IO_EXECUTION_VALIDATION.json','DICTIONARY_IO_VALIDATION.json','IO_COMPACT_COMMIT_VALIDATION.json',
                   'IO_BOOTSTRAP_VALIDATION.json','IO_BOOTSTRAP_PROBE.json','IO_EXECUTION_CPU_HANDOFF.json',
                   'DEMAND_EXECUTION_VALIDATION.json','DEMAND_PROVIDER_VALIDATION.json','DEMAND_BOOTSTRAP_VALIDATION.json',
                   'DEMAND_EXECUTION_CPU_HANDOFF.json','DIGEST_CACHE_VALIDATION.json','DIGEST_CACHE_BOOTSTRAP_VALIDATION.json',
                   'DIGEST_CACHE_CPU_HANDOFF.json','MEASUREMENT_TASK_AUDIT_V1.json','REQUIRED_SCOPE_PATIENT_TASKS_V1.tsv']
            target=out/'EXECUTION_LOCKS_AND_VALIDATION.tar.gz';tmp=target.with_name(target.name+'.pending')
            paths=[Path(policy_path),*[Path(a['path']) for a in policy['previous_policies']],
                   *[WORK/'audit'/n for n in names],WORK/'code/README_IO_EXECUTION.txt',WORK/'locks/MEASUREMENT_DEMAND_V1.json']
            with tarfile.open(tmp,'w:gz') as tar:
                for p in paths:
                    if not p.exists():raise ValueError('Missing required execution record '+str(p))
                    tar.add(p,arcname=str(p.relative_to(WORK)))
            os.replace(tmp,target)
            atomic_json(out/'EXECUTION_RECORDS.json',dict(at=now(),execution_policy=artifact(policy_path),
                        analysis_lock=policy['analysis_lock'],archive=artifact(target),scientific_changes=False))
        return original_deliver()
    final_delivery.atomic_text,final_delivery.deliver=text,deliver
