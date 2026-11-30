"""Add AP execution evidence and the latest continuation environment to delivery."""
from local_method.runtime import *
import tarfile


def activate(policy_path):
    from local_method import final_delivery
    policy = read(policy_path)
    if artifact(__file__) not in policy['adapter_files']:
        raise ValueError('AP delivery adapter not frozen')
    original_text, original_deliver = final_delivery.atomic_text, final_delivery.deliver
    def text(path, value):
        result = original_text(path, value)
        if Path(path).name == 'README_REPRODUCE.txt':
            p = Path(path)
            content = p.read_text()+'\nLatest AP execution continuation environment (supersedes earlier environment block):\n'
            content += '\n'.join('  export '+k+'='+v for k,v in policy['launch_environment'].items())+'\n'
            content += 'Lossless AP bundles, consumed-input checks and shared verified source hashes are documented in AP_EXECUTION_LOCKS_AND_VALIDATION.tar.gz.\n'
            temp = p.with_name(p.name+'.pending')
            with temp.open('w') as handle:
                handle.write(content);handle.flush();os.fsync(handle.fileno())
            os.replace(temp, p)
        return result
    def deliver():
        out = Path(CONFIG['output_root']);out.mkdir(parents=True,exist_ok=True)
        if not (out/'DELIVERY_COMPLETE.json').exists():
            target = out/'AP_EXECUTION_LOCKS_AND_VALIDATION.tar.gz'
            paths = [Path(policy_path), *[Path(a['path']) for a in policy['adapter_files']],
                     *[Path(a['path']) for a in policy['validations']],
                     WORK/'audit/AP_BOOTSTRAP_VALIDATION.json',WORK/'audit/AP_EXECUTION_CPU_HANDOFF.json',
                     WORK/'code/README_AP_EXECUTION.txt']
            temp = target.with_name(target.name+'.pending')
            with tarfile.open(temp,'w:gz') as archive:
                for p in paths:
                    if not p.is_file():raise ValueError('Missing AP execution evidence '+str(p))
                    archive.add(p,arcname=str(p.relative_to(WORK)))
            os.replace(temp,target)
            atomic_json(out/'AP_EXECUTION_RECORDS.json',dict(at=now(),execution_policy=artifact(policy_path),
                        analysis_lock=policy['analysis_lock'],archive=artifact(target),scientific_changes=False))
        return original_deliver()
    final_delivery.atomic_text,final_delivery.deliver = text,deliver
