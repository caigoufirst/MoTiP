"""Seal delivered artifacts after authorized findings maintenance."""
from common4 import *
def main():
    from check_package import main as check
    assert read(RUN/'results/FINDINGS_MAINTENANCE_RECEIPT.json')['passed']
    result=check();js(RUN/'results/FINAL_PACKAGE_ACCEPTANCE.json',result)
    files=[]
    for p in sorted(RUN.rglob('*')):
        if not p.is_file() or p.is_symlink():continue
        rel=p.relative_to(RUN)
        if rel.parts[0] in ['cache','vendor_reference','backup','staged_findings','logs','reference_wheels']:continue
        if p.name in ['PACKAGE_HASHES.json','forward_accounting.lock']:continue
        files.append(dict(path=str(rel),bytes=p.stat().st_size,sha256=sha(p)))
    js(RUN/'PACKAGE_HASHES.json',dict(at=now(),files=files,scope='delivery_code_tables_figures_locks_and_receipts; caches_vendor_backups_logs_excluded'))
    check()
if __name__=='__main__':main()
