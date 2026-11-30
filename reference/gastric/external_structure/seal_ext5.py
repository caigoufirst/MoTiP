"""Seal output hashes after independent acceptance and authorized maintenance."""
from common4 import *
def main():
    from check_delivery import main as check
    assert read(RUN/'results/FINDINGS_MAINTENANCE_RECEIPT.json')['passed']
    if (RUN/'PACKAGE_HASHES.json').exists():check();return
    result=check();js(RUN/'results/FINAL_PACKAGE_ACCEPTANCE.json',result)
    files=[]
    for p in sorted(RUN.rglob('*')):
        if not p.is_file() or p.is_symlink():continue
        rel=p.relative_to(RUN)
        if rel.parts[0] in ['cache','logs','vendor_reference','backup','staged_findings']:continue
        if p.name in ['PACKAGE_HASHES.json','forward_accounting.lock']:continue
        files.append(dict(path=str(rel),bytes=p.stat().st_size,sha256=sha(p)))
    js(RUN/'PACKAGE_HASHES.json',dict(at=now(),files=files,scope='all_regular_delivery_tables_figures_codes_locks_receipts_and_saved_datasets; read-only source symlinks/caches/vendor/backups/logs excluded'))
    check()
if __name__=='__main__':main()
