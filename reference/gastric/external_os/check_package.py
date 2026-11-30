"""Read-only package integrity check: hashes, links, NA semantics and budgets."""
from common4 import *
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):self.links += [v for k,v in attrs if k in ['href','src'] and v]
def main():
    validation=read(RUN/'VALIDATION_COMPLETE.json');assert validation['technical_completion']
    assert read(RUN/'results/Y5_INDEPENDENT_ACCEPTANCE.json')['passed']
    lock=read(RUN/'CT_OS_ANALYSIS_LOCK.json')
    from lock_integrity import effective_code_hashes
    for name,h in effective_code_hashes(lock).items():assert sha(RUN/'code'/name)==h,name
    for f in read(RUN/'DATASET_MANIFEST.json')['tables']:assert sha(RUN/f['path'])==f['sha256'],f['path']
    for f in read(RUN/'SOURCE_HASHES.json')['files']:assert sha(f['path'])==f['sha256'],f['path']
    parser=Links();parser.feed((RUN/'RESULTS.html').read_text());local=[]
    for link in parser.links:
        u=urlsplit(link)
        if u.scheme or u.netloc or not u.path:continue
        p=Path(unquote(u.path));p=p if p.is_absolute() else RUN/p;assert p.exists(),str(p);local.append(str(p))
    from deliver4 import FIGURES
    for fig in FIGURES:
        for ext in ['png','pdf','svg']:assert (RUN/'figures'/(fig+'.'+ext)).stat().st_size>1000
    accounting=read(RUN/'results/CALL_ACCOUNTING_FINAL.json')
    for k,v in accounting['attempts'].items():assert v<=accounting['caps'][k]
    gate=read(RUN/'BRANCH_ADMISSION.json')
    if gate['CT']['status']!='admitted':assert frame(RUN/'CT_RISK_BLOCKS.tsv').delta_eta.isna().all()
    if gate['OS']['status']!='admitted':assert frame(RUN/'OS_METRICS.tsv').value.isna().all()
    receipt=RUN/'results/FINDINGS_MAINTENANCE_RECEIPT.json';maintenance='not_yet_written'
    if receipt.exists():
        m=read(receipt);assert m['passed']
        for f in m['files']:assert sha(f['path'])==f['after_sha256']
        maintenance='passed'
    if (RUN/'PACKAGE_HASHES.json').exists():
        for f in read(RUN/'PACKAGE_HASHES.json')['files']:assert sha(RUN/f['path'])==f['sha256'],f['path']
    result=dict(at=now(),passed=True,read_only_no_model_calls=True,local_links=len(local),unique_local_targets=len(set(local)),four_figure_groups=True,findings_maintenance=maintenance,technical_completion=True,CT_gate=gate['CT']['status'],OS_gate=gate['OS']['status'])
    print(json.dumps(result,ensure_ascii=False));return result
if __name__=='__main__':main()
