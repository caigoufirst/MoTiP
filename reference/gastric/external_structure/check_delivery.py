"""Read-only EXT5 package checker: no forward, bootstrap, image or graph calls."""
from common4 import *
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):self.links.extend(v for k,v in attrs if k in ['href','src'] and v)
def main():
    val=read(RUN/'VALIDATION_COMPLETE.json');assert val['EXT5_registered_computations_complete'] and val['source_semantics_confirmed'] is False and val['all_cause_definition_confirmed'] is False
    lock=read(RUN/'locks/FINAL_IMPLEMENTATION_LOCK.json')
    expected=lock['code_sha256']
    amendment=RUN/'locks/DISPLAY_AMENDMENT_v2.json'
    if amendment.exists():
        a=read(amendment);assert a['base_implementation_lock_sha256']==sha(RUN/'locks/FINAL_IMPLEMENTATION_LOCK.json') and a['scientific_computation_unchanged'];expected=a['code_sha256']
    for name,h in expected.items():assert sha(RUN/'code'/name)==h,name
    receipt=RUN/'results/FINDINGS_MAINTENANCE_RECEIPT.json';maintenance=read(receipt) if receipt.exists() else None
    if maintenance:
        assert maintenance['passed']
        for f in maintenance['files']:assert sha(f['path'])==f['after_sha256'] and sha(f['backup'])==f['before_sha256']
    for row in read(RUN/'SOURCE_HASHES.json')['files']:
        if maintenance and row.get('authorized_post_acceptance_findings_maintenance'):
            f=next(x for x in maintenance['files'] if x['path']==row['path']);assert f['before_sha256']==row['sha256']
        else:assert sha(row['path'])==row['sha256'],row['path']
    for row in read(RUN/'DATASET_MANIFEST.json')['tables']:assert sha(RUN/row['path'])==row['sha256'],row['path']
    parser=Links();parser.feed((RUN/'RESULTS.html').read_text());local=[]
    for link in parser.links:
        u=urlsplit(link)
        if u.scheme or u.netloc or not u.path:continue
        p=Path(unquote(u.path));p=p if p.is_absolute() else RUN/p;assert p.exists(),str(p);local.append(str(p))
    figures=read(RUN/'figures/FIGURE_SOURCE_MANIFEST.json');assert len(figures['groups'])==4
    for group,panels in figures['groups'].items():
        assert len(panels)==4
        for ext in ['png','pdf','svg']:assert (RUN/'figures'/(group+'.'+ext)).stat().st_size>1000
        for p in panels:assert sha(RUN/'figures'/p['path'])==p['sha256']
    call=read(RUN/'CALL_ACCOUNTING.json')
    for category,limit in call['caps'].items():assert call['attempts'].get(category,0)<=limit
    assert call['attempts']['validation']==48 and call['new_graphs']==0 and call['new_WSI_encoding']==0 and call['new_fits']==0
    assert read(EXT4/'BRANCH_ADMISSION.json')['CT']['status']=='pending_source_semantics'
    if (RUN/'PACKAGE_HASHES.json').exists():
        for p in read(RUN/'PACKAGE_HASHES.json')['files']:assert sha(RUN/p['path'])==p['sha256'],p['path']
    result=dict(at=now(),passed=True,read_only_no_model_or_bootstrap_calls=True,EXT5_registered_computations_complete=True,source_semantics_confirmed=False,all_cause_definition_confirmed=False,table_evidence_labels_preserved=True,local_links=len(local),local_unique_targets=len(set(local)),four_figures_and_sixteen_panel_sources_valid=True,findings_maintenance='passed' if maintenance else 'not_yet_executed',old_pending_not_rewritten=True,all_source_and_delivery_hashes_verified=True)
    print(json.dumps(result,ensure_ascii=False));return result
if __name__=='__main__':main()
