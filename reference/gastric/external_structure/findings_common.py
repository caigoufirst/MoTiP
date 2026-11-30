"""Authorized five-file findings update, after independent acceptance.

Stdlib-only child process: exact destination allowlist, staged verification,
byte-preserved historical prose, and backups before any replacement.
"""
import pathlib,json,hashlib,shutil,datetime,re,html,os
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
RUN=pathlib.Path(__file__).resolve().parents[1]
DEST=RUN.parent/'baseline_motif_perturbation_plan_20261015/results'
NAMES=['MOTIF_INTERPRETABILITY_FINDINGS.md','MOTIF_INTERPRETABILITY_FINDINGS.html','MOTIF_INTERPRETABILITY_FINDINGS_EVIDENCE.json','MOTIF_INTERPRETABILITY_FINDINGS_SOURCES.json','MOTIF_INTERPRETABILITY_FINDINGS_VALIDATION.json']
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def save(p,x):pathlib.Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links += [v for k,v in attrs if k in ['href','src'] and v]
def linkcheck(text):
    parser=Links();parser.feed(text);local=[];missing=[]
    for link in parser.links:
        u=urlsplit(link)
        if u.scheme or u.netloc or not u.path:continue
        p=pathlib.Path(unquote(u.path));p=p if p.is_absolute() else DEST/p;local.append(str(p))
        if not p.exists():missing.append(str(p))
    assert not missing,missing
    return len(local),len(set(local))
def source_paths(obj):
    found=set()
    if isinstance(obj,dict):
        for k,v in obj.items():
            if isinstance(k,str) and k.startswith('/') and isinstance(v,dict) and 'sha256' in v:found.add(k)
            found |= source_paths(v)
    elif isinstance(obj,list):
        for v in obj:found |= source_paths(v)
    return found
