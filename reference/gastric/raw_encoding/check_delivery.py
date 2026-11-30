"""Read-only final package verification; launches no graph/encoding/model work."""
from runlib import *
from html.parser import HTMLParser

class Links(HTMLParser):
    def __init__(self):super().__init__();self.paths=[]
    def handle_starttag(self,tag,attrs):
        for name,value in attrs:
            if name in ['href','src'] and value:self.paths.append(value)

def main():
    assert read(RUN/'results/FINAL_ACCEPTANCE.json')['passed']
    lock=read(RUN/'locks/EXTERNAL_ANALYSIS_LOCK.json');assert sha(RUN/'locks/QUERY_LOCK.json')==lock['query_sha256']
    for row in rows(RUN/'DELIVERY_MANIFEST.tsv'):
        p=RUN/row['path'];assert p.is_file() and p.stat().st_size==int(row['bytes']) and sha(p)==row['sha256'],('manifest mismatch',row['path'])
    parser=Links();parser.feed((RUN/'RESULTS.html').read_text())
    for path in parser.paths:
        assert '://' not in path and (RUN/path).exists(),('unresolved local link',path)
    for p in (RUN/'figures').glob('*.png'):assert p.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
    stage=read(RUN/'STAGE_GATE_STATUS.json');assert stage['stages']['X5']['stop']=='X5'
    claims=read(RUN/'external_runtime/results/CLAIM_MATRIX.json');assert claims['primary_family_size']==2 and claims['T_never_promoted_to_CT'] and claims['CT_and_OS_pending']
    print('PASS: final artifact hashes, local links, actual-data figures, scope and pending branches.')

if __name__=='__main__':main()
