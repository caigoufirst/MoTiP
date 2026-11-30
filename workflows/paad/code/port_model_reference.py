"""Extract reviewed, path-independent numerical training definitions."""
from pathlib import Path
import ast,hashlib,json,sys
from port_reference import COMMON

def export(bundle,dest,supplemental):
    source=Path(bundle)/'reference_code';dest=Path(dest);supplemental=Path(supplemental)
    records=[]
    def extract(path,names):
        raw=path.read_text();nodes={n.name:n for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};out=[]
        for name in names:
            node=nodes[name];start=min([node.lineno]+[n.lineno for n in node.decorator_list]);text='\n'.join(raw.splitlines()[start-1:node.end_lineno])+'\n';out.append(text)
            records.append(dict(source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),definition=name,first_line=start,last_line=node.end_lineno,definition_sha256=hashlib.sha256(text.encode()).hexdigest(),modification='none'))
        return '\n'.join(out)
    specs=[('pca_primitives.py',source/'training_core/features.py',['pca_fit'],'from scipy.linalg import eigh\nfrom .cox_primitives import standardizer\n'),
        ('triangle_primitives.py',source/'triangle_probes/representation.py',['canonical','helmert','encode_group','ledger_group'],'PAIRS=[(0,1),(0,2),(1,2)]\n'),
        ('model_primitives.py',source/'triangle_probes/common.py',['legacy_state','oneSE','calibration'],'from scipy.optimize import minimize\nfrom scipy.special import expit\nLAM=[10.,1.,.1,.01]\n'),
        ('rank_primitives.py',source/'training_core/prior_experiment.py',['candidate_summary'],''),
        ('ap_discovery_primitives.py',supplemental/'extent_features.py',['decode','inventory','select_pattern_ids'],'from itertools import combinations,permutations\n'+extract(supplemental/'extent_common.py',['weights']))]
    for output,path,names,prefix in specs:(dest/output).write_text(COMMON+prefix+'\n'+extract(path,names))
    (dest/'MODEL_PROVENANCE.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':export(*sys.argv[1:])
