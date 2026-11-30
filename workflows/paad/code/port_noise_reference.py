"""Extract pure decoder/noise functions, retaining byte-level provenance."""
from pathlib import Path
import ast,hashlib,json,shutil

def run(bundle,destination):
    root=Path(bundle)/'reference_code/query_noise';out=Path(destination);records=[]
    jobs=[('decoder.py','noise_decoder.py',['prepare','classify','apply'],'import numpy as np\nNEGATIVE,ZERO,POSITIVE,UNCERTAIN,NONIDENTIFIABLE=-1,0,1,2,3\n'),
          ('noise.py','noise_primitives.py',['key','draw','generate'],'import hashlib,json\nimport numpy as np\n')]
    for filename,target,names,header in jobs:
        source=root/filename;text=source.read_text();tree=ast.parse(text);parts=[]
        for name in names:
            node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
            parts.append(ast.get_source_segment(text,node))
        dest=out/target;dest.write_text(header+'\n\n'+'\n\n'.join(parts)+'\n')
        records.append(dict(reference=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),functions=names,
            output=target,output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),body_changes=[]))
    (out/'NOISE_PROVENANCE.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
