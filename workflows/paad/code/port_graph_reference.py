"""Audit-preserving extraction of graph algorithms; excludes historical I/O."""
from pathlib import Path
import ast,hashlib,json
from port_reference import COMMON

def export(bundle,dest):
    source=Path(bundle)/'reference_code/external_crossed';dest=Path(dest)
    records=[]
    def extract(file,name,methods=None):
        path=source/file;raw=path.read_text();tree=ast.parse(raw)
        node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
        if methods is None:segment='\n'.join(raw.splitlines()[node.lineno-1:node.end_lineno])+'\n'
        else:
            segment=f'class {name}:\n'
            for n in node.body:
                if isinstance(n,ast.FunctionDef) and n.name in methods:
                    start=min([n.lineno]+[d.lineno for d in n.decorator_list])
                    segment+='\n'.join(raw.splitlines()[start-1:n.end_lineno])+'\n'
        records.append(dict(source='reference_code/external_crossed/'+file,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),definition=name,methods=methods,extracted_sha256=hashlib.sha256(segment.encode()).hexdigest()))
        return segment
    prefix=COMMON+'''import ctypes, gzip, pickle
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .motif_primitives import iter_numeric_window, _window_locus_components, decode_type
from .geometry_primitives import rect_witness
from .nearest_primitives import nearest_minimum
from common import log as say,write as js
def ah(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()
def div(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.zeros(a.shape,float),where=b!=0)
KERNEL_PATH=None
'''
    pieces=[extract('measurement.py','numeric_key')]
    kernel=extract('measurement.py','APKernal')
    kernel=kernel.replace("str(track(CFG['sources']['AP_kernel']))","str(KERNEL_PATH)")
    pieces.append(kernel)
    names=['enumerate23','ap','groups','components','support','loci','reference_loci','summarize']
    patient=extract('measurement.py','PatientGraph',names)
    patient=patient.replace('apcounts=np.zeros(16,np.int64)','apcounts=np.zeros(len(ds.keypos),np.int64)')
    patient=patient.replace("xy=np.array([[r[8]/(4*r[7]),r[9]/(4*r[7])] for r in loci])", "xy=np.array([[r[8]/(4*r[7]),r[9]/(4*r[7])] for r in loci]).reshape(-1,2)")
    patient=patient.replace('nb=int(bi.max())+1','nb=int(bi.max())+1 if len(bi) else 0')
    pieces.append(patient)
    for name in ['partition','feature_hash','coalesced_union_rectangles','equal_features']:
        pieces.append(extract('tissue_engine.py',name))
    pieces.append(extract('tissue_engine.py','Source',['support_bbox','original_threshold_decision','rebuild']))
    rebuilt=extract('tissue_engine.py','RebuiltGraph',['__init__','canonical_graph_hash','canonical_loci','unit_support'])
    rebuilt=rebuilt.replace('class RebuiltGraph:','class RebuiltGraph(PatientGraph):')
    pieces.append(rebuilt)
    pieces.append(extract('measurement.py','compare_features'))
    out=prefix+'\n\n'.join(pieces)
    (dest/'graph_primitives.py').write_text(out)
    native=dest/'native';native.mkdir(exist_ok=True)
    cpp=source/'native/graph_kernel.cpp';(native/cpp.name).write_bytes(cpp.read_bytes())
    changes=['APKernal shared-library path provided by new build stage; no old binary or runner',
        'PatientGraph: omit historical I/O constructor; export enumerators/summary only',
        'AP_counts length derives from training-owned keypos instead of historical fixed 16',
        'summarize: define zero-locus case (zero arrays); nonempty arithmetic unchanged',
        'Source: omit historical constructor/cache I/O; export geometry-boundary and rebuild methods',
        'RebuiltGraph: omit persist_state historical storage helper; scientific constructor unchanged',
        'hash/log/ratio utilities are local equivalents; all historical paths/subjects excluded']
    (dest/'GRAPH_PROVENANCE.json').write_text(json.dumps(dict(definitions=records,changes=changes,output_sha256=hashlib.sha256(out.encode()).hexdigest(),native_source_sha256=hashlib.sha256(cpp.read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':
    import sys
    export(sys.argv[1],sys.argv[2])
