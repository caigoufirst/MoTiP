"""Bit-exact graph adapter: dynamic forest replaces only BFS connectivity checks."""
from runtime import *
from modules import np,adjusted_rand_score
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

proof=read(ROOT/'audit/null_kernel_equivalence.json')
assert proof['status']=='passed' and proof['all_345_original_patient_graphs'] and proof['all_three_registered_base_seeds']
assert proof['ordered_edge_arrays_and_swap_statistics_identical'] and proof['exact_component_seed_checks']>=6486
assert sha(ROOT/'source/null_kernel.so')==proof['original_kernel_sha256']
assert sha(ROOT/'audit/null_kernel_fast.so')==proof['fast_kernel_sha256']
assert sha(ROOT/'audit/null_kernel_fast.cpp')==proof['fast_source_sha256']
library=ctypes.CDLL(str(ROOT/'audit/null_kernel_fast.so'));kernel=library.connected_swaps
pointer=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
kernel.argtypes=[pointer,ctypes.c_int64,ctypes.c_int64,ctypes.c_uint64,pointer];kernel.restype=ctypes.c_int

def spatial_null(edges,n,scope,patient,base_seed):
    if not len(edges):return edges.copy(),dict(edges=0,swaps=0,attempts=0,exchangeable_edge_fraction=0.,partial_null=True)
    _,cc=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(n,n)),directed=False)
    result=[];stats=[];exchangeable=0
    for comp in np.unique(cc):
        ix=np.flatnonzero(cc[edges[:,0]]==comp)
        if not len(ix):continue
        ee=np.ascontiguousarray(edges[ix],dtype=np.int64);values=np.zeros(3,np.int64)
        seed=seed_for(scope,patient,int(comp),'W_null',seed=base_seed)
        assert kernel(ee,len(ee),n,seed,values)==0
        success,attempts,changed=map(int,values);exchangeable+=changed;result.extend(ee)
        stats.append(dict(component=int(comp),edges=len(ee),successful_swaps=success,attempts=attempts,
            changed_edge_slots=changed,target_met=success>=10*len(ee),derived_seed=seed))
    result=np.array(sorted(map(tuple,result)),int).reshape(-1,2)
    assert len(result)==len(edges) and len(set(map(tuple,result)))==len(result)
    assert np.array_equal(np.bincount(result.ravel(),minlength=n),np.bincount(edges.ravel(),minlength=n))
    _,newcc=connected_components(coo_matrix((np.ones(len(result)),(result[:,0],result[:,1])),shape=(n,n)),directed=False)
    assert adjusted_rand_score(cc,newcc)==1
    fraction=exchangeable/len(edges)
    return result,dict(components=stats,edges=len(edges),exchangeable_edge_fraction=fraction,partial_null=fraction<.5,
        swaps=sum(s['successful_swaps'] for s in stats),attempts=sum(s['attempts'] for s in stats),
        engine='C++17 mt19937_64; same uniform draws and exact decisions as original BFS; dynamic spanning forest connectivity',
        kernel_sha256=proof['fast_kernel_sha256'],semantic_reference_kernel_sha256=proof['original_kernel_sha256'],
        equivalence_receipt=str(ROOT/'audit/null_kernel_equivalence.json'))

def install():
    import modules,representations
    modules.spatial_null=spatial_null;representations.spatial_null=spatial_null
    return dict(status='installed',seed_stream_and_ordered_graphs_unchanged=True,
        scientific_configuration_and_semantic_cache_version_unchanged=True,reference_seconds=proof['reference_seconds'],
        accelerated_seconds=proof['fast_seconds'],kernel_sha256=proof['fast_kernel_sha256'],
        exact_replay_checks=proof['exact_component_seed_checks'])
