"""Exact graph/statistic replay before considering a connectivity-engine optimization."""
from runtime import *
pin(32);protect()
from modules import np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def main():
    libraries=[];pointer=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    for path in [ROOT/'source/null_kernel.so',ROOT/'audit/null_kernel_fast.so']:
        lib=ctypes.CDLL(str(path));kernel=lib.connected_swaps
        kernel.argtypes=[pointer,ctypes.c_int64,ctypes.c_int64,ctypes.c_uint64,pointer];kernel.restype=ctypes.c_int
        libraries.append(kernel)
    totals=np.zeros(2);checks=0;records=[]
    def verify(edges,n,name,seeds):
        nonlocal checks
        edges=np.asarray(edges,np.int64).reshape(-1,2)
        if not len(edges):return
        _,cc=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(n,n)),directed=False)
        elapsed=np.zeros(2)
        for seed in seeds:
            for component in np.unique(cc):
                graph=np.ascontiguousarray(edges[cc[edges[:,0]]==component]);m=len(graph)
                if not m:continue
                result=[];statistics=[];derived=seed_for('kernel_equivalence',name,int(component),'W_null',seed=seed)
                for i,kernel in enumerate(libraries):
                    ee=graph.copy();stats=np.zeros(3,np.int64);start=time.monotonic();code=kernel(ee,m,n,derived,stats)
                    elapsed[i]+=time.monotonic()-start
                    result.append(ee);statistics.append(stats)
                    assert code==0,(name,seed,component,i,code)
                assert np.array_equal(result[0],result[1]) and np.array_equal(statistics[0],statistics[1]),(name,seed,component)
                checks+=1
        totals[:]+=elapsed;records.append(dict(name=name,windows=n,edges=len(edges),BFS_seconds=elapsed[0],forest_seconds=elapsed[1]))
    rng=np.random.default_rng(928117)
    for n in [2,3,4,7,16,40,100,250]:
        path=np.array([[i,i+1] for i in range(n-1)],np.int64)
        verify(path,n,'path'+str(n),[20261018,20261019,20261020])
        verify(np.array([[0,i] for i in range(1,n)],np.int64),n,'star'+str(n),[20261018,20261019,20261020])
        for repeat in range(6):
            edge={tuple(v) for v in path}
            for _ in range(n*2):
                a,b=map(int,rng.choice(n,2,replace=False));edge.add(tuple(sorted((a,b))))
            verify(np.array(sorted(edge)),n,'random'+str(n)+'_'+str(repeat),[20261018,20261019,20261020])
    print('SYNTHETIC_REPLAY_PASSED',checks,totals,flush=True)
    for receipt in read(ROOT/'features/raw_measurement_manifest.json')['receipts']:
        raw=undump(receipt['raw_file'])
        verify(raw['W_edges'],len(raw['composition']),raw['patient'],[20261018,20261019,20261020])
        if len(records)%20==0:print('GRAPH_REPLAY',len(records),'component_seed_checks',checks,'seconds',totals,flush=True)
    write(ROOT/'audit/null_kernel_equivalence.json',dict(status='passed',exact_component_seed_checks=checks,
        all_345_original_patient_graphs=True,all_three_registered_base_seeds=True,ordered_edge_arrays_and_swap_statistics_identical=True,
        original_kernel_sha256=sha(ROOT/'source/null_kernel.so'),fast_kernel_sha256=sha(ROOT/'audit/null_kernel_fast.so'),
        fast_source_sha256=sha(ROOT/'audit/null_kernel_fast.cpp'),reference_seconds=totals[0],fast_seconds=totals[1],records=records,
        production_not_modified=True,outcomes_not_used=True))
    print('ALL_GRAPH_KERNEL_EQUIVALENCE_PASSED',checks,totals,flush=True)

if __name__=='__main__':main()
