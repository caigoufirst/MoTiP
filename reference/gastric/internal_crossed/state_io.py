from abl_utils import *

def persist_graph(g,folder):
    from tissue_engine import RebuiltGraph
    RebuiltGraph.persist_state(g,folder)
    rows=[(w,int(k),int(m)) for w,(kk,mm) in g.base_ap.items() for k,m in zip(kk,mm)]
    pd.DataFrame(rows,columns=['window_ordinal','canonical_key','node_mask']).astype({'canonical_key':'uint64'}).to_parquet(folder/'ap_instances.parquet',index=False,compression='zstd')
    pd.DataFrame([dict(window_ordinal=w,position=j,parent_id=int(p)) for w,ps in g.nodes.items() for j,p in enumerate(ps)]).to_parquet(folder/'window_nodes.parquet',index=False,compression='zstd')
    pd.DataFrame([dict(window_ordinal=w,**{k:int(row[k]) for k in ['i','j','x0','y0','x1','y1']},is_AP=w in g.ap_window_set,is_coarse=w<g.coarse_nw) for w,row in enumerate(g.windows)]).to_parquet(folder/'windows.parquet',index=False,compression='zstd')

def source_identity(src):
    source=arrays(H/'cache'/src.patient/'source_array_identity.npz')
    assert np.array_equal(source['labels'],src.states) and np.array_equal(source['patch_ids'],src.ids)
    assert np.array_equal(source['pixels'],src.pixels) and np.array_equal(source['old_parents'],src.old.region_id.to_numpy())
    assert sha(src.cache/'source_array_identity.npz')==sha(H/'cache'/src.patient/'source_array_identity.npz')
    assert np.array_equal(src.stats[:,0],src.pixels)
    return source
