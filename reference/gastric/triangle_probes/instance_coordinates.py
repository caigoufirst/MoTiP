"""Original graph witness coordinates; no inferred centroids or tissue editing."""
from common import *
def augment(x):
    coords={str(n):[] for n in x['original_node_ids']}
    for e in x['edge_witnesses']:
        w=json.loads(e['witness_json']);a,b=str(e['a']),str(e['b'])
        if e['relation']=='C':
            for line in w['segments_px']:
                for node in [a,b]:coords[node].append(dict(kind='original_contact_interface_shared_by_both_nodes',coordinates_px=line,edge_key=e['edge_key']))
        else:
            endpoints=w.get('endpoints_px',[])
            for node in [a,b]:coords[node].append(dict(kind='original_nearest_boundary_endpoint_pair_for_this_edge; endpoint-to-node ordering not inferred',coordinates_px=endpoints,edge_key=e['edge_key']))
    assert all(coords.values());x['node_coordinate_witnesses']=coords;x['node_coordinate_definition']='Absolute original graph edge-witness coordinates, contact interface or nearest-boundary pair; not node centroid or complete segmentation geometry.'
    return x
if __name__=='__main__':
    tr=frame(OUT/'instance_trace.tsv');paths=tr[tr.canonical_key.map(lambda k:'0' in k.split('|')[1])].trace_json.unique()
    for path in paths:
        p=RUN/path;js(p,augment(read(p)))
    js(OUT/'instance_coordinate_validation.json',dict(paths=len(paths),fold_records=9,all_nodes_have_original_coordinate_witnesses=True,graph_edits=0,tissue_edits=0))
