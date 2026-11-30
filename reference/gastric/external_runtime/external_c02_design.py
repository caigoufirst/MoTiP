"""Original C02 mother-graph target and unchanged V1.13 general spatial matching."""
from external_design import *
import ast
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_bipartite_matching

V113=BASE/'baseline_motif_graph_validation_v1_13_20261017_114452'
OPS=['G_C02_BC_CP','G_TRI_PCP_OPEN','G_TRI_PCC_OPEN','G_TRI_PPP_OPEN']
FLAGS=dict(zip(OPS,['M_C02','M_PCP','M_PCC','M_PPP']))
TIERS={'R0_strict':.25,'R05_diagnostic':.5,'R1_context':None}
SCALAR_FLIP=[3,4,5,0,1,2,6,7]

def frozen_functions():
    namespace=dict(globals())
    for name,wanted in [('g1_lock.py',{'c02_role','edge_features'}),('matching.py',{'pair_details','solve'})]:
        tree=ast.parse((V113/'code'/name).read_text());functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
        assert {n.name for n in functions}==wanted
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(V113/'code'/name),'exec'),namespace)
    return namespace

def add_c02(patient):
    path=RUN/'datasets/design'/(patient+'.json');p=read(path)
    if isinstance(p['C02_graph'],dict):return p
    src,g,m=original(patient);functions=frozen_functions();pools={op:set() for op in OPS};exposure=defaultdict(Counter);targets=[]
    for w,(keys,masks) in g.base_ap.items():
        for mask in masks[keys==src.ds.keys16[1]]:
            pair,ids,mappings=functions['c02_role'](g,w,mask);pools[OPS[0]].add(pair)
            nodes=min(mappings,key=lambda ns:tuple(g.parent_identity[n] for n in ns));identity='|'.join(g.parent_identity[n] for n in nodes)+'|'+str((g.windows[w]['i'],g.windows[w]['j']))
            targets.append(dict(pair=list(pair),nodes=list(nodes),witness_window=int(w),support_identity=identity,sort_key=hash_order('OPT3_C02',patient,src.record.wsi_id,identity)))
    for r in g.base_loci:
        if r[3]!=2 or r[5] not in TYPES.values():continue
        bg=next(k for k,v in TYPES.items() if v==r[5]);pair=tuple(sorted(p for p in r[:3] if g.states[p]==2));pools['G_TRI_'+bg+'_OPEN'].add(pair)
        for w in r[6]:exposure[pair][bg]+=1
    for w,a,b,code,length,distance in g.geometry_rows:
        if code:g.edge_witness[w,a,b].update(length_px=int(length),distance_sq=int(distance))
    p['C02_graph']=dict(applicable=bool(targets),target=None,matched=None,matching_status='no_C02_original_target',original_instances=len(targets),source_functions={name:sha(V113/'code'/name) for name in ['g1_lock.py','matching.py']})
    if not targets:js(path,p);return p
    target=min(targets,key=lambda r:r['sort_key']);catalog=functions['edge_features'](g,pools,exposure);scales=read(V113/'results/matching_scales.json')['SD']['C_to_P']
    pairs,balance,capacity,_=functions['solve'](catalog,OPS[0],np.asarray(scales),'R1_context')
    selected=next((q for q in pairs if [q['M_a'],q['M_b']]==target['pair']),None)
    p['C02_graph'].update(target=target,capacity=capacity,matching_tier='R1_context',matching_scale_sha256=sha(V113/'results/matching_scales.json'),matching_status='matched' if selected else 'fixed_target_unmatched_keep_target',matched=selected)
    for arm,pair in [('target',target['pair']),('matched',[selected['L_a'],selected['L_b']] if selected else None)]:
        if pair is None:continue
        ops=make_ops(g,pair,1,2);mid=patient+'_R_'+hash_order('EXT3_PHYSICAL_RELATION',patient,repr(ops))[:20]
        p['masks'].append(dict(mask_id=mid,kind='relation',pair=list(pair),operations=ops,changed_pixels=0,actual_fraction_S02=None,C02_arm=arm))
        p['C02_graph'][arm+'_state_id']=mid
    pd.DataFrame(balance).to_csv(RUN/'cache'/patient/'C02_MATCHING_BALANCE.tsv',sep='\t',index=False)
    # Bind only the two registered bc input transfers at the existing common k.
    operations=frame(BASE/'baseline_motif_c02_c03_v1_6_20261016_161920/protocol/C02_C03_OPERATIONS.tsv')
    p['C02_C03_pair']['operations']=operations[operations.operation_id.isin(['CP02_BC','CP03_BC'])].to_dict('records')
    js(path,p);return p
