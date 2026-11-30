"""Independent OPT6 validator: saved matrices/loci/inputs and scalar frozen equations.

No production tissue, relation-measurement or predictor module is imported.
"""
from common import *
from repository import Repository
from independent_measure import inspect_state,independent_locus_enumeration,components,canonical_AP
from independent_forward import backbone
from fractions import Fraction
import traceback

def independent_predict(ds,b,feat,row):
    grid=np.linspace(730/12,730,12);bone=backbone(b['bone_path'],feat,ds.co,[row],ds.cg,grid)
    n=np.asarray(feat['AP_counts'][:16 if b['representation']=='EXT16' else 9],float);keys=ds.keys16[:len(n)];order=(keys>>np.uint64(60)).astype(int)-4
    den=np.asarray(feat['opportunities'])[order];frac=np.zeros_like(n);np.divide(n,den,out=frac,where=den>0)
    raw=np.r_[np.log1p(n/ds.m['areas'][row]),np.sqrt(frac)]
    if 'groups' in b['state']:
        amounts=[];allocation=[]
        from independent_measure import triangle_type
        def numeric(k):
            ss,ee=k.split('|');s=[int(x[1:]) for x in ss.split('.')];e=['0CP'.index(x) for x in ee];return triangle_type(2,*s,*e)
        for g in b['state']['groups']:
            counts=np.array([feat['type_counts'].get(numeric(k),0) for k in g['keys']],float);total=float(counts.sum());a=np.log1p(total/ds.m['areas'][row]);p=counts/total if total else np.asarray(g['pi']);amounts.append(a)
            if len(g['x_cols']):allocation.extend(a*((p-np.asarray(g['pi']))@g['H']))
        raw=np.r_[raw,amounts,allocation]
    st=b['state'];x=(raw[st['keep']]-st['mean'])/st['scale'];x[st.get('zero_design_positions',[])]=0;inc=float(x@b['beta']);eta=float(np.asarray(bone['eta']).ravel()[0])+inc;logh=float(bone['logH'][...,-1].ravel()[0])+inc
    return dict(eta=eta,risk730=float(-np.expm1(-np.exp(logh))),raw=raw)

def source_assets(rec):
    task=read(rec.task_path);f=frame(Path(task['prepared_dir'])/'valid_patch_support.parquet');a=frame(rec.assignment_path).set_index('patch_id').loc[f.patch_id];m=frame(rec.parent_mapping).set_index('patch_id').loc[f.patch_id]
    source=dict(labels=a.probe_state.to_numpy(np.int32),patch_ids=f.patch_id.to_numpy(str),pixels=f.effective_support_pixels.to_numpy(np.int64),old_parents=m.region_id.to_numpy(int));contacts=frame(Path(task['prepared_dir'])/'actual_patch_contacts.parquet')[['patch_a','patch_b']].to_numpy(int)
    geometry=RUN/'cache'/rec.patient_id/'patch_primitives.pkl.gz'
    if not geometry.exists() and (geometry.parent/'geometry_reuse.json').exists():geometry=Path(read(geometry.parent/'geometry_reuse.json')['source'])
    if not geometry.exists():
        geometry=Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333/cache')/rec.patient_id/'patch_primitives.pkl.gz'
    stats=None
    if geometry.exists():
        with gzip.open(track(geometry),'rb') as z:stats=FrozenUnpickler(z).load()[0]
    return f,source,contacts,stats

def independent_relation_features(ds,folder,rec,source,contacts,full_enum):
    feat=load(folder/'features.pkl.gz');z=np.load(folder/'full_inputs.npz');labels=z['patch_labels'];pp=z['patch_parent'];parents=frame(folder/'parents.parquet');states=dict(zip(parents.parent_id.astype(int),parents.state.astype(int)))
    assert np.array_equal(labels,source['labels']) and np.array_equal(pp,source['old_parents'])
    assert {tuple(map(int,x)) for x in parents.patch_indices}==components(labels,contacts)
    windows=frame(folder/'windows.parquet');wn=frame(folder/'window_nodes.parquet');nodes={int(w):d.sort_values('position').parent_id.to_numpy(int) for w,d in wn.groupby('window_ordinal')};pair=frame(folder/'all_pair_decisions.parquet');loci=frame(folder/'loci.parquet');coord={int(w.window_ordinal):(int(w.i),int(w.j)) for w in windows.itertuples()}
    enum=independent_locus_enumeration(loci,nodes,pair,windows,states) if full_enum else {}
    atoms=frame(Path(rec.graph_path).parent/'support/atoms.parquet');values={(int(r.region_id),int(r.cell_i),int(r.cell_j)):np.array([r.area_px,r.x_moment2,r.y_moment2],np.int64) for r in atoms.itertuples()}
    ar=np.zeros(ds.nf);den=np.zeros(ds.ng);types=Counter();unknown=Counter();local=[(defaultdict(lambda:[0,0.]),defaultdict(float)) for _ in [0,500]]
    for r in loci.itertuples():
        ns=[int(r.a),int(r.b)]+([int(r.c)] if r.c>=0 else []);cells={(coord[int(w)][0]+di,coord[int(w)][1]+dj) for w in r.windows for di,dj in [(0,0),(1,0),(0,1),(1,1)]};v=sum((values.get((p,i,j),np.zeros(3,np.int64)) for p in ns for i,j in cells),np.zeros(3,np.int64));assert tuple(v)==(r.area_px,r.x_moment2,r.y_moment2)
        types[int(r.type_numeric)]+=1;edges=[r.relation_code%3,r.relation_code//3%3,r.relation_code//9%3];count=sum(e>0 for e in edges)
        if len(ns)==2:block=int(r.view)*3;roots=[0,1]
        else:
            block=int(r.view)*3+(2 if count==3 else 1);deg=[int(edges[0]>0)+int(edges[1]>0),int(edges[0]>0)+int(edges[2]>0),int(edges[1]>0)+int(edges[2]>0)];roots=list(range(3)) if count==3 else [i for i,d in enumerate(deg) if d==2]
        area=r.area_px*.25;xy=(r.x_moment2/(4*r.area_px),r.y_moment2/(4*r.area_px))
        for j in roots:
            state=states[ns[j]];others=sorted(states[p] for k,p in enumerate(ns) if k!=j);g=ds.rootmap[(block,state)];f=ds.lut.get((block,state,*others));den[g]+=area
            if f is not None:ar[f]+=area
            else:unknown[(block,state,*others)]+=1
            for k,origin in enumerate([0,500]):
                bx,by=math.floor((xy[0]-origin)/1000),math.floor((xy[1]-origin)/1000);entry=local[k][0][(bx,by,g)];entry[0]+=1;entry[1]+=area
                if f is not None:local[k][1][(bx,by,f)]+=area
    assert np.array_equal(ar,feat['area']) and np.array_equal(den,feat['den']) and dict(types)==feat['type_counts'] and dict(unknown)==feat['unknown_coarse']
    outputs=[]
    for roots,families in local:
        valid_area=np.zeros(ds.ng);all_area=np.zeros(ds.ng);root_counts=np.zeros(ds.ng,int);covered=np.zeros(ds.nf);mass=np.zeros(ds.nf);second=np.zeros(ds.nf)
        for (bx,by,g),(n,a) in roots.items():
            all_area[g]+=a;root_counts[g]+=n
            if n>=5:valid_area[g]+=a
        for (bx,by,f),a in families.items():
            g=int(ds.cg[f]);n,d=roots[(bx,by,g)]
            if n>=5:covered[f]+=d;mass[f]+=a;second[f]+=a*a/d
        outputs.append((div(covered,valid_area[ds.cg]),div(second,mass),div(valid_area,all_area),(root_counts==0).astype(float)))
    for j,k in enumerate(['coverage','concentration','valid','empty']):assert np.allclose((outputs[0][j]+outputs[1][j])/2,feat[k],rtol=1e-12,atol=1e-10),(folder,k)
    aps=frame(folder/'ap_instances.parquet');counts=Counter(map(int,aps.canonical_key));assert dict(counts)==feat['AP_all_counts'];assert np.array_equal(np.array([counts[int(k)] for k in ds.keys16]),feat['AP_counts']);orders=aps.canonical_key.to_numpy(np.uint64)>>np.uint64(60);assert np.array_equal(np.array([(orders==k).sum() for k in [4,5,6]]),feat['opportunities'])
    sampled=0;bywindow={int(w):d for w,d in pair.groupby('window_ordinal')}
    for order in [4,5,6]:
        for r in aps[orders==order].head(3).itertuples():
            w=int(r.window_ordinal);ps=nodes[w];position={int(p):j for j,p in enumerate(ps)};matrix=np.zeros((len(ps),len(ps)),int)
            for edge in bywindow[w].itertuples():matrix[position[int(edge.a)],position[int(edge.b)]]=matrix[position[int(edge.b)],position[int(edge.a)]]=edge.relation_code
            chosen=[j for j in range(len(ps)) if int(r.node_mask)>>j&1];expected=canonical_AP([states[int(ps[j])] for j in chosen],matrix[np.ix_(chosen,chosen)]);assert expected==int(r.canonical_key);sampled+=1
    return dict(independent_complete_input_summary=True,independent_AP_canonical_keys=sampled,**enum)

def validate_patient(stage,patient):
    ds=Repository();rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());f,source,contacts,stats=source_assets(rec);root=RUN/'datasets'/stage/patient;rows=[];forward=[]
    type_map={'S02.S02.S19|'+k:v for k,v in dict(PCP=2323216,PCC=2323215,PPP=2323219,**{'0CP':2323198,'0CC':2323197,'0PP':2323201}).items()}
    for file in sorted(root.rglob('features.pkl.gz')):
        folder=file.parent;feat=load(file);z=np.load(folder/'full_inputs.npz')
        for k,v in feat.items():
            if isinstance(v,np.ndarray):assert np.array_equal(z[k],v),(folder,k,'saved full input')
        full_enum=(stage=='OPT4' and folder.name in ['00','11','restore']) or (stage in ['OPT3','OPT5','engineering'] and folder.name in ['edited','restore','old_mask','M_pack_v1']) or (stage=='OPT3' and folder.name=='baseline' and not np.array_equal(z['patch_labels'],source['labels']))
        if stage=='OPT4':qa=independent_relation_features(ds,folder,rec,source,contacts,full_enum)
        elif full_enum:
            assert stats is not None,(patient,'missing independent patch moments')
            qa=inspect_state(ds,folder,source,f,contacts,stats,type_map);qa={k:v for k,v in qa.items() if k not in ['features','labels','parents','factors']}
        else:qa=dict(saved_arrays_exact=True)
        for predpath in sorted(folder.glob('prediction_*.pkl')):
            name=predpath.stem.removeprefix('prediction_');bg,rep,_=name.split('_',2) if '_CLOSURE_' not in name else (name.split('_')[0],'CLOSURE_FULL111','slot25')
            if 'EXT16' in name:rep='EXT16';bg=name.split('_')[0]
            b=ds.bundles[(25,bg,rep)];p=load(predpath);q=independent_predict(ds,b,feat,int(rec.row_index));ee=abs(q['eta']-p['eta']);er=abs(q['risk730']-p['risk730']);assert ee<=1e-10 and er<=1e-10 and np.allclose(q['raw'],p['raw'],rtol=1e-12,atol=1e-10),(folder,name,ee,er)
            forward.append(dict(folder=str(folder),model_identity=bg+'/'+rep+'/slot25',eta_error=ee,risk_error=er,independent_forward=True))
        rows.append(dict(folder=str(folder),full_enumeration=full_enum,**qa));say('INDEPENDENT_STATE',stage=stage,patient=patient,folder=str(folder))
    out=RUN/'validation'/(stage+'_'+patient+'.json');js(out,dict(status='completed',patient_id=patient,stage=stage,saved_states=rows,forwards=forward,passed=True))

if __name__=='__main__':
    try:validate_patient(sys.argv[1],sys.argv[2])
    except Exception as e:
        js(RUN/'validation'/(sys.argv[1]+'_'+sys.argv[2]+'_FAILED.json'),dict(error=str(e),traceback=traceback.format_exc()));raise
