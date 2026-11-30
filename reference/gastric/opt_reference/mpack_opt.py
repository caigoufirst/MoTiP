"""OPT5: exactly the pre-triggered q=.005, seed=20261015 changed masks."""
from execute_support import *
from metadata_opt import OLD,stable,lock
from fractions import Fraction

def prepare():
    gate=read(OUT/'OPT2a_COMPLETE.json');assert gate['OPT5_gate_passed'];assert read(OUT/'OPT1_COMPLETE.json')['feature_to_risk_verified']
    cases=frame(OUT/'actual_cases.tsv').set_index('patient_id');settings=read(RUN/'locks/OPT2a_SELECTIONS_LOCK.json')['settings'];rows=[]
    for r in settings:
        if r['seed']!=20261015 or Fraction(r['q'])!=Fraction('0.005') or not r['physical_selection_changed']:continue
        patient=r['patient_id'];wsi=cases.loc[patient,'wsi_id'];r['sort_key']=stable('OPT5_Mpack',patient,wsi,'|'.join(map(str,json.loads(r['new_patch_indices']))));r['wsi_id']=wsi
        with np.load(track(OLD/'cache'/patient/'source_array_identity.npz')) as z:labels=z['labels'].copy()
        labels[json.loads(r['new_patch_indices'])]=19;matches=[]
        for m in read(OLD/'datasets/design'/(patient+'.json'))['masks']:
            folder=OLD/'datasets/states'/m['mask_id']
            if m['kind']!='tissue' or not (folder/'features.pkl.gz').exists():continue
            with np.load(track(m['labels_path'])) as z:
                if np.array_equal(z['edited'],labels):matches.append(m['mask_id'])
        r['existing_exact_label_matches']=matches
        r['existing_reference']=str(OLD/'datasets/states'/min(matches)) if matches else None
        if matches:r['reference_hashes']={n:sha(Path(r['existing_reference'])/n) for n in ['features.pkl.gz','full_inputs.npz','identity.json']}
        rows.append(r)
    rows=sorted(rows,key=lambda r:r['sort_key'])[:10]
    lock('OPT5_LOCK.json',dict(cases=rows,gate_sha256=sha(OUT/'OPT2a_COMPLETE.json'),q='.005',seed=20261015,models_sha256=sha(RUN/'protocol/MODELS.tsv'),code_hashes={p.name:sha(p) for p in (RUN/'code').glob('*.py')},no_five_dose_B_reanalysis=True,old_masks_replayed_in_new_directory=True))

def run_one(patient):
    case=next(r for r in read(RUN/'locks/OPT5_LOCK.json')['cases'] if r['patient_id']==patient);ds=Repository();ff=fast_forward_install(FrozenForward(ds));ranges=load(RUN/'inputs/frozen_input_ranges.pkl');rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());src=Source(ds,rec);ensure_primitives(src);root=RUN/'datasets/OPT5'/patient;root.mkdir(parents=True,exist_ok=True)
    try:
        zero=build('OPT5','original',src,src.states.copy(),'baseline');validate_original(src,zero);p0=predict('OPT5','original',patient,'baseline',ds,ff,zero,['CLOSURE_FULL111']);persist(zero,root/'baseline',p0);graphs={};preds={};rows=[]
        for arm,field,category in [('old_M','old_patch_indices','old_M_replay'),('M_pack_v1','new_patch_indices','scientific')]:
            ix=json.loads(case[field]);labels=src.states.copy();labels[ix]=19;assert int(src.pixels[ix].sum())==case['old_pixels' if arm=='old_M' else 'new_pixels']
            assert Fraction(int(src.pixels[ix].sum()),int(src.pixels[src.states==2].sum()))<=Fraction('0.005')
            if not ix:
                gg=zero;pp=p0;event('OPT5',patient,'state_reference',category=category,state_id=arm,reference='baseline',reason='exact no-action original mask')
            elif arm=='M_pack_v1' and case.get('existing_reference'):
                oldfolder=Path(case['existing_reference'])
                for n,h in case['reference_hashes'].items():assert sha(oldfolder/n)==h
                gg=load_existing(src,oldfolder);assert np.array_equal(gg.labels,labels);pp={}
                for key,b in ds.bundles.items():
                    if key[2]!='CLOSURE_FULL111':continue
                    identity=model_id(key);pp[identity]=load(oldfolder/('prediction_'+key[1]+'_CLOSURE_FULL111.pkl'));event('OPT5',patient,'model_reference',category='readonly_existing_state',state_id=arm,model_identity=identity,reference=str(oldfolder),model_sha256=sha(next(r.path for r in frame(RUN/'protocol/MODELS.tsv').itertuples() if r.model_identity==identity)))
                event('OPT5',patient,'state_reference',category='readonly_existing_state',state_id=arm,reference=str(oldfolder),graph_hash=gg.graph_hash,input_hash=gg.input_hash,reason='exact original labels/dictionary/geometry/measurement/model identity; no repeated new forward')
            else:
                gg=build('OPT5',category,src,labels,arm);pp=predict('OPT5',category,patient,arm,ds,ff,gg,['CLOSURE_FULL111'])
            graphs[arm]=gg;preds[arm]=pp;persist(gg,root/arm,pp);blocks,rs=diff_artifacts('OPT5',patient,arm,ds,zero,gg,p0,pp,root/arm,'M19',ranges)
            for identity in pp:rows.append(dict(patient_id=patient,source_id=rec.source_id,arm=arm,model_identity=identity,edited_pixels=int(src.pixels[ix].sum()),original_S02_pixels=case['total_S02_pixels'],actual_q=float(src.pixels[ix].sum()/case['total_S02_pixels']),budget_utilization=case['old_utilization' if arm=='old_M' else 'new_utilization'],baseline_eta=p0[identity]['eta'],edited_eta=pp[identity]['eta'],delta_eta=pp[identity]['eta']-p0[identity]['eta'],delta_risk730_pp=100*(pp[identity]['risk730']-p0[identity]['risk730']),status='completed' if ix else 'no_action_original_control'))
        restored,pr=restore_labels('OPT5',src,graphs['M_pack_v1'],'restore',zero,ff,['CLOSURE_FULL111']);persist(restored,root/'restore',pr)
        for identity in pr:assert abs(pr[identity]['eta']-p0[identity]['eta'])<=1e-10
        pd.DataFrame(rows).to_csv(root/'RESPONSES.tsv',sep='\t',index=False);js(root/'COMPLETE.json',dict(status='completed',q='.005',seed=20261015,paired_same_patient=True,independent_restore=True,area_differs=case['old_pixels']!=case['new_pixels']));say('OPT5_PATIENT_COMPLETE',patient=patient)
    except Exception as e:event('OPT5',patient,'technical_failure',error=str(e),traceback=traceback.format_exc());js(root/'FAILED.json',dict(error=str(e),traceback=traceback.format_exc()));raise

def load_existing(src,folder):
    """Rehydrate a fully saved immutable physical state, without remeasuring or forwarding."""
    g=RebuiltGraph.__new__(RebuiltGraph);g.src=src;g.ds=src.ds;g.patient=src.patient;g.pi=src.pi;g.tag='readonly_existing_Mpack'
    with np.load(track(folder/'full_inputs.npz')) as z:g.labels=z['patch_labels'].copy();g.patch_parent=z['patch_parent'].copy();g.states=z['parent_states'].copy()
    parents=frame(folder/'parents.parquet').sort_values('parent_id');g.np=len(parents);g.parent_members=[tuple(map(int,r.patch_indices)) for r in parents.itertuples()];g.parent_identity=parents.support_identity.tolist();g.parent_area=parents.support_pixels.to_numpy(np.int64)*.25
    g.windows=src.windows;g.nw=len(g.windows);g.coarse_nw=src.coarse_nw;g.ap_window_set=src.ap_window_set;g.nodes={w:np.unique(g.patch_parent[ps]) for w,ps in src.window_patches.items()};pos={w:{int(p):j for j,p in enumerate(ps)} for w,ps in g.nodes.items()}
    g.geometry_rows=list(frame(folder/'all_pair_decisions.parquet').itertuples(index=False,name=None));g.matrices={w:np.zeros((len(ps),len(ps)),np.uint8) for w,ps in g.nodes.items()}
    for w,a,b,code,length,dist in g.geometry_rows:g.matrices[w][pos[w][a],pos[w][b]]=g.matrices[w][pos[w][b],pos[w][a]]=code
    atoms=defaultdict(lambda:np.zeros(3,np.int64))
    for i,(r,c) in enumerate(src.xy):atoms[(int(g.patch_parent[i]),int((c+1)//2),int((r+1)//2))]+=src.stats[i]
    g.atom_lookup={k:i for i,k in enumerate(sorted(atoms))};g.atom_vals=np.array([atoms[k] for k in sorted(atoms)]);g.atom_patch_members=defaultdict(list)
    for i,(r,c) in enumerate(src.xy):g.atom_patch_members[g.atom_lookup[(int(g.patch_parent[i]),int((c+1)//2),int((r+1)//2))]].append(i)
    g.base_loci=[(r.a,r.b,r.c,r.view,r.relation_code,r.type_numeric,tuple(map(int,r.windows)),r.area_px,r.x_moment2,r.y_moment2,tuple(map(int,r.atoms))) for r in frame(folder/'loci.parquet').sort_values('locus_id').itertuples()]
    ap=frame(folder/'ap_instances.parquet');g.base_ap={w:(np.empty(0,np.uint64),np.empty(0,np.uint64)) for w in range(g.nw)}
    for w,d in ap.groupby('window_ordinal'):g.base_ap[int(w)]=(d.canonical_key.to_numpy(np.uint64),d.node_mask.to_numpy(np.uint64))
    g.base_features=load(folder/'features.pkl.gz');g.graph_hash=RebuiltGraph.canonical_graph_hash(g);g.input_hash=feature_hash(g.base_features);identity=read(folder/'identity.json');assert g.graph_hash==identity['graph_hash'] and g.input_hash==identity['input_hash'];return g

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:
        taskroot=RUN/'cache/tasklocks';taskroot.mkdir(exist_ok=True)
        with (taskroot/('OPT5_'+sys.argv[1]+'.lock')).open('a') as tasklock:
            fcntl.flock(tasklock,fcntl.LOCK_EX)
            if (RUN/'datasets/OPT5'/sys.argv[1]/'COMPLETE.json').exists():say('ALREADY_COMPLETE_NO_CALLS',stage='OPT5',patient=sys.argv[1])
            else:
                archive_previous_failure('OPT5',sys.argv[1]);run_one(sys.argv[1])
