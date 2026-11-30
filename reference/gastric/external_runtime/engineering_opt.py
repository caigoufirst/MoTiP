"""OPT1 six-anchor explicit-ID replay, real old masks and independent recovery."""
import portable
from execute_support import *
from metadata_opt import OLD,stable,lock
import platform,subprocess,gc

def prepare():
    ds=Repository();cases=ds.cases;anchors=read(RUN/'protocol/ANCHOR_CHANNEL_LOCK.json')['tau_patient_medians'];rows=[];covered=set()
    for patient in sorted(anchors,key=lambda p:stable('OPT1_anchor',p,cases.set_index('patient_id').loc[p,'wsi_id'],'')):
        rec=next(cases[cases.patient_id.eq(patient)].itertuples());src=Source(ds,rec);ensure_primitives(src)
        primitive=src.cache/'patch_primitives.pkl.gz'
        if not primitive.exists():primitive=Path(read(src.cache/'geometry_reuse.json')['source'])
        clinical=ds.co.iloc[src.pi][['age','male','stage']].to_dict()
        manifest=dict(patient_id=patient,wsi_id=rec.wsi_id,feature_path=src.task['feature_path'],assignment_path=rec.assignment_path,support_path=str(Path(src.task['prepared_dir'])/'valid_patch_support.parquet'),contacts_path=str(Path(src.task['prepared_dir'])/'actual_patch_contacts.parquet'),geometry_path=str(primitive),geometry_sha256=sha(primitive),clinical=clinical,MPP=.5,windows=[{k:int(w[k]) for k in ['i','j','x0','y0','x1','y1']} for w in src.windows],coarse_nw=src.coarse_nw,ap_window_ordinals=sorted(src.ap_window_set),physical_support=dict(support_pixels=int(src.pixels.sum()),n_patches=len(src.ids),acquisition_dir=src.task['acquisition_dir'],origin_x_um=0.,origin_y_um=0.),asset_version='frozen_G20_seed011_and_original_UNI2h_pipeline',historical_trace=dict(patient_id=patient,row_index=src.pi),historical_lookup_fallback=False)
        folder=RUN/'datasets/explicit_inputs'/patient;folder.mkdir(parents=True,exist_ok=True);js(folder/'manifest.json',manifest)
        plan=read(OLD/'datasets/design'/(patient+'.json'));options=[]
        for m in plan['masks']:
            if m['kind']!='tissue' or not m['changed_pixels']:continue
            oldfolder=OLD/'datasets/states'/m['mask_id']
            if not (oldfolder/'features.pkl.gz').exists():continue
            t=frame(oldfolder/'parent_transitions.parquet',columns=['transition']);categories=set()
            if t.transition.str.contains('split').any():categories.add('split')
            if t.transition.str.contains('merge').any():categories.add('merge')
            with np.load(track(m['labels_path'])) as z:changed=np.flatnonzero(z['edited']!=z['original'])
            ws={w for w,ps in src.window_patches.items() if len(np.intersect1d(ps,changed))};
            if len(ws)>1:categories.add('cross_window')
            options.append((len(categories-covered),stable('OPT1_oldmask',patient,rec.wsi_id,m['labels_sha256']),m,categories,oldfolder))
        best=min(options,key=lambda r:(-r[0],r[1]));covered|=best[3]
        row=dict(patient_id=patient,wsi_id=rec.wsi_id,manifest=str(folder/'manifest.json'),manifest_sha256=sha(folder/'manifest.json'),mask=best[2],historical_state=str(best[4]),coverage=sorted(best[3]),assignment_sha256=rec.assignment_sha256,clinical=clinical)
        rows.append(row);say('ENGINEERING_LOCK_PREPARED',patient=patient,mask=best[2]['mask_id'],coverage=sorted(best[3]))
    lock('OPT1_ENGINEERING_LOCK.json',dict(cases=rows,coverage=sorted(covered),coverage_gaps=sorted({'split','merge','cross_window'}-covered),models_sha256=sha(RUN/'protocol/MODELS.tsv'),code_hashes={p.name:sha(p) for p in (RUN/'code').glob('*.py')},raw_patch_cap=32,restore_cap=6,replay_mask_cap=6))
    # Raw-image branch: original protocol requires registered CUDA execution.
    checkpoint=Path('/data/yixuandai/project/datasets/contextmotifsurv_v1_3/models/uni2_h/pytorch_model.bin')
    probe=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
    first=rows[0];manifest=read(first['manifest']);support=frame(manifest['support_path']);chosen=sorted(support.patch_id.astype(str),key=lambda p:stable('OPT1_rawpatch',first['patient_id'],first['wsi_id'],p))[:32]
    rawplan=dict(at=now(),patient_id=first['patient_id'],wsi_id=first['wsi_id'],patch_ids=chosen,checkpoint=str(checkpoint),checkpoint_exists=checkpoint.exists(),checkpoint_sha256=sha(checkpoint) if checkpoint.exists() else None,expected_checkpoint_sha256='6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e',cuda_probe_exit=probe.returncode,cuda_probe_stdout=probe.stdout,cuda_probe_stderr=probe.stderr,actual_raw_patches_encoded=0,raw_image_to_feature_verified=False,status='blocked_asset' if probe.returncode else 'ready',reason='Original registered deterministic CUDA encoder conditions unavailable; no CPU substitute and no embedding replay presented as raw encoding' if probe.returncode else None)
    js(OUT/'RAW_IMAGE_CHAIN.json',rawplan)

def run_one(patient):
    case=next(c for c in read(RUN/'locks/OPT1_ENGINEERING_LOCK.json')['cases'] if c['patient_id']==patient);ds=Repository();rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());ff=fast_forward_install(FrozenForward(ds));src=Source(ds,rec);ensure_primitives(src);folder=RUN/'datasets/engineering'/patient;folder.mkdir(parents=True,exist_ok=True);timings=[]
    try:
        t=time.monotonic();legacy=build('OPT1','original_legacy',src,src.states.copy(),'legacy_original');validation=validate_original(src,legacy);pl=predict('OPT1','original_legacy',patient,'legacy_original',ds,ff,legacy,['EXT16','CLOSURE_FULL111']);timings.append(dict(path='legacy_full',seconds=time.monotonic()-t,**getattr(legacy,'performance',{})));persist(legacy,folder/'legacy_original',pl)
        predictions=[];graphs=[]
        for alias in [False,True]:
            manifest=read(case['manifest']);manifest['patient_id']=('OPT1_ALIAS_'+stable('alias',patient)[:12]) if alias else patient;manifest['wsi_id']=('OPT1_ALIAS_WSI_'+stable('wsi_alias',patient)[:12]) if alias else rec.wsi_id
            tag='alias' if alias else 'explicit_original';portable.ACTIVE_INPUT_GUARD=manifest;t=time.monotonic()
            try:
                newsrc=source_from_manifest(manifest,True);g=build('OPT1','original_alias' if alias else 'original_explicit',newsrc,newsrc.states.copy(),tag);newff=fast_forward_install(FrozenForward(newsrc.ds));p=predict('OPT1','original_alias' if alias else 'original_explicit',patient,tag,newsrc.ds,newff,g,['EXT16','CLOSURE_FULL111'])
            finally:portable.ACTIVE_INPUT_GUARD=None
            assert np.array_equal(src.states,newsrc.states);compare_features(legacy.base_features,g.base_features);assert legacy.graph_hash==g.graph_hash and legacy.canonical_loci()==g.canonical_loci()
            for identity in p:assert abs(p[identity]['eta']-pl[identity]['eta'])<=1e-10 and abs(p[identity]['risk730']-pl[identity]['risk730'])<=1e-10
            timings.append(dict(path=tag,seconds=time.monotonic()-t,loading_and_assignment_seconds=newsrc.portable_load_seconds,**getattr(g,'performance',{})));persist(g,folder/tag,p);predictions.append(p);graphs.append(g)
        pd.DataFrame(portable.ACCESS_LOG).to_csv(folder/'PORTABLE_READ_LOG.tsv',sep='\t',index=False)
        m=case['mask'];assert sha(m['labels_path'])==m['labels_sha256']
        with np.load(track(m['labels_path'])) as z:labels=z['edited'].copy();assert np.array_equal(z['original'],src.states)
        edited=build('OPT1','historical_mask_replay',src,labels,m['mask_id']);reference=load(Path(case['historical_state'])/'features.pkl.gz');compare_features(reference,edited.base_features)
        pe=predict('OPT1','historical_mask_replay',patient,m['mask_id'],ds,ff,edited,['EXT16','CLOSURE_FULL111']);persist(edited,folder/'old_mask',pe)
        for bg in ['CT','T']:
            identity=bg+'/CLOSURE_FULL111/slot25';oldpred=load(Path(case['historical_state'])/('prediction_'+bg+'_CLOSURE_FULL111.pkl'));assert abs(oldpred['eta']-pe[identity]['eta'])<=1e-10 and abs(oldpred['risk730']-pe[identity]['risk730'])<=1e-10
        restored,pr=restore_labels('OPT1',src,edited,'independent_restore',legacy,ff,['EXT16','CLOSURE_FULL111']);persist(restored,folder/'restore',pr)
        for identity in pl:assert abs(pl[identity]['eta']-pr[identity]['eta'])<=1e-10 and abs(pl[identity]['risk730']-pr[identity]['risk730'])<=1e-10
        js(folder/'COMPLETE.json',dict(status='completed',feature_to_risk_verified=True,alias_exact=True,raw_image_to_feature_verified=False,historical_mask_replay=True,independent_real_restore=True,validation=validation,coverage=case['coverage'],timings=timings,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        say('OPT1_CASE_COMPLETE',patient=patient,timings=timings)
    except Exception as e:
        event('OPT1',patient,'technical_failure',error=str(e),traceback=traceback.format_exc());js(folder/'FAILED.json',dict(status='blocked_asset' if isinstance(e,FileNotFoundError) else 'technical_failure',error=str(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run_one(sys.argv[1])
