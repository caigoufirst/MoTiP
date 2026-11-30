from common import *
import shutil,platform
def main():
    bindings=frame(RUN/'protocol/SOURCE_BINDINGS.tsv').fillna('');rows=[]
    for r in bindings.itertuples():
        p=track(r.path);h=sha(p);ok=not r.sha256 or h==r.sha256
        rows.append(dict(path=str(p),expected=r.sha256,sha256=h,bytes=p.stat().st_size,passed=ok,role=r.group));assert ok,str(p)
    patients=frame(RUN/'protocol/PATIENTS_OPT4.tsv');assert len(patients)==patients.patient_id.nunique()==20
    for r in patients.itertuples():
        for p in Path(r.saved_state_root).rglob('*'):
            if p.is_file():track(p)
    for name in ['original_numeric.py','independent_measure.py','frozen_forward.py','measurement.py','repository.py','science_opt.py','input_support.py']:
        p=OPT/'code'/name;track(p)
        dest=RUN/'code'/('original_numeric.py' if name=='original_numeric.py' else 'source_'+name)
        shutil.copyfile(p,dest)
    conf=read(OPT/'protocol/GRAPH_VALIDATION_CONFIG.json');js(RUN/'protocol/UPSTREAM_GRAPH_CONFIG.json',conf)
    shutil.copyfile(track(conf['sources']['family_dictionary']),RUN/'protocol/FAMILY_DICTIONARY.tsv')
    asset=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923/inputs/asset_manifest.json')
    roots=read(asset)['root_groups'];js(RUN/'protocol/ROOT_GROUPS.json',roots)
    models=frame(RUN/'protocol/MODEL_REFERENCES.tsv');deps=[]
    visited=set()
    def walk(path):
        if str(path) in visited:return
        visited.add(str(path));b=load(path);deps.append(dict(path=str(path),sha256=sha(path)))
        if 'bone_path' in b:walk(b['bone_path'])
        if 'features' in b:
            f=b['features'];context=Path(b['context'])
            for bank in f.get('banks',[]):
                p=context/'transforms'/(bank+'.pkl');load(p);deps.append(dict(path=str(p),sha256=sha(p)))
            for gen in f.get('generators',[]):
                p=context/'generators'/(gen+'.pkl');g=load(p);deps.append(dict(path=str(p),sha256=sha(p)));walk(g['full_model_path'])
            if f.get('generators'):
                p=context/'clinical.pkl';load(p);deps.append(dict(path=str(p),sha256=sha(p)))
    for r in models.itertuples():assert sha(r.path)==r.verified_sha256;walk(r.path)
    save(RUN/'audit/BOUND_ASSET_HASHES.tsv',rows);save(RUN/'locks/MODEL_LOCK.tsv',deps)
    js(RUN/'locks/ANALYSIS_LOCK.json',dict(at=now(),config_sha256=sha(RUN/'CONFIG.json'),patient_ids=patients.patient_id.tolist(),states={'00':'PCC','10':'0CC','01':'PCP','11':'0CP'},M1='stored inputs and algebra only; classes are descriptive, not causal shares',M2=dict(experiment='T',tier='all_target',arm='T',k=1,seeds=CFG['M2']['seeds'],near_zero=.001,K_denominator_NA=1e-12,aggregation='seed metrics then patient means then equal patient means; separate models'),M3=dict(selection_namespace='SM1_rewire_v1',group_order='SHA256(namespace|patient|sorted window ordinal list)',edge_order='SHA256(namespace|patient|sorted endpoint support identities)',node_orientation='SHA256(namespace|patient|support identity)',crossing_order='lexicographic canonical receiver support identities',max_per_patient=500,first_discrete_target_changing=2,cpu_seconds=120,selection_reads='only 00 parents/windows/window_nodes/all_pair_decisions/loci; no prediction, features, coefficients or outcomes',target_count='unique spatial loci across every coarse window, union view; six fixed types',no_replacements=True)))
    js(RUN/'audit/EXPOSURE_AUDIT.json',dict(historical_development_exploration=True,developer_blinding=False,known_inspiration='plan and existing development assets',M3_interface_blinding='separate selector with graph-only data inputs',external_access=0,new_patients=0))
    js(RUN/'BUDGET_LEDGER.json',dict(limits=CFG['budget'],actual={k:0 for k in CFG['budget']},initial_workers=2,numeric_threads=1))
    free=shutil.disk_usage(RUN).free;assert free>20*10**9
    js(RUN/'audit/RESOURCE_AUDIT.json',dict(free_bytes=free,estimated_new_bytes=15*10**9,storage_margin_pass=free>=18*10**9,workers=2,numeric_threads=1,python=sys.executable,python_version=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,pyarrow=pa.__version__))
    save(RUN/'audit/INPUT_HASHES_INITIAL.tsv',[dict(path=k,**v) for k,v in INPUTS.items()])
    js(OUT/'SM0_COMPLETE.json',dict(status='completed',at=now(),bound_assets=len(rows),patients=20,model_dependencies=len(deps),historical_writes=0))
    say('SM0_COMPLETE',bound_assets=len(rows),inputs=len(INPUTS))
if __name__=='__main__':main()
