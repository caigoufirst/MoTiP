"""Freeze immutable algorithm, model dependency and interpretation definitions.

This is a prospective specification, NOT an X1 analysis/query lock: task pools
and original candidates cannot be frozen until raw-chain admission succeeds.
"""
from runlib import *
import pickle, gzip, shutil

class FrozenObject: pass
class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('methods','stable_baseline','peak_experiment','area_experiment','__main__') or module.startswith(('contextmotifsurv','tissue_stage','tissue_area','sksurv.')):return FrozenObject
        return super().find_class(module,name)
def load(p):
    with (gzip.open(p,'rb') if str(p).endswith('.gz') else Path(p).open('rb')) as f:return Reader(f).load()

def main():
    source=[];dependencies={};missing=[];queue=[]
    for r in rows(EXT2/'FROZEN_MODEL_REFERENCES.tsv'):
        assert sha(r['path'])==r['sha256'];queue.append(Path(r['path']))
    while queue:
        p=queue.pop();key=str(p)
        if key in dependencies:continue
        if not p.is_file():missing.append(key);continue
        dependencies[key]=dict(path=key,bytes=p.stat().st_size,sha256=sha(p))
        value=load(p)
        if isinstance(value,dict):
            for name in ['bone_path','full_model_path']:
                if value.get(name):queue.append(Path(value[name]))
            if value.get('context'):
                context=Path(value['context']);features=value.get('features',{})
                for bank in features.get('banks',[]):queue.append(context/'transforms'/(bank+'.pkl'))
                for generator in features.get('generators',[]):queue.append(context/'generators'/(generator+'.pkl'))
                if features.get('generators'):queue.append(context/'clinical.pkl')
    for directory in [OPT/'code',OPT/'protocol',BASE/'motif_structure_mechanism_SM1_run_20261023_133532/code']:
        for p in sorted(directory.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ['.py','.so','.json','.tsv','.cpp','.h']:
                source.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
    for rel in ['src/contextmotifsurv_v16/v16_1_single_patch/engineering.py','src/contextmotifsurv_v16/v16_2/pipeline.py','src/contextmotifsurv_v16/v16_3g/assignment.py','scripts/run_python_v16_3p.sh']:
        p=ROUTE/rel;source.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
    conf=read(OPT/'protocol/CHANNEL_SOURCE_CONFIG.json')
    for name,relative in conf['sources']['frozen_assets_relative_to_route'].items():
        p=ROUTE/relative;assert sha(p)==conf['sources']['frozen_assets_sha256'][name]
        dependencies[str(p)]=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
    tsv(RUN/'results/FROZEN_DEPENDENCIES.tsv',list(dependencies.values()))
    tsv(RUN/'results/ALGORITHM_SOURCE_HASHES.tsv',source)
    # Package small frozen prediction and projection assets; original absolute locations remain documented.
    migration=RUN/'portable_assets';migration.mkdir(exist_ok=True);manifest=[]
    for r in dependencies.values():
        p=Path(r['path']);target=migration/(r['sha256'][:16]+'_'+p.name)
        if not target.exists():shutil.copy2(p,target)
        assert sha(target)==r['sha256'];manifest.append(dict(original_path=str(p),portable_path=str(target.relative_to(RUN)),sha256=r['sha256'],bytes=r['bytes']))
    tsv(RUN/'results/PORTABLE_ASSET_MAP.tsv',manifest)
    sm=BASE/'motif_structure_mechanism_SM1_run_20261023_133532/code'
    specification=dict(at=now(),status='prospective_only_pending_X0_and_X1',analysis_lock_complete=False,query_lock_complete=False,first_external_nonzero_allowed=False,selected_manifest_sha256=read(PLAN/'COHORT_SELECTION_LOCK.json')['manifest_sha256'],frozen_config=read(PLAN/'CONFIG.json'),models_sha256=sha(EXT2/'FROZEN_MODEL_REFERENCES.tsv'),dependency_manifest_sha256=sha(RUN/'results/FROZEN_DEPENDENCIES.tsv'),algorithm_manifest_sha256=sha(RUN/'results/ALGORITHM_SOURCE_HASHES.tsv'),M1=dict(source_hashes={name:sha(sm/name) for name in ['sm1.py','trace_local.py','trace_members.py']},readout_only=True,new_edit_states=0,target='same original instance and reference graph; counts, support denominators, local/global normalization, frozen contribution trace'),M2=dict(source_sha256=sha(sm/'sm2.py'),formula='K=(sum(abs(c))-abs(sum(c)))/sum(abs(c))',denominator_valid='sum(abs(c)) > 1e-12',roundoff='assert C_abs >= -1e-12; negative roundoff C_abs set 0',direction_near_zero_band=.001,blocks=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags'],triangle_target='all frozen S02_S02_S19_* registered coordinates; not PCC alone',C02_target_coordinates=['C02_A','C02_P_num','EDGE_08_A','EDGE_08_P_num'],aggregation='calculate per seed, then within-patient mean; keep valid seed denominator',risk_probability_blocks_additive=False,new_edit_states=0),statistics=dict(co_primary=['D_A','D_B'],bootstrap_n=10000,seed=2026102202,primary_two_sided_CI=.975,secondary_descriptive_CI=.95,minimum_complete_patients=20,A_structure_false_positive_difference_upper=.05,unknown_or_technical_failure_not_zero=True),pending_pool_fields=['N_AB','N_four','N_shared','N_C02_graph','N_C02_pair','original candidates and five-query identities','actual graph/forward caps from original applicable pools','full original input range'],graph_conservative_upper=17400,nonzero_risk_forward_conservative_upper=18000,clinical_delegation='Maintain frozen TCGA mappings; source semantics pending, not inferred from observed responses',global_new_fits=0,optional_EXT6=False,IS_content_used=False)
    js(RUN/'protocol/PRE_RESPONSE_SPECIFICATION.json',specification)
    js(RUN/'results/DEPENDENCY_AUDIT.json',dict(at=now(),passed=not missing,model_and_projection_files=len(dependencies),source_files=len(source),missing=missing,portable_asset_bytes=sum(r['bytes'] for r in manifest),analysis_query_lock_still_pending=True))
    log('DEPENDENCY_AUDIT_COMPLETE',files=len(dependencies),missing=missing)
if __name__=='__main__':main()
