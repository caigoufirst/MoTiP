"""Read-only source, identifier and engineering sample audit; no response access."""
from runlib import *
import collections, math, shutil, platform, subprocess

def norm(v):
    if v is None:return ''
    if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and float(v).is_integer():return str(int(v))
    return str(v).strip().upper()

def main():
    import openpyxl, openslide, pandas as pd
    cfg=read(PLAN/'CONFIG.json');cohort=rows(cfg['selection_manifest']);lock=read(PLAN/'COHORT_SELECTION_LOCK.json')
    assert len(cohort)==300 and len({r['patient_id'] for r in cohort})==300 and len({r['wsi_path'] for r in cohort})==300
    assert sha(cfg['selection_manifest'])==lock['manifest_sha256']==cfg['selection_manifest_sha256']
    protected=[]
    for root in [PLAN,EXT2]:
        for p in sorted(root.rglob('*')):
            if p.is_file():protected.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
    for p in [Path('/data/yixuandai/dyx/.paper_work/code/manuscript_content.py')]:
        if p.is_file():protected.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
    for p in sorted(Path('/data/yixuandai/dyx/paper_latest').rglob('*')):
        if p.is_file():protected.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
    js(RUN/'locks/PROTECTED_FILES_BEFORE.json',dict(at=now(),files=protected))
    refs=[]
    for name,reference in [(PLAN/'SOURCE_REFERENCES.tsv','role'),(EXT2/'SOURCE_BINDINGS.tsv','id'),(EXT2/'FROZEN_MODEL_REFERENCES.tsv','background')]:
        for r in rows(name):
            p=Path(r['path']);actual=sha(p) if p.is_file() else None
            refs.append(dict(role=r.get(reference),path=str(p),expected_sha256=r['sha256'],actual_sha256=actual,matches=actual==r['sha256']))
    js(RUN/'results/BOUND_SOURCE_AUDIT.json',dict(at=now(),files=refs,all_match=all(r['matches'] for r in refs)))
    book=Path(cfg['clinical_workbook']);expected=next(r['sha256'] for r in rows(PLAN/'SOURCE_REFERENCES.tsv') if r['role']=='clinical_source');assert sha(book)==expected
    wb=openpyxl.load_workbook(book,read_only=True,data_only=True);sheet=wb['Sheet1'];it=sheet.iter_rows(values_only=True);headers=list(next(it));raw={};pat=collections.defaultdict(list)
    for n,r in enumerate(it,2):raw[n]=r;pat[norm(r[1])].append((norm(r[0]),n))
    checks=[]
    for r in cohort:
        rn=int(r['clinical_rows']);v=raw[rn];pid=norm(v[0]);sp=norm(v[1]);p=Path(r['wsi_path']);s=p.stat()
        assert pid==r['patient_id'] and sp==r['specimen_id']==norm(p.name.split('-')[0])
        assert pat[sp]==[(pid,rn)]
        assert hashlib.sha256(('EXT300_20261026|'+pid).encode()).hexdigest()==r['patient_rank_sha256']
        assert hashlib.sha256(('EXT300_SLIDE_20261026|'+pid+'|'+r['relative_path']).encode()).hexdigest()==r['slide_rank_sha256']
        assert s.st_size==int(r['size_bytes']) and s.st_mtime_ns==int(r['mtime_ns'])
        with openslide.OpenSlide(str(p)) as slide:
            assert list(slide.dimensions)==[int(r['width']),int(r['height'])] and slide.level_count==int(r['level_count'])
            assert all(abs(float(slide.properties['openslide.mpp-'+axis])-float(r['mpp_'+axis]))<=1e-12 for axis in ['x','y'])
            im=slide.read_region((int(r['width'])//2,int(r['height'])//2),slide.level_count-1,(32,32));im.load();im.close()
        checks.append(dict(patient_id=pid,wsi_path=str(p),clinical_row=rn,exact_mapping=True,size_mtime_unchanged=True,metadata_unchanged=True,read_sample_pass=True,mpp_x=r['mpp_x'],mpp_y=r['mpp_y'],status='identity_metadata_pass_not_full_pathology_QC'))
    tsv(RUN/'results/INTAKE_PATIENT_CHECKS.tsv',checks)
    reps=rows(PLAN/'ALL_PATIENT_REPRESENTATIVES.tsv');selected=sorted(reps,key=lambda r:(r['patient_rank_sha256'],r['patient_id']))[:300]
    assert [r['patient_id'] for r in selected]==[r['patient_id'] for r in cohort]
    hist=rows(BASE/'inputs/cohort.tsv');historical_ids={r['patient_id'] for r in hist};wsi_tokens=set()
    for r in hist:
        for k,v in r.items():
            if 'wsi' in k.lower():wsi_tokens.add(v)
    js(RUN/'results/IDENTITY_AND_NONOVERLAP.json',dict(at=now(),selected=300,clinical_book_sha256=sha(book),manifest_sha256=sha(cfg['selection_manifest']),deterministic_rank_verified=True,exact_join_verified=300,historical_patient_count=len(historical_ids),exact_ID_overlap=sorted(historical_ids&{r['patient_id'] for r in cohort}),exact_WSI_token_overlap=sorted(wsi_tokens&{Path(r['wsi_path']).stem for r in cohort}),provider_nonoverlap_declaration='user supplied nonoverlapping cohort; not independently linked across identifiers',patient_ID_semantics='operational patient key; provider confirmation pending',cross_identifier_nonoverlap_proven=False))
    # One hash-first case in each observed MPP/vendor stratum; fill to ten by same locked cohort rank.
    groups=collections.defaultdict(list)
    for r in cohort:groups[(r['mpp_x'],r['mpp_y'],r['vendor'])].append(r)
    chosen={min(v,key=lambda r:r['patient_rank_sha256'])['patient_id'] for v in groups.values()}
    for r in cohort:
        if len(chosen)>=10:break
        chosen.add(r['patient_id'])
    eng=[r for r in cohort if r['patient_id'] in chosen];tsv(RUN/'locks/ENGINEERING_10.tsv',eng)
    js(RUN/'locks/ENGINEERING_SELECTION_LOCK.json',dict(at=now(),n=10,manifest_sha256=sha(RUN/'locks/ENGINEERING_10.tsv'),rule='hash-first one per observed MPP_x/MPP_y/vendor, then global patient hash fill',strata=len(groups),hospital_scanner_identity='not available; vendor is not a hospital',response_access=False,nonzero_external_edits=0))
    clinical=dict(at=now(),source_path=str(book),source_sha256=sha(book),sheets=wb.sheetnames,headers={n:[str(x) for x in next(wb[n].iter_rows(values_only=True),())] for n in wb.sheetnames},sex_source='1=M, 2=F',event_source='1=dead, 0=alive',patient_ID_semantics_confirmed=False,CT_admission='pending_age_and_stage_semantics_and_frozen_mapping',OS_admission='pending_verified_endpoint_dictionary',T_role='prespecified sensitivity, never promoted to CT primary',pending_fields=rows(PLAN/'CLINICAL_FIELD_STATUS.tsv'),no_OS_time_event_pairs_constructed=True)
    js(RUN/'results/CLINICAL_DICTIONARY.json',clinical);wb.close()
    free=shutil.disk_usage(RUN).free
    js(RUN/'results/RESOURCE_INITIAL.json',dict(at=now(),free_bytes=free,minimum_free_bytes=20_000_000_000,storage_factor=1.2,initial_CPU_workers_max=4,absolute_CPU_workers_max=48,numeric_threads=1,IO_hash_workers=2,GPU_initial_max=2,GPU_absolute_max=4,affinity_available=sorted(os.sched_getaffinity(0)),platform=platform.platform(),python_executable=os.sys.executable))
    stages={s:dict(status='pending',reason='upstream engineering gates') for s in ['X0','X1','X2','X3','X4','X5']};stages['X0']=dict(status='in_progress',passed=['cohort_exact_join_rank','300_metadata_unchanged','engineering10_selection'],pending=['raw32_encoding','historical6_restore','engineering10_original_zero','source300_full_hash'])
    js(RUN/'STAGE_GATE_STATUS.json',dict(at=now(),automatic_continuation_authorized=True,final_stop='X5',stages=stages,external_nonzero_edits=0,new_fits=0))
    js(RUN/'checkpoints/INTAKE_COMPLETE.json',dict(at=now(),passed=True,patient_count=300,source_bindings_all_match=all(r['matches'] for r in refs),clinical_dictionary_pending=True))
    log('INTAKE_COMPLETE',patients=300,source_bindings_all_match=all(r['matches'] for r in refs))
if __name__=='__main__':main()
