"""Record actual dispatch and enumerate only existing 36 cache geometries."""
import shutil
from pathlib import Path
import pandas as pd
import yaml
from . import common as c
from ..v16_3c import stability as old

def run():
    if c.CONFIG.exists():
        raise RuntimeError('Registration exists; do not overwrite actual dispatch time')
    stamp = c.now()
    before = c.ROOT / 'provenance' / c.RUN_ID / 'before'
    before.mkdir(parents=True, exist_ok=True)
    for name in ('AGENTS.md', 'PROJECT_STATUS.md', 'README.md', 'ROADMAP.md'):
        path = c.ROOT / name
        if path.exists():
            shutil.copy2(path, before / name)
    manifest = old.tasks()
    pert = manifest[manifest.kind.ne('baseline')]
    assert len(pert) == 30 and pert.wsi_id.nunique() == 6
    panel = manifest[manifest.kind.eq('baseline') & manifest.wsi_id.isin(pert.wsi_id)]
    assert len(panel) == 6 and panel.groupby('role').size().to_dict() == {'old_reference': 3, 'training': 3}
    seal = pd.read_csv(c.ROOT / 'manifests/v16_2f_full_development_G20_v1/confirmation_patient_seal.tsv', sep='\t')
    assert seal.patient_id.nunique() == 6
    assert not set(seal.patient_id) & set(manifest.patient_id)
    assert seal.seal_status.eq('fully_sealed').all()
    rows, cache_rows, gaps = [], [], []
    def require(path, task, kind):
        path = Path(path)
        if not path.is_file(): gaps.append({'task_id': task, 'kind': kind, 'path': str(path)})
    for task in pd.concat([panel, pert]).to_dict('records'):
        tid = task['task_id']; complete = old.latest(tid)
        if complete is None:
            gaps.append({'task_id': tid, 'kind': 'v3_complete_attempt', 'path': str(old.c.RESULT/'tasks'/tid)})
            continue
        old_geo = Path(task['existing_region_dir']) / 'geometry'
        v3_geo = complete / 'geometry'
        item = {k: task[k] for k in ('task_id','kind','variant','patient_id','wsi_id','role')}
        item.update(old_geometry=str(old_geo), v3_geometry=str(v3_geo))
        for geo in (old_geo, v3_geo):
            require(geo / 'geometry_summary.json', tid, 'geometry_summary')
            if not (geo / 'geometry_summary.json').exists(): continue
            meta = c.load_json(geo / 'geometry_summary.json')
            for chunk in meta['chunks']: require(geo / chunk['filename'], tid, 'cached_token')
        if (old_geo / 'geometry_summary.json').exists():
            prep = Path(c.load_json(old_geo / 'geometry_summary.json')['prepared_support_dir'])
            item['prepared_dir'] = str(prep)
            require(prep / 'valid_patch_support.parquet', tid, 'patch_order')
            require(prep / 'support_preparation.json', tid, 'support_preparation')
            if (prep / 'support_preparation.json').exists():
                source = Path(c.load_json(prep / 'support_preparation.json')['acquisition_dir'])
                require(source / 'support_raster.json', tid, 'support_metadata')
                require(source / 'effective_core_support_global_0p5um.packbits.npy', tid, 'cached_support')
            require(Path(task['existing_region_dir']) / 'patch_region_mapping.parquet', tid, 'frozen_label_order')
        cache_rows.append(item)
    by_id = {r['task_id']: r for r in cache_rows}
    for task in pert.to_dict('records'):
        tid = task['task_id']; base_id = 'baseline/' + task['wsi_id']
        receipt_dir = old.latest(tid, 'stability')
        if receipt_dir is None:
            gaps.append({'task_id': tid,'kind':'v3_anchor_receipt','path':str(old.c.RESULT/'stability'/tid)})
            continue
        receipt = receipt_dir / 'anchor_comparison.json'
        require(receipt, tid, 'v3_anchor_receipt')
        if tid in by_id and base_id in by_id:
            rows.append({**by_id[tid], 'cohort':task['role'], 'baseline_task_id':base_id,
                         'base_old_geometry':by_id[base_id]['old_geometry'],
                         'base_v3_geometry':by_id[base_id]['v3_geometry'],
                         'base_prepared_dir':by_id[base_id]['prepared_dir'],
                         'source_receipt':str(receipt)})
    c.write_tsv(c.MANIFEST/'input_gaps.tsv', pd.DataFrame(gaps, columns=['task_id','kind','path']))
    c.write_tsv(c.MANIFEST/'geometry_cache_36.tsv', cache_rows)
    c.write_tsv(c.MANIFEST/'tasks_30.tsv', rows)
    if gaps: raise FileNotFoundError(f'{len(gaps)} specific input gaps; see input_gaps.tsv')
    assert len(cache_rows)==36 and len(rows)==30
    conf = {'schema_version':'contextmotifsurv.v16.v16_3d.registration.1', 'run_id':c.RUN_ID,
        'registered_at_UTC':stamp, 'execution_authorized':True,
        'authorization':'User dispatched V16-3D execution prompt, authorizing exactly one cached-token diagnostic and delivery.',
        'source_plan':'protocol/V16_3D_STATE_STRATIFIED_RELIABILITY_PLAN.md',
        'contract':'protocol/V16_3C_TISSUE_ROLE_CONTRACT_V3_REGISTERED.md',
        'candidate':{'id':'v16_2i_full_P356_seed011','representation':'mean_only_1536',
                     'PCA':'within_WSI_basis_32','G':20,'P':356,'representative_seed':11,
                     'assignment':'frozen global training mean/std; no WSI output centering'},
        'scope':{'existing_geometries':36,'existing_perturbations':30,'training_patients':3,'old_reference_patients':3,
                 'all_356':'existing scalar support/concentration tables only','anchors':'all original physical support centers; no sampling'},
        'denominator':'all baseline A=Core_v3 minus Core_old by fixed baseline S or unordered S pair; unsupported/excluded fail; empty NA',
        'semantic_catalog':'20 interiors and 190 unordered distinct state pairs, all retained',
        'controls':['old_core','old_core_under_v3','v3_core'],
        'new_fit_authorized':False,'new_geometry_authorized':False,'new_WSI_header_pixel_authorized':False,
        'new_bootstrap_authorized':False,'parameter_search_authorized':False,'confirmation_access_authorized':False,
        'V16_4_execution_authorized':False,'cell_motif_OS_authorized':False,'freeze_A_B':False,
        'v3_formally_adopted':False,'no_new_scientific_threshold':True,
        'prior_failures_preserved':['ARI median .634416','registered support72 0/100','matching 36/100','three shift label conditions not met'],
        'resources':{'initial_workers':2,'planned_max_workers':6,'total_compute_processes_max':32,
                     'per_PID_CPU_max':200,'affinity_count':1,'library_threads':1,'comm':'python','cmdline':['python'],'stdin':True,'GPU':False},
        'input_gap_count':0,'scientific_configuration':'one frozen version; engineering recovery same configuration only'}
    body = yaml.safe_dump(conf, sort_keys=False, allow_unicode=True)
    for path in (c.CONFIG,c.ROOT/'protocol/registrations'/f'{c.RUN_ID}.yaml'):
        path.parent.mkdir(parents=True,exist_ok=True); path.write_text(body)
    c.write_json(c.RESULT/'registration_receipt.json',conf)
    c.write_json(c.RESULT/'verification/role_isolation.json',{'UTC':c.now(),'confirmation_patients':6,
        'confirmation_all_WSI_remain_sealed':True,'confirmation_patient_intersection':0,
        'panel_patients':panel[['patient_id','wsi_id','role']].to_dict('records'),
        'scope':'seal manifest and allowed cached input IDs only; no confirmation WSI/header/pixels read'})
    work = f'''# V16-3D 单次缓存执行工作单\n\n实际登记UTC：{stamp}。用户发送执行提示词已授权本单次诊断。\n\n依照原计划，只读原六张36份新旧token、30既有扰动和全356支持/集中度标量。完整枚举原物理锚点，按基线20内部S/190无序S对保存固定分母五计数、互斥去向与率；开发3人与旧参考3人分表，患者等权、NA保留。原Core、原Core在v3扰动下及v3 Core对照保持。\n\n不改变D、面积、region/RAG、100µm、v3合同或冻结全局分配，不重算几何、不新fit/bootstrap/WSI/搜索。确认6患者全部WSI持续封存；不启动V16-4/细胞/motif/OS/Freeze A/B。无科学通过阈值；原负结果保留。\n\n核验限30旧回执逐整数归约、有界语义/分母/半开查询反例与标量连接。资源使用已有无参数stdin启动器和迁移Python，单核、库线程1，先2后至多6worker，总计算PID≤32、每PID≤200%，无GPU。普通工程故障同配置留attempt恢复；原结果只读，导航备份后原子替换。不重做392几何oracle或哈希链。\n\n完成报告、核验与资源回执后一次裁决并停止。证据不足时明确暂缓和唯一必要补证建议；不自动增加诊断或解封。\n'''
    (c.ROOT/'protocol/V16_3D_EXECUTION_WORK_ORDER.md').write_text(work)
    for name in ('AGENTS.md','PROJECT_STATUS.md'):
        path=c.ROOT/name
        prefix=f'# V16-3D 已登记执行\n\n{stamp} 用户授权单次固定背景分层可靠性缓存诊断；登记 `protocol/registrations/{c.RUN_ID}.yaml`，工作单 `protocol/V16_3D_EXECUTION_WORK_ORDER.md`。仅原六张36份token和30原扰动，全356只复用标量；V16-3C不重跑。确认6患者全部WSI封存，v3正式采用=false、V16-4暂缓。下方保留历史导航；先前“3D仅准备”属于派工前状态。\n\n'
        temp=path.with_suffix('.v16_3d.tmp'); temp.write_text(prefix+path.read_text()); temp.replace(path)
    return {'registered_at_UTC':stamp,'inputs':36,'comparisons':30,'gaps':0}
