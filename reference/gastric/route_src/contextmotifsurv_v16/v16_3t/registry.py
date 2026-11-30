"""Freeze the 356 existing development baselines and same-task checkpoints."""
from pathlib import Path
import json
import os
import shutil
import time

from .context import DATA_ROOT, SOURCE_ROOT, DICTIONARY, ASSIGNMENT, digest
from .budget import NS, StorageBudget, atomic_json, now


def register(data_root=DATA_ROOT, source_root=SOURCE_ROOT):
    import pandas as pd
    import yaml
    data_root, source_root = Path(data_root), Path(source_root)
    budget = StorageBudget(data_root, source_root)
    out = data_root / 'manifests' / NS
    registration = out / 'registration.json'
    if registration.exists():
        old = json.loads(registration.read_text())
        if old['data_root'] != str(data_root.resolve()):
            raise ValueError('frozen output root changed')
        return old
    with budget.reserve('freeze_356_inputs_and_navigation', 64_000_000):
        tasks_path = source_root / 'manifests/v16_3g_frozen_prototype_patch_assignment_v1/tasks_365.tsv'
        order_path = source_root / 'manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv'
        seal_path = source_root / 'manifests/v16_2f_full_development_G20_v1/confirmation_patient_seal.tsv'
        tasks = pd.read_csv(tasks_path, sep='\t', keep_default_na=False)
        tasks = tasks[tasks.kind == 'baseline'].sort_values('development_order', kind='stable').reset_index(drop=True)
        order = pd.read_csv(order_path, sep='\t', keep_default_na=False).sort_values('development_order')
        seal = pd.read_csv(seal_path, sep='\t', keep_default_na=False)
        assert len(tasks) == tasks.patient_id.nunique() == tasks.wsi_id.nunique() == 356
        assert int(tasks.n_patches.sum()) == 4_769_793
        keys = ['development_order', 'patient_id', 'wsi_id']
        assert tasks[keys].values.tolist() == order[keys].values.tolist()
        assert not set(tasks.patient_id) & set(seal.patient_id)
        assert tasks.development_order.tolist() == list(range(1, 357))
        assert tasks.iloc[0].wsi_id == 'TCGA-BR-7703-01Z-00-DX1'
        assert tasks.iloc[16].wsi_id == 'TCGA-HU-8249-01Z-00-DX1'
        assert set(tasks.dictionary_id) == {DICTIONARY} and set(tasks.assignment_contract_id) == {ASSIGNMENT}
        paths = yaml.safe_load((source_root / 'configs/runtime/paths.migrated.yaml').read_text())['prefix_mappings']
        paths.sort(key=lambda r: len(r['old']), reverse=True)
        bindings = []
        for row in tasks.to_dict('records'):
            acq = Path(row['acquisition_dir'])
            header = json.loads((acq / 'acquisition_summary.json').read_text())['header']
            old_path = header['path']
            wsi = Path(old_path)
            for mapping in paths:
                if old_path == mapping['old'] or old_path.startswith(mapping['old'] + '/'):
                    wsi = Path(mapping['new'] + old_path[len(mapping['old']):])
                    break
            # Metadata-only stat: no new header or pixels from non-BR WSI.
            stat = wsi.stat()
            if not wsi.name.startswith(row['wsi_id'] + '.'):
                raise ValueError('WSI path binding mismatch')
            inputs = {
                'acquisition_summary': acq / 'acquisition_summary.json',
                'D_metadata': acq / 'support_raster.json',
                'patch_manifest': Path(row['acquisition_manifest_path']),
                'G_assignments': Path(row['assignment_dir']) / 'patch_assignments.parquet',
                'G_summary': Path(row['assignment_dir']) / 'assignment_summary.json'}
            support = json.loads(inputs['D_metadata'].read_text())
            packed = acq / 'effective_core_support_global_0p5um.packbits.npy'
            ps = packed.stat()
            bindings.append({**row, 'wsi_path': str(wsi), 'wsi_original_path': old_path,
                'wsi_size_bytes': stat.st_size, 'wsi_mtime_ns': stat.st_mtime_ns,
                'native_mpp_x': header['mpp_x'], 'native_mpp_y': header['mpp_y'],
                'native20x': 0.48 <= float(header['mpp_x']) <= 0.51 and 0.48 <= float(header['mpp_y']) <= 0.51,
                'packed_D_path': str(packed), 'packed_D_size_bytes': ps.st_size,
                'packed_D_mtime_ns': ps.st_mtime_ns,
                'packed_D_registered_sha256': support.get('effective_core_support_sha256'),
                'packed_D_rehashed_this_registration': False,
                'input_files': {name: {'path': str(p), 'sha256': digest(p)} for name, p in inputs.items()}})
        order_ids = [bindings[i]['wsi_id'] for i in [0, 1, 16] + [j for j in range(2, 356) if j != 16]]
        atomic_json(out / 'frozen_inputs.json', {'schema': 'v16_3t_frozen_inputs.1', 'tasks': bindings,
                    'production_order': order_ids, 'confirmation_patient_ids': seal.patient_id.tolist()})
        temp = out / 'tasks_356.tsv.tmp'
        tasks.to_csv(temp, sep='\t', index=False)
        temp.replace(out / 'tasks_356.tsv')
        record = {'schema': 'v16_3t_registration.1', 'UTC': now(), 'namespace': NS,
                  'status': 'br_regression_and_replay_in_progress', 'execution_authorized': True,
                  'data_root': str(data_root.resolve()), 'user_path_override': '/data01/yixuandai supersedes /data1/yixuandai in inherited work order',
                  'scope': {'patients': 356, 'WSIs': 356, 'patches': 4_769_793, 'BR_reused': True, 'new_WSIs': 355},
                  'input_manifests': {str(p): digest(p) for p in (tasks_path, order_path, seal_path)},
                  'frozen_inputs_sha256': digest(out / 'frozen_inputs.json'),
                  'production_order': order_ids, 'native20x_count_from_existing_headers': sum(r['native20x'] for r in bindings),
                  'raw_token_retention': 'replay_source_digest_bounded_witnesses',
                  'raw_token_full_cohort_permanent': False, 'hard_budget_bytes': 2_000_000_000_000,
                  'permanent_target_bytes': 1_500_000_000_000, 'scratch_envelope_bytes': 200_000_000_000,
                  'headroom_bytes': 300_000_000_000, 'one_WSI_in_flight': True,
                  'max_GPU_workers': 4, 'max_CPU_workers': 32, 'cpu_percent_per_PID_max': 200,
                  'bad_GPU_excluded': 'GPU-9b9d70f0-cf68-eb21-1b20-f97d13b84476',
                  'resident_Xorg_exemption': True, 'O': None, 'F': None,
                  'color_reason': 'cell_dictionary_not_frozen', 'K_paused': True,
                  'confirmation_all_WSIs_sealed': True, 'formal_adoption': False,
                  'selected_G': None, 'Null_OS_Freeze_A_B_authorized': False,
                  'inherited_work_order': str(source_root / 'handoff/V16_3T_2TB_NEW_WINDOW_PROMPT.md')}
        backup = data_root / 'provenance' / NS / 'before_takeover'
        backup.mkdir(parents=True, exist_ok=True)
        for name in ('AGENTS.md',):
            shutil.copy2(source_root / name, backup / name)
        for row in bindings:
            checkpoint = out / 'wsis' / row['wsi_id'] / 'checkpoint.json'
            if not checkpoint.exists():
                atomic_json(checkpoint, {'schema': 'v16_3t_checkpoint.1', 'UTC': now(),
                    'wsi_id': row['wsi_id'], 'patient_id': row['patient_id'],
                    'development_order': row['development_order'],
                    'status': 'BR_reuse_pending_regression' if row['development_order'] == 1 else 'not_processed',
                    'input_binding': str(out / 'frozen_inputs.json'), 'formal_Q': None, 'O': None, 'F': None,
                    'detection': 'old_BR_readonly' if row['development_order'] == 1 else 'not_started',
                    'dedup': 'not_started', 'graph': 'not_started', 'instances': 'not_started',
                    'independent_verification': 'not_started'})
        atomic_json(registration, record)
        agents = source_root / 'AGENTS.md'
        title = '# 当前：T 2TB任务已接管，输出改为/data01；BR完整回归与重放先行\n\n'
        text = ('用户2026-09-16明确授权执行2TB修订工作单。新增大数据与暂存根为`/data01/yixuandai/project/routes/contextmotifsurv_v1_6`，'
                '替代下文历史`/data1`；新增总额上限2,000,000,000,000字节，同时受实际可用空间约740GB约束。'
                '356既定开发baseline/4,769,793patch冻结；BR完整紧凑回归和真实RGB/token逐位重放进行中，通过后复用BR、依工作单连续新增355。'
                '当前未启动355，不把工程实现或样本核验当作完成。永久/暂存字节账、失败残片及断点位于新namespace。'
                '旧P/S/BR只读；K暂停、确认6全部WSI封存、O/F=null及后续阶段边界保持。\n\n---\n\n')
        temp = agents.with_name('AGENTS.md.v16_3t.tmp')
        temp.write_text(title + text + agents.read_text())
        temp.replace(agents)
        return record
